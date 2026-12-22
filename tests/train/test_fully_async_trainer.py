"""
CPU unit tests for fully-async trainer building blocks that back `sample_full_batch`:
the staleness manager's filtered-rollout accounting, the dataloader's trained-vs-filtered
UID tracking, and the consumer's exhaustion-aware buffer drain.
"""

import asyncio
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from torchdata.stateful_dataloader import StatefulDataLoader

from skyrl.train.fully_async_trainer import (
    FullyAsyncRayPPOTrainer,
    GeneratedOutputGroup,
    _AsyncDataloader,
    _AsyncStalenessManager,
)


def _make_async_dataloader(num_prompts: int, mini_batch_size: int) -> _AsyncDataloader:
    """Build an _AsyncDataloader over a trivial dataset of `num_prompts` single-prompt batches."""
    dataset = [[{"uid": str(i)}] for i in range(num_prompts)]
    # batch_size=1 (one prompt per draw) and identity collate so each batch is a list with one dict.
    loader = StatefulDataLoader(dataset, batch_size=1, collate_fn=lambda batch: batch[0])
    return _AsyncDataloader(loader, mini_batch_size)


# --------------------------------------------------------------------------------------
# _AsyncStalenessManager
# --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_staleness_manager_filter_restores_capacity():
    """Dropping an accepted group via on_rollout_filtered must give producer capacity back.

    This is the deadlock regression: without reclassifying accepted -> filtered, dropped groups
    keep `accepted` climbing against a fixed staleness ceiling and starve the producers.
    """
    mgr = _AsyncStalenessManager(max_concurrent_generation_groups=4, mini_batch_size=2, max_staleness_steps=1)
    # consumer_capacity = (max_staleness_steps + current_global_step) * mini_batch = (1 + 1) * 2 = 4.
    for _ in range(4):
        await mgr.acquire_submission_slot()
    for _ in range(4):
        await mgr.on_rollout_accepted()

    # At the staleness ceiling: accepted == 4 == ceiling, so no producer capacity remains.
    assert mgr._compute_capacity_unlocked() == 0

    await mgr.on_rollout_filtered()

    # Capacity restored by exactly one slot, and accounting is consistent.
    assert mgr._compute_capacity_unlocked() == 1
    assert mgr._stat.accepted == 3
    assert mgr._stat.filtered == 1
    assert mgr._stat.running == 0
    assert mgr._stat.submitted == 4


@pytest.mark.asyncio
async def test_staleness_manager_validate_epoch_end_with_filtered():
    """At epoch end, submitted == accepted + filtered and accepted == trained steps * mini_batch."""
    mgr = _AsyncStalenessManager(max_concurrent_generation_groups=4, mini_batch_size=2, max_staleness_steps=1)
    # Submit and finish 4 groups; drop 2 of them, train on the remaining 2 (one step).
    for _ in range(4):
        await mgr.acquire_submission_slot()
    for _ in range(4):
        await mgr.on_rollout_accepted()
    for _ in range(2):
        await mgr.on_rollout_filtered()

    # One training step completed -> we are now working on global_step 2.
    await mgr.notify_capacity_change(2)
    await mgr.validate_state_at_epoch_end(global_step=2)  # must not raise


# --------------------------------------------------------------------------------------
# _AsyncDataloader
# --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_async_dataloader_filtered_uids_tracking():
    adl = _make_async_dataloader(num_prompts=6, mini_batch_size=2)

    await adl.mark_consumed_uids(["0", "1"])
    await adl.mark_filtered_uids(["2"])

    assert adl.num_trained() == 2
    assert set(adl.get_filtered_uids_list()) == {"2"}
    assert set(adl.get_consumed_uids_list()) == {"0", "1", "2"}


@pytest.mark.asyncio
async def test_async_dataloader_skips_filtered_uids():
    adl = _make_async_dataloader(num_prompts=6, mini_batch_size=2)
    await adl.mark_consumed_uids(["0", "1"])
    await adl.mark_filtered_uids(["2"])

    seen = []
    while True:
        prompts = await adl.get_next_non_consumed_data()
        if prompts is None:
            break
        seen.append(prompts[0]["uid"])

    # Trained (0, 1) and filtered (2) are all skipped; only the rest are drawn.
    assert seen == ["3", "4", "5"]


@pytest.mark.asyncio
async def test_async_dataloader_load_state_restores_filtered():
    adl = _make_async_dataloader(num_prompts=6, mini_batch_size=2)
    adl.load_state_from_checkpoint({"0", "1", "2"}, {"2"})

    assert adl.num_trained() == 2
    assert set(adl.get_filtered_uids_list()) == {"2"}

    seen = []
    while True:
        prompts = await adl.get_next_non_consumed_data()
        if prompts is None:
            break
        seen.append(prompts[0]["uid"])
    assert seen == ["3", "4", "5"]


@pytest.mark.asyncio
async def test_async_dataloader_load_state_without_filtered_is_backward_compatible():
    adl = _make_async_dataloader(num_prompts=6, mini_batch_size=2)
    # Old checkpoints have no filtered set; default treats everything consumed as trained.
    adl.load_state_from_checkpoint({"0", "1"})
    assert adl.num_trained() == 2
    assert adl.get_filtered_uids_list() == []


# --------------------------------------------------------------------------------------
# _drain_next_group
# --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_drain_next_group_returns_buffered_items_then_exhaustion():
    buffer: asyncio.Queue = asyncio.Queue()
    done = asyncio.Event()
    buffer.put_nowait("a")
    buffer.put_nowait("b")

    # _drain_next_group uses no instance state, so a bare object stands in for `self`.
    drain = FullyAsyncRayPPOTrainer._drain_next_group
    dummy = object()

    assert await drain(dummy, buffer, done) == "a"
    assert await drain(dummy, buffer, done) == "b"

    # Buffer empty and generators done -> exhausted.
    done.set()
    assert await drain(dummy, buffer, done) is None


@pytest.mark.asyncio
async def test_drain_next_group_drains_remaining_before_exhaustion():
    """If generators finish while items remain, those items are returned before None."""
    buffer: asyncio.Queue = asyncio.Queue()
    done = asyncio.Event()
    buffer.put_nowait("a")
    done.set()  # generators done, but a real item is still buffered

    drain = FullyAsyncRayPPOTrainer._drain_next_group
    dummy = object()
    assert await drain(dummy, buffer, done) == "a"
    assert await drain(dummy, buffer, done) is None


@pytest.mark.asyncio
async def test_drain_next_group_blocks_until_item_arrives():
    buffer: asyncio.Queue = asyncio.Queue()
    done = asyncio.Event()
    drain = FullyAsyncRayPPOTrainer._drain_next_group
    dummy = object()

    async def delayed_put():
        await asyncio.sleep(0.05)
        buffer.put_nowait("x")

    producer = asyncio.create_task(delayed_put())
    assert await drain(dummy, buffer, done) == "x"
    await producer


@pytest.mark.asyncio
async def test_generator_worker_failure_propagates_to_consumer():
    buffer: asyncio.Queue = asyncio.Queue()
    done = asyncio.Event()
    failures: list[BaseException] = []

    async def fail():
        raise RuntimeError("infrastructure-failure gate tripped: damaged_groups=8/32")

    task = asyncio.create_task(fail())
    watcher = asyncio.create_task(
        FullyAsyncRayPPOTrainer._watch_generator_tasks([task], done, failures)
    )

    with pytest.raises(RuntimeError, match="infrastructure-failure gate tripped"):
        await FullyAsyncRayPPOTrainer._drain_next_group(
            object(), buffer, done, failures
        )
    await watcher


@pytest.mark.asyncio
async def test_direct_generator_failure_check_closes_full_buffer_race():
    failures: list[BaseException] = []

    async def fail():
        raise RuntimeError("producer failed before optimizer")

    task = asyncio.create_task(fail())
    await asyncio.sleep(0)
    with pytest.raises(RuntimeError, match="producer failed before optimizer"):
        FullyAsyncRayPPOTrainer._raise_generator_failures([task], failures)


# --------------------------------------------------------------------------------------
# _should_keep_group
# --------------------------------------------------------------------------------------


def _trainer_with_tol(tol: float):
    """A stand-in for `self` exposing just the cfg field _should_keep_group reads."""
    return SimpleNamespace(
        cfg=SimpleNamespace(trainer=SimpleNamespace(algorithm=SimpleNamespace(zero_variance_filter_tol=tol)))
    )


def _group(rewards, loss_masks, uid="u"):
    return GeneratedOutputGroup(
        generator_output={"rewards": rewards, "loss_masks": loss_masks},
        uid=uid,
        global_step_when_scheduled=0,
    )


def _collector(*, sample_full_batch: bool, mini_batch_size: int = 1):
    trainer = object.__new__(FullyAsyncRayPPOTrainer)
    trainer.sample_full_batch = sample_full_batch
    trainer.mini_batch_size = mini_batch_size
    trainer.all_metrics = {}
    trainer.all_timings = {}
    trainer._phase_gauge = SimpleNamespace(
        timed_phase=lambda *_args, **_kwargs: nullcontext()
    )
    trainer._staleness_manager = SimpleNamespace(
        on_rollout_filtered=lambda: asyncio.sleep(0)
    )
    trainer.async_train_dataloader = SimpleNamespace(
        mark_filtered_uids=lambda _uids: asyncio.sleep(0)
    )
    trainer.cfg = SimpleNamespace(
        trainer=SimpleNamespace(
            algorithm=SimpleNamespace(zero_variance_filter_tol=0.0)
        )
    )
    return trainer


@pytest.mark.asyncio
async def test_collect_without_sample_full_batch_keeps_zero_variance_group():
    trainer = _collector(sample_full_batch=False)
    group = _group([1.0, 1.0], [[1], [1]])
    buffer: asyncio.Queue = asyncio.Queue()
    buffer.put_nowait(group)

    kept, dropped, exhausted = await trainer._collect_generation_mini_batch(
        buffer, asyncio.Event(), []
    )

    assert kept == [group]
    assert dropped == []
    assert exhausted is False


@pytest.mark.asyncio
async def test_collect_with_sample_full_batch_replaces_zero_variance_group():
    trainer = _collector(sample_full_batch=True)
    zero_variance = _group([1.0, 1.0], [[1], [1]], uid="drop")
    varying = _group([1.0, 0.0], [[1], [1]], uid="keep")
    buffer: asyncio.Queue = asyncio.Queue()
    buffer.put_nowait(zero_variance)
    buffer.put_nowait(varying)

    kept, dropped, exhausted = await trainer._collect_generation_mini_batch(
        buffer, asyncio.Event(), []
    )

    assert kept == [varying]
    assert dropped == [zero_variance]
    assert exhausted is False


@pytest.mark.asyncio
@pytest.mark.parametrize("sample_full_batch", [False, True])
async def test_collect_propagates_producer_failure_in_both_modes(sample_full_batch):
    trainer = _collector(sample_full_batch=sample_full_batch)
    failure = RuntimeError("producer failed")

    with pytest.raises(RuntimeError, match="producer failed"):
        await trainer._collect_generation_mini_batch(
            asyncio.Queue(), asyncio.Event(), [failure]
        )


def test_should_keep_group():
    keep = FullyAsyncRayPPOTrainer._should_keep_group

    # Zero-variance group -> drop.
    assert keep(_trainer_with_tol(0.0), _group([1.0, 1.0], [[1], [1]])) is False
    # Group with reward spread -> keep.
    assert keep(_trainer_with_tol(0.0), _group([1.0, 0.0], [[1], [1]])) is True
    # Singleton -> keep.
    assert keep(_trainer_with_tol(0.0), _group([1.0], [[1]])) is True
    # Masked trajectories are ignored: two equal live rewards + one masked -> still zero-variance.
    assert keep(_trainer_with_tol(0.0), _group([1.0, 1.0, 0.0], [[1], [1], [0]])) is False
    # Near-equal float rewards within tol -> drop.
    assert keep(_trainer_with_tol(1e-6), _group([0.6667, 0.66670001], [[1], [1]])) is False


def test_reprefix_metrics():
    """generate/X -> generate_<suffix>/X, preserving the leading namespace for tracker grouping."""
    reprefix = FullyAsyncRayPPOTrainer._reprefix_metrics
    out = reprefix(
        {"generate/avg_num_tokens": 10.0, "environment/score": 0.5, "bare": 1},
        "dropped",
    )
    assert out == {
        "generate_dropped/avg_num_tokens": 10.0,
        "environment_dropped/score": 0.5,
        "dropped/bare": 1,
    }


def test_should_keep_group_pass_rate_band():
    keep = FullyAsyncRayPPOTrainer._should_keep_group
    algo = SimpleNamespace(group_filter_pass_rate_low=0.05, group_filter_pass_rate_high=0.9,
                           group_filter_pass_threshold=0.5, zero_variance_filter_tol=1e-6)
    trainer = SimpleNamespace(cfg=SimpleNamespace(trainer=SimpleNamespace(algorithm=algo)))
    live = [[1]] * 4
    assert keep(trainer, _group([1.0, 0.0, 0.0, 0.0], live))
    assert not keep(trainer, _group([0.0] * 4, live))
    assert not keep(trainer, _group([1.0] * 4, live))
    # Rollouts that failed before the policy acted are masked; a group without two live
    # rollouts has no baseline and is dropped.
    assert not keep(trainer, _group([0.0] * 4, [[0]] * 4))
    assert not keep(trainer, _group([1.0, 0.0, 0.0, 0.0], [[1], [0], [0], [0]]))
    assert keep(trainer, _group([1.0, 0.0, 0.0, 0.0], [[1], [1], [0], [0]]))


def test_should_keep_group_pass_rate_band_counts_step_wise_trajectories():
    keep = FullyAsyncRayPPOTrainer._should_keep_group
    algo = SimpleNamespace(group_filter_pass_rate_low=0.05, group_filter_pass_rate_high=0.9,
                           group_filter_pass_threshold=0.5, zero_variance_filter_tol=1e-6)
    trainer = SimpleNamespace(cfg=SimpleNamespace(trainer=SimpleNamespace(algorithm=algo)))
    # Two trajectories of three turns and one of two turns; only the last turn carries reward.
    rewards = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    last = [False, False, True, False, False, True, False, True]
    group = _group(rewards, [[1]] * 8)
    group.generator_output["is_last_step"] = last
    assert keep(trainer, group)  # pass rate 1/3, not 1/8
    group.generator_output["rewards"] = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0]
    assert not keep(trainer, group)  # 3/3 solved


def test_should_keep_group_token_level_rewards():
    """Token-level rewards are collapsed to per-trajectory sequence rewards for the variance check."""
    keep = FullyAsyncRayPPOTrainer._should_keep_group

    # Two trajectories, both summing to 1.0 -> zero variance -> drop.
    assert (
        keep(
            _trainer_with_tol(0.0),
            _group([[0.0, 1.0], [1.0, 0.0]], [[1, 1], [1, 1]]),
        )
        is False
    )
    # One trajectory sums to 1.0, the other to 0.0 -> variance -> keep.
    assert (
        keep(
            _trainer_with_tol(0.0),
            _group([[0.0, 1.0], [0.0, 0.0]], [[1, 1], [1, 1]]),
        )
        is True
    )
