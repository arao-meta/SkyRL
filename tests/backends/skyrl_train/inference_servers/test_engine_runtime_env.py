from skyrl.backends.skyrl_train.inference_servers.engine_utils import build_engine_runtime_env


def test_socket_weight_sync_disables_ib_on_engines(monkeypatch):
    monkeypatch.delenv("SKYRL_WEIGHT_SYNC_NCCL_SOCKET", raising=False)
    assert build_engine_runtime_env() is None
    monkeypatch.setenv("SKYRL_WEIGHT_SYNC_NCCL_SOCKET", "1")
    assert build_engine_runtime_env() == {"env_vars": {"NCCL_IB_DISABLE": "1"}}
    assert build_engine_runtime_env(extra_env_vars={"NCCL_IB_DISABLE": "0"}) == {"env_vars": {"NCCL_IB_DISABLE": "0"}}
