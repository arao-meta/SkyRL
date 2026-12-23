"""Text-only causal LM for Muse Glimmer (``model_type == "muse_glimmer"``).

transformers ships Glimmer only as ``MuseGlimmerForConditionalGeneration`` (vision + text) and has
no ``AutoModelForCausalLM`` mapping. RL on text needs neither the ~1.85B-parameter vision tower nor
its optimizer state, so this class keeps only the text stack under the checkpoint's own names
(``model.language_model.*`` and ``lm_head``): ``from_pretrained`` ignores the vision weights, and
exported names load unchanged into vLLM's Glimmer model (its mapper strips ``model.language_model.``).

It also computes token log-probs chunk by chunk from the final hidden states (``skyrl_labels``),
so the full ``tokens x 202K`` vocabulary logits are never materialized; each chunk is recomputed
in backward. The logit transform matches HF/vLLM: ``T * tanh(lm_head(h) * output_multiplier / T)``.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerPreTrainedModel,
    MuseGlimmerTextModel,
)


class _MuseGlimmerTextContainer(nn.Module):
    """Holds the text model as ``language_model`` so parameter names match the checkpoint."""

    def __init__(self, config: MuseGlimmerConfig):
        super().__init__()
        self.language_model = MuseGlimmerTextModel(config.text_config)


def _transform_logits(logits: torch.Tensor, multiplier: float, cap: float, temperature: float) -> torch.Tensor:
    logits = logits.float() * multiplier
    logits = cap * torch.tanh(logits / cap)
    if temperature != 1.0:
        logits = logits / temperature
    return logits


def _chunk_logprobs(hidden: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor, multiplier: float,
                    cap: float, temperature: float) -> torch.Tensor:
    logits = _transform_logits(hidden @ weight.t(), multiplier, cap, temperature)
    picked = torch.gather(logits, -1, labels.unsqueeze(-1)).squeeze(-1)
    return picked - torch.logsumexp(logits, dim=-1)


@torch.no_grad()
def _chunk_entropy(hidden: torch.Tensor, weight: torch.Tensor, multiplier: float, cap: float,
                   temperature: float) -> torch.Tensor:
    logits = _transform_logits(hidden @ weight.t(), multiplier, cap, temperature)
    logp = torch.log_softmax(logits, dim=-1)
    return -(logp.exp() * logp).sum(-1)


class GlimmerLogprobHead(nn.Linear):
    """``lm_head`` that can also return chunked token log-probs.

    Called through ``__call__`` either way, so FSDP's forward/backward hooks unshard the weight once
    for the whole chunk loop. Parameter name stays ``lm_head.weight``.
    """

    chunk_tokens = 4096

    def forward(self, hidden, labels=None, multiplier=1.0, cap=20.0, temperature=1.0, compute_entropy=False):
        if labels is None:
            return super().forward(hidden)
        flat_h = hidden.reshape(-1, hidden.shape[-1])
        flat_y = labels.reshape(-1)
        chunks, ent = [], []
        for start in range(0, flat_h.shape[0], self.chunk_tokens):
            h = flat_h[start : start + self.chunk_tokens]
            y = flat_y[start : start + self.chunk_tokens]
            if torch.is_grad_enabled():
                chunks.append(checkpoint(_chunk_logprobs, h, self.weight, y, multiplier, cap, temperature,
                                         use_reentrant=False))
            else:
                chunks.append(_chunk_logprobs(h, self.weight, y, multiplier, cap, temperature))
            if compute_entropy:
                ent.append(_chunk_entropy(h.detach(), self.weight.detach(), multiplier, cap, temperature))
        out = {"log_probs": torch.cat(chunks).reshape(labels.shape)}
        if compute_entropy:
            out["entropy"] = torch.cat(ent).reshape(labels.shape)
        return out


class MuseGlimmerTextOnlyForCausalLM(MuseGlimmerPreTrainedModel, GenerationMixin):
    config_class = MuseGlimmerConfig
    base_model_prefix = "model"
    _no_split_modules = ["MuseGlimmerTextDecoderLayer"]
    _keys_to_ignore_on_load_unexpected = [r"^model\.vision_tower\.", r"^model\.vision_", r"^model\.perception_",
                                          r"^model\.multi_modal_projector\."]
    #: tells SkyRL's HFModelWrapper to request chunked log-probs instead of logits
    skyrl_fused_logprobs = True

    def __init__(self, config: MuseGlimmerConfig):
        super().__init__(config)
        text = config.text_config
        self.model = _MuseGlimmerTextContainer(config)
        self.lm_head = GlimmerLogprobHead(text.hidden_size, text.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.language_model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.lm_head

    def get_decoder(self):
        return self.model.language_model

    def _logit_constants(self) -> tuple[float, float]:
        text = self.config.text_config
        return float(text.output_multiplier), float(text.final_logit_softcapping)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        skyrl_labels: Optional[torch.LongTensor] = None,
        skyrl_temperature: float = 1.0,
        skyrl_compute_entropy: bool = False,
        use_cache: bool = False,
        **kwargs,
    ):
        # PEFT's PeftModelForCausalLM.forward adds these for causal-LM heads; the text model
        # takes none of them and this head computes log-probs itself.
        for unused in ("labels", "return_dict", "output_attentions", "output_hidden_states"):
            kwargs.pop(unused, None)
        outputs = self.model.language_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        hidden = outputs.last_hidden_state
        multiplier, cap = self._logit_constants()
        if skyrl_labels is None:
            logits = _transform_logits(self.lm_head(hidden), multiplier, cap, 1.0)
            return CausalLMOutputWithPast(logits=logits, past_key_values=outputs.past_key_values)
        return self.lm_head(hidden, labels=skyrl_labels, multiplier=multiplier, cap=cap,
                            temperature=skyrl_temperature, compute_entropy=skyrl_compute_entropy)

