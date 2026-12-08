"""Qwen3's attention with the query/key norms and RoPE as one kernel launch per direction, installed per attention
module on a single-GPU dense full fine-tune, where the step is bound by host dispatch of the small ops it replaces."""

from __future__ import annotations

import functools
import logging

import torch
import transformers.models.qwen3.modeling_qwen3 as qwen3_modeling
from torch import nn

from halo.kernels.qk_norm_rope import qk_norm_rope, warm_qk_norm_rope_kernels
from halo.models.attention.selection import is_flash_attn_implementation
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

logger = logging.getLogger(__name__)


@takes_legacy_cache_names
def _qk_norm_rope_attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    cache=None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``Qwen3Attention.forward`` with ``q_norm``, ``k_norm`` and ``apply_rotary_pos_emb`` as one launch. A cached
    forward runs upstream's."""
    if cache is not None:
        return type(self).forward(self, hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    implementation = self.config._attn_implementation
    cos, sin = position_embeddings
    # A flash kernel transposes back to [B, S, heads, D], so its results are stored that way; SDPA reads them as given.
    query_states, key_states = qk_norm_rope(
        self.q_proj(hidden_states).view(hidden_shape),
        self.k_proj(hidden_states).view(hidden_shape),
        self.q_norm.weight,
        self.k_norm.weight,
        cos,
        sin,
        self.q_norm.variance_epsilon,
        heads_first=not is_flash_attn_implementation(implementation),
    )
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    attention_interface = qwen3_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
        implementation, qwen3_modeling.eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    return self.o_proj(attn_output), attn_weights


def _is_fused_norm(norm: nn.Module, head_dim: int) -> bool:
    """A norm the kernel computes: ``F.rms_norm`` with a ``[head_dim]`` weight and no offset, to one rounding."""
    weight = getattr(norm, "weight", None)
    return (
        isinstance(weight, nn.Parameter)
        and weight.shape == (head_dim,)
        and weight.is_cuda
        and hasattr(norm, "variance_epsilon")
        and getattr(norm, "offset", 0.0) == 0.0
    )


def install_qwen3_qk_norm_rope(model: nn.Module, parallelism_config) -> int:
    """Bind the fused forward on every attention module of a single-GPU dense Qwen3 full fine-tune on CUDA and compile
    its kernels; returns the modules bound, 0 off that scope. Idempotent. Raises where another forward is already bound
    on a module, or where the kernels do not compile."""
    if (
        getattr(getattr(model, "config", None), "model_type", None) != "qwen3"
        or hasattr(model, "peft_config")
        or parallelism_config.world_size != 1
        or parallelism_config.ep_size != 1
        or parallelism_config.pp_size != 1
        or parallelism_config.is_tp_mode
        or parallelism_config.is_cp_mode
    ):
        return 0
    attentions = [
        module
        for module in model.modules()
        if type(module) is qwen3_modeling.Qwen3Attention
        and _is_fused_norm(module.q_norm, module.head_dim)
        and _is_fused_norm(module.k_norm, module.head_dim)
        and module.q_norm.variance_epsilon == module.k_norm.variance_epsilon
    ]
    if not attentions:
        return 0
    verify_upstream_parameters(
        qwen3_modeling.Qwen3Attention.forward,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
        "install_qwen3_qk_norm_rope",
    )
    warmed = set()
    for module in attentions:
        bound = module.__dict__.get("forward")
        if getattr(bound, "func", None) is _qk_norm_rope_attention_forward:
            continue
        if bound is not None:
            raise RuntimeError(
                f"install_qwen3_qk_norm_rope: layer {module.layer_idx}'s attention already has a forward bound "
                f"({bound!r}), which the fused forward would replace. Install only one of the two."
            )
        variant = (
            module.q_norm.weight.device,
            module.q_proj.weight.dtype,
            module.q_norm.weight.dtype,
            module.q_proj.out_features // module.head_dim,
            module.k_proj.out_features // module.head_dim,
            module.head_dim,
            float(module.q_norm.variance_epsilon),
        )
        if variant not in warmed:
            with torch.inference_mode(False), torch.enable_grad():
                warm_qk_norm_rope_kernels(*variant)
            warmed.add(variant)
        module.forward = functools.partial(_qk_norm_rope_attention_forward, module)
    logger.info(f"Fused Q/K RMSNorm + RoPE kernel bound on {len(attentions)} Qwen3 attention modules")
    return len(attentions)
