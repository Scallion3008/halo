"""Gemma 4 router and attention patches: fused router scale-into-RMSNorm, deterministic Triton gather-reduce backward
for ``per_expert_scale[top_k_index]``, and fused Triton QKV RMSNorm + RoPE + transpose."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.gemma4 import modeling_gemma4

from halo.kernels.indexed_scale import indexed_scale
from halo.kernels.qk_norm_rope import (
    fused_norm_rope,
    fused_qk_norm_rope_enabled,
    fused_qkv_norm_rope,
)
from halo.kernels.rmsnorm import rms_norm_gemma
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# The forwards transformers ships, before apply_gemma4_patches replaces them.
UPSTREAM_ROUTER_FORWARD = modeling_gemma4.Gemma4TextRouter.forward
UPSTREAM_ATTENTION_FORWARD = modeling_gemma4.Gemma4TextAttention.forward


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _can_fuse_attention_norms(self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> bool:
    if not (
        fused_qk_norm_rope_enabled()
        and hidden_states.is_cuda
        and hidden_states.ndim == 3
        and cos.is_cuda
        and sin.is_cuda
        and not cos.requires_grad
        and not sin.requires_grad
        and cos.ndim == 3
        and cos.shape == sin.shape
        and cos.shape[-1] == self.head_dim
        and getattr(self.q_norm, "with_scale", True)
        and not _has_hooks(self.q_norm)
    ):
        return False
    if self.is_kv_shared_layer:
        return True
    return (
        getattr(self.k_norm, "with_scale", True)
        and not getattr(self.v_norm, "with_scale", True)
        and self.q_norm.eps == self.k_norm.eps == self.v_norm.eps
        and not _has_hooks(self.k_norm)
        and not _has_hooks(self.v_norm)
    )


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Upstream ``Gemma4TextRouter.forward`` with ``self.scale * self.scalar_root_size`` fused into the router
    RMSNorm (eliminating the saved normalized buffer and trailing elementwise scale) and ``per_expert_scale``
    routed through :func:`indexed_scale`."""
    if hidden_states.is_cuda and self.scale.dtype == hidden_states.dtype and not _has_hooks(self.norm):
        hidden_states = rms_norm_gemma(hidden_states, self.scale * self.scalar_root_size, self.eps)
    else:
        hidden_states = self.norm(hidden_states)
        hidden_states = hidden_states * self.scale * self.scalar_root_size
    expert_scores = self.proj(hidden_states)
    router_probabilities = F.softmax(expert_scores, dim=-1, dtype=torch.float32)
    top_k_weights, top_k_index = torch.topk(router_probabilities, k=self.config.top_k_experts, dim=-1)
    top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
    top_k_weights = top_k_weights * indexed_scale(self.per_expert_scale, top_k_index)
    return router_probabilities, top_k_weights, top_k_index


@takes_legacy_cache_names
def _attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    shared_kv_states,
    cache=None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Upstream ``Gemma4TextAttention.forward`` with Q/K/V RMSNorm, RoPE, and BSHD->BHSD transpose fused into
    one Triton launch per direction on CUDA (falling back to upstream elsewhere)."""
    cos, sin = position_embeddings
    if not _can_fuse_attention_norms(self, hidden_states, cos, sin):
        return UPSTREAM_ATTENTION_FORWARD(
            self, hidden_states, position_embeddings, attention_mask, shared_kv_states, cache=cache, **kwargs
        )

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states = self.q_proj(hidden_states).view(hidden_shape)
    if self.is_kv_shared_layer:
        query_states = fused_norm_rope(query_states, self.q_norm.weight, cos, sin, eps=self.q_norm.eps)
        key_states, value_states = shared_kv_states[self.layer_type]
    else:
        key_states = self.k_proj(hidden_states).view(hidden_shape)
        value_states = self.v_proj(hidden_states).view(hidden_shape) if self.v_proj is not None else None
        query_states, key_states, value_states = fused_qkv_norm_rope(
            query_states,
            key_states,
            value_states,
            self.q_norm.weight,
            self.k_norm.weight,
            cos,
            sin,
            eps=self.q_norm.eps,
        )
        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

    if self.store_full_length_kv:
        shared_kv_states[self.layer_type] = key_states, value_states

    attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, modeling_gemma4.eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def apply_gemma4_patches() -> None:
    """Idempotent."""
    router = modeling_gemma4.Gemma4TextRouter
    if router.forward is not _router_forward:
        verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
        patch_layer_forward(router, _router_forward)

    attn = modeling_gemma4.Gemma4TextAttention
    if attn.forward is not _attention_forward:
        verify_upstream_parameters(
            attn.forward,
            ("self", "hidden_states", "position_embeddings", "attention_mask", "shared_kv_states", "cache", "kwargs"),
            "_attention_forward",
        )
        patch_layer_forward(attn, _attention_forward)
