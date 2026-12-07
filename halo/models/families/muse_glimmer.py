"""Persistent Triton centered RMSNorm (skipping frozen dW) + native F.rms_norm for Muse Glimmer."""

from __future__ import annotations

import torch
from liger_kernel.transformers import LigerRMSNorm
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import env_flag
from halo.kernels.centered_rmsnorm import centered_rmsnorm_add_frozen_weight, centered_rmsnorm_frozen_weight
from halo.kernels.fused_mul_sigmoid import fused_mul_sigmoid
from halo.kernels.fused_qk_norm_rope import fused_qk_norm_rope
from halo.kernels.strided_rmsnorm import strided_rmsnorm_unscaled
from halo.models.gradient_checkpointing import patch_layer_forward

UPSTREAM_CENTERED_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
UPSTREAM_RMS_NORM_CLS = getattr(modeling_muse_glimmer, "MuseGlimmerRMSNorm", None) or getattr(
    modeling_muse_glimmer, "MuseGlimmerTextRMSNorm", None
)
UPSTREAM_RMS_NORM_FORWARD = UPSTREAM_RMS_NORM_CLS.forward if UPSTREAM_RMS_NORM_CLS is not None else None
UPSTREAM_TEXT_ATTN_FORWARD = modeling_muse_glimmer.MuseGlimmerTextAttention.forward
UPSTREAM_DECODER_LAYER_CLS = getattr(modeling_muse_glimmer, "MuseGlimmerTextDecoderLayer", None)
UPSTREAM_DECODER_LAYER_FORWARD = (
    UPSTREAM_DECODER_LAYER_CLS.forward if UPSTREAM_DECODER_LAYER_CLS is not None else None
)
_MAX_PERSISTENT_COLS = 16384
_MAX_STRIDED_RMS_COLS = 1024
_MAX_ROPE_DIM = 512


def _norm_eps(module: torch.nn.Module) -> float:
    eps = getattr(module, "variance_epsilon", None)
    if eps is None:
        eps = getattr(module, "eps", None)
    if eps is None:
        raise AttributeError(f"{type(module).__name__} exposes neither variance_epsilon nor eps")
    return float(eps)


def _centered_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if not hidden_states.is_cuda:
        return UPSTREAM_CENTERED_RMS_NORM_FORWARD(self, hidden_states)
    eps = _norm_eps(self)
    if not self.weight.requires_grad and hidden_states.shape[-1] <= _MAX_PERSISTENT_COLS:
        return centered_rmsnorm_frozen_weight(hidden_states, self.weight, eps)
    if not hasattr(self, "casting_mode"):
        self.variance_epsilon = eps
        self.offset = 1.0
        self.casting_mode = "gemma"
        self.in_place = False
        self.row_mode = None
    return LigerRMSNorm.forward(self, hidden_states)


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if not hidden_states.is_cuda:
        return UPSTREAM_RMS_NORM_FORWARD(self, hidden_states)
    with_scale = getattr(self, "with_scale", hasattr(self, "weight"))
    weight = getattr(self, "weight", None) if with_scale else None
    eps = _norm_eps(self)
    if (
        weight is None
        and hidden_states.ndim == 4
        and hidden_states.shape[-1] <= _MAX_STRIDED_RMS_COLS
        and hidden_states.stride(-1) == 1
    ):
        return strided_rmsnorm_unscaled(hidden_states, eps)
    shape = (hidden_states.shape[-1],)
    if weight is not None and weight.dtype != hidden_states.dtype:
        return torch.nn.functional.rms_norm(hidden_states.float(), shape, weight.float(), eps).type_as(hidden_states)
    return torch.nn.functional.rms_norm(hidden_states, shape, weight, eps)


def _fused_attn_glue_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    cache=None,
    **kwargs,
):
    if (
        not hidden_states.is_cuda
        or ("past_key_values" in kwargs and cache is None)
        or getattr(self.qk_norm, "with_scale", False)
        or self.head_dim % 2 != 0
        or self.head_dim > _MAX_ROPE_DIM
    ):
        return UPSTREAM_TEXT_ATTN_FORWARD(
            self,
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
            **kwargs,
        )
    if position_embeddings is not None:
        cos, sin = position_embeddings
        if cos.ndim != 3 or sin.ndim != 3 or cos.requires_grad or sin.requires_grad:
            return UPSTREAM_TEXT_ATTN_FORWARD(
                self,
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache=cache,
                **kwargs,
            )
    else:
        cos = sin = None

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    q_bsh = self.q_proj(hidden_states).view(hidden_shape)
    k_bsh = self.k_proj(hidden_states).view(hidden_shape)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    query_states, key_states = fused_qk_norm_rope(
        q_bsh, k_bsh, cos, sin, _norm_eps(self.qk_norm), float(self.qk_scale_factor)
    )

    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

    attention_interface = modeling_muse_glimmer.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, modeling_muse_glimmer.eager_attention_forward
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

    attn_output = attn_output.reshape(*input_shape, -1)
    if not attn_output.is_contiguous():
        attn_output = attn_output.contiguous()
    attn_output = fused_mul_sigmoid(attn_output, self.gate_proj(hidden_states))
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def _fused_decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    **kwargs,
):
    post_attn = self.post_attention_layernorm
    post_ffn = self.post_feedforward_layernorm
    if (
        not hidden_states.is_cuda
        or ("past_key_values" in kwargs and cache is None)
        or post_attn.weight.requires_grad
        or post_ffn.weight.requires_grad
        or hidden_states.shape[-1] > _MAX_PERSISTENT_COLS
    ):
        return UPSTREAM_DECODER_LAYER_FORWARD(
            self,
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )

    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)
    hidden_states, _ = self.self_attn(
        hidden_states=hidden_states,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        **kwargs,
    )
    hidden_states = centered_rmsnorm_add_frozen_weight(hidden_states, residual, post_attn.weight, _norm_eps(post_attn))

    residual = hidden_states
    hidden_states = self.pre_feedforward_layernorm(hidden_states)
    hidden_states = self.mlp(hidden_states)
    return centered_rmsnorm_add_frozen_weight(hidden_states, residual, post_ffn.weight, _norm_eps(post_ffn))


def apply_muse_glimmer_patches() -> None:
    """Idempotent. Controlled by ``HALO_MUSE_GLIMMER_FUSED_*`` env vars (default on)."""
    if env_flag("HALO_MUSE_GLIMMER_FUSED_NORM", True):
        centered = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
        if centered.forward is not _centered_rms_norm_forward:
            patch_layer_forward(centered, _centered_rms_norm_forward)
        if UPSTREAM_RMS_NORM_CLS is not None and UPSTREAM_RMS_NORM_CLS.forward is not _rms_norm_forward:
            patch_layer_forward(UPSTREAM_RMS_NORM_CLS, _rms_norm_forward)
    if env_flag("HALO_MUSE_GLIMMER_FUSED_ATTN_GLUE", True):
        attn_cls = modeling_muse_glimmer.MuseGlimmerTextAttention
        if attn_cls.forward is not _fused_attn_glue_forward:
            patch_layer_forward(attn_cls, _fused_attn_glue_forward)
    if (
        env_flag("HALO_MUSE_GLIMMER_FUSED_POSTNORM_RES", True)
        and UPSTREAM_DECODER_LAYER_CLS is not None
        and UPSTREAM_DECODER_LAYER_CLS.forward is not _fused_decoder_layer_forward
    ):
        patch_layer_forward(UPSTREAM_DECODER_LAYER_CLS, _fused_decoder_layer_forward)
