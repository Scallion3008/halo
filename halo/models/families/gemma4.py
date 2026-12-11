"""Gemma 4 patches: fused router scale-into-RMSNorm, deterministic Triton gather-reduce backward for
``per_expert_scale[top_k_index]``, joint QKV projection + packed Triton QKV RMSNorm/RoPE/transpose, joint Gate+Up
projection + packed Triton GLU for ``Gemma4TextMLP``, and a text-only ``Gemma4Model.forward`` fast path."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.gemma4 import modeling_gemma4

from halo.env import env_flag
from halo.kernels.fused_glu import resolve_fused_glu_mul
from halo.kernels.indexed_scale import indexed_scale
from halo.kernels.joint_linear import can_use_joint_linear, joint_linear
from halo.kernels.qk_norm_rope import (
    fused_norm_rope,
    fused_qk_norm_rope_enabled,
    fused_qkv_norm_rope,
    fused_qkv_norm_rope_packed,
)
from halo.kernels.rmsnorm import rms_norm_gemma
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# The classes/forwards transformers ships, before apply_gemma4_patches replaces them.
UPSTREAM_ROUTER_FORWARD = modeling_gemma4.Gemma4TextRouter.forward
UPSTREAM_ATTENTION_FORWARD = modeling_gemma4.Gemma4TextAttention.forward
UPSTREAM_MLP_CLASS = modeling_gemma4.Gemma4TextMLP
UPSTREAM_MLP_FORWARD = modeling_gemma4.Gemma4TextMLP.forward
UPSTREAM_MODEL_FORWARD = modeling_gemma4.Gemma4Model.forward

_PATCHED_MARKER = "_halo_liger_patched_role"
_GLU_MUL_ATTR = "_halo_glu_mul"
_UNSET = object()


def gemma4_text_fast_path_enabled() -> bool:
    """Whether ``Gemma4Model.forward`` takes the text-only fast path when no media inputs are passed
    (``HALO_GEMMA4_TEXT_FAST_PATH``, default on)."""
    return env_flag("HALO_GEMMA4_TEXT_FAST_PATH", True)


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
    """Upstream ``Gemma4TextAttention.forward`` with joint Q/K(/V) projection and Q/K/V RMSNorm, RoPE, and
    BSHD->BHSD transpose fused into one Triton launch per direction on CUDA (falling back cleanly elsewhere)."""
    cos, sin = position_embeddings
    if not _can_fuse_attention_norms(self, hidden_states, cos, sin):
        return UPSTREAM_ATTENTION_FORWARD(
            self, hidden_states, position_embeddings, attention_mask, shared_kv_states, cache=cache, **kwargs
        )

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    if self.is_kv_shared_layer:
        query_states = self.q_proj(hidden_states).view(hidden_shape)
        query_states = fused_norm_rope(query_states, self.q_norm.weight, cos, sin, eps=self.q_norm.eps)
        key_states, value_states = shared_kv_states[self.layer_type]
    else:
        k_eq_v = self.v_proj is None
        qkv_projs = (self.q_proj, self.k_proj) if k_eq_v else (self.q_proj, self.k_proj, self.v_proj)
        if (
            can_use_joint_linear(hidden_states, qkv_projs)
            and self.q_proj.out_features % self.head_dim == 0
            and self.k_proj.out_features % self.head_dim == 0
            and (k_eq_v or self.v_proj.out_features == self.k_proj.out_features)
        ):
            hq = self.q_proj.out_features // self.head_dim
            hkv = self.k_proj.out_features // self.head_dim
            qkv = joint_linear(hidden_states, *(m.weight for m in qkv_projs))
            query_states, key_states, value_states = fused_qkv_norm_rope_packed(
                qkv,
                hq,
                hkv,
                self.head_dim,
                self.q_norm.weight,
                self.k_norm.weight,
                cos,
                sin,
                k_eq_v=k_eq_v,
                eps=self.q_norm.eps,
            )
        else:
            query_states = self.q_proj(hidden_states).view(hidden_shape)
            key_states = self.k_proj(hidden_states).view(hidden_shape)
            value_states = self.v_proj(hidden_states).view(hidden_shape) if not k_eq_v else None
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


def _gemma4_dense_mlp_mid(
    mlp: nn.Module,
    gate_proj: nn.Module,
    up_proj: nn.Module,
    act_fn: object,
    x: torch.Tensor,
) -> torch.Tensor:
    glu_mul = getattr(mlp, _GLU_MUL_ATTR, _UNSET)
    if glu_mul is _UNSET:
        glu_mul = resolve_fused_glu_mul(act_fn)
        setattr(mlp, _GLU_MUL_ATTR, glu_mul)
    if (
        can_use_joint_linear(x, (gate_proj, up_proj))
        and gate_proj.out_features == up_proj.out_features
    ):
        gate_up = joint_linear(x, gate_proj.weight, up_proj.weight)
        if glu_mul is not None:
            return glu_mul.packed(gate_up)
        gate, up = gate_up.chunk(2, dim=-1)
        return act_fn(gate) * up
    gate = gate_proj(x)
    up = up_proj(x)
    return glu_mul(gate, up) if glu_mul is not None else act_fn(gate) * up


def gemma4_dense_mlp_phase1(mlp: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """First half of ``Gemma4TextMLP`` (``act(gate_proj(x)) * up_proj(x)``) using a joint ``gate+up`` GEMM and
    packed Triton GLU when eligible, exposed for EP side-stream split-MLP callers as well as ``Gemma4TextMLP``."""
    return _gemma4_dense_mlp_mid(mlp, mlp.gate_proj, mlp.up_proj, getattr(mlp, "act_fn", None), x)


# Kept free of type annotations on `self`/`x`/return so Liger's AST check on canonical GLU attributes
# (`test_declared_glu_mlps_are_the_canonical_gated_body`) sees only `{down_proj, gate_proj, up_proj, act_fn}`.
def _mlp_forward(self, x):
    return self.down_proj(_gemma4_dense_mlp_mid(self, self.gate_proj, self.up_proj, self.act_fn, x))


def _build_joint_glu_mlp_class(original: type) -> type:
    class _Gemma4JointGluMLP(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            setattr(self, _GLU_MUL_ATTR, resolve_fused_glu_mul(getattr(self, "act_fn", None)))

        forward = _mlp_forward

    _Gemma4JointGluMLP.__name__ = original.__name__
    _Gemma4JointGluMLP.__qualname__ = original.__qualname__
    _Gemma4JointGluMLP.__module__ = original.__module__
    setattr(_Gemma4JointGluMLP, _PATCHED_MARKER, "glu_mlp")
    return _Gemma4JointGluMLP


def _can_use_text_only_fast_path(
    self,
    input_ids: torch.Tensor | None,
    pixel_values: torch.Tensor | None,
    pixel_values_videos: torch.Tensor | None,
    input_features: torch.Tensor | None,
    mm_token_type_ids: torch.Tensor | None,
    inputs_embeds: torch.Tensor | None,
    per_layer_inputs: torch.Tensor | None,
    mm_encoder_outputs: object | None,
) -> bool:
    if not gemma4_text_fast_path_enabled():
        return False
    if (
        input_ids is None
        or inputs_embeds is not None
        or per_layer_inputs is not None
        or pixel_values is not None
        or pixel_values_videos is not None
        or input_features is not None
        or mm_encoder_outputs is not None
        or mm_token_type_ids is not None
    ):
        return False
    if type(self).get_placeholder_mask is not modeling_gemma4.Gemma4Model.get_placeholder_mask:
        return False
    if input_ids.is_cuda:
        return True
    # On CPU (including synthetic unit tests with tiny vocab_size and small image_token_id), check directly
    # whether any in-vocab media placeholder token appears in input_ids so behavior stays bit-exact.
    cfg = self.config
    vocab_size = cfg.get_text_config().vocab_size
    placeholder_ids = tuple(
        tid
        for tid in (
            getattr(cfg, "image_token_id", None),
            getattr(cfg, "video_token_id", None),
            getattr(cfg, "audio_token_id", None),
        )
        if tid is not None and 0 <= tid < vocab_size
    )
    if not placeholder_ids:
        return True
    return not any(bool((input_ids == tid).any()) for tid in placeholder_ids)


@takes_legacy_cache_names
def _model_forward(
    self,
    input_ids: torch.LongTensor | None = None,
    pixel_values: torch.Tensor | None = None,
    pixel_values_videos: torch.Tensor | None = None,
    input_features: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    input_features_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    mm_token_type_ids: torch.LongTensor | None = None,
    inputs_embeds: torch.Tensor | None = None,
    use_cache: bool | None = None,
    image_position_ids: torch.LongTensor | None = None,
    video_position_ids: torch.LongTensor | None = None,
    num_frames_per_video: torch.LongTensor | None = None,
    per_layer_inputs: torch.Tensor | None = None,
    mm_encoder_outputs=None,
    **kwargs,
):
    """Text-only fast path for ``Gemma4Model.forward``: when no media inputs or ``mm_token_type_ids`` are passed,
    delegates directly to ``self.language_model`` without running ``get_placeholder_mask``, ``input_ids.clone()``,
    or ``torch.where``."""
    if not _can_use_text_only_fast_path(
        self,
        input_ids,
        pixel_values,
        pixel_values_videos,
        input_features,
        mm_token_type_ids,
        inputs_embeds,
        per_layer_inputs,
        mm_encoder_outputs,
    ):
        return UPSTREAM_MODEL_FORWARD(
            self,
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            input_features=input_features,
            attention_mask=attention_mask,
            input_features_mask=input_features_mask,
            position_ids=position_ids,
            cache=cache,
            mm_token_type_ids=mm_token_type_ids,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            image_position_ids=image_position_ids,
            video_position_ids=video_position_ids,
            num_frames_per_video=num_frames_per_video,
            per_layer_inputs=per_layer_inputs,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )

    return_dict = kwargs.pop("return_dict", None)
    use_return_dict = self.config.use_return_dict if return_dict is None else return_dict
    if use_cache is None:
        use_cache = getattr(self.config, "use_cache", None)
    for flag in ("output_attentions", "output_hidden_states", "output_router_logits"):
        if flag not in kwargs and getattr(self.config, flag, False):
            kwargs[flag] = True

    outputs = self.language_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        use_cache=use_cache,
        return_dict=True,
        **kwargs,
    )
    result = modeling_gemma4.Gemma4ModelOutputWithPast(
        **outputs,
        image_outputs=None,
        audio_outputs=None,
    )
    return result if use_return_dict else result.to_tuple()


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

    mlp = modeling_gemma4.Gemma4TextMLP
    if mlp.forward is not _mlp_forward:
        if getattr(mlp, _PATCHED_MARKER, None) == "glu_mlp":
            patch_layer_forward(mlp, _mlp_forward)
        else:
            verify_upstream_parameters(mlp.forward, ("self", "x"), "_mlp_forward")
            modeling_gemma4.Gemma4TextMLP = _build_joint_glu_mlp_class(mlp)

    model_cls = modeling_gemma4.Gemma4Model
    if model_cls.forward is not _model_forward:
        verify_upstream_parameters(
            model_cls.forward,
            (
                "self",
                "input_ids",
                "pixel_values",
                "pixel_values_videos",
                "input_features",
                "attention_mask",
                "input_features_mask",
                "position_ids",
                "cache",
                "mm_token_type_ids",
                "inputs_embeds",
                "use_cache",
                "image_position_ids",
                "video_position_ids",
                "num_frames_per_video",
                "per_layer_inputs",
                "mm_encoder_outputs",
                "kwargs",
            ),
            "_model_forward",
        )
        patch_layer_forward(model_cls, _model_forward)
