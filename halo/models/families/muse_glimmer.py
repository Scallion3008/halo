"""Fused Triton norms, attention glue, post-norm residuals and cached supervised head CE for Muse Glimmer."""

from __future__ import annotations

import torch
from liger_kernel.transformers import LigerRMSNorm
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import env_flag, env_float, env_int
from halo.kernels.centered_rmsnorm import centered_rmsnorm_add_frozen_weight, centered_rmsnorm_frozen_weight
from halo.kernels.fused_mul_sigmoid import fused_mul_sigmoid
from halo.kernels.fused_qk_norm_rope import fused_qk_norm_rope
from halo.kernels.strided_rmsnorm import strided_rmsnorm_unscaled
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.gradient_checkpointing_plan import plan_layers
from halo.models.head_transform import resolve_head_transform
from halo.models.peft_lora_fast import try_joint_lora_3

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
UPSTREAM_COND_GEN_CLS = getattr(modeling_muse_glimmer, "MuseGlimmerForConditionalGeneration", None)
UPSTREAM_COND_GEN_FORWARD = UPSTREAM_COND_GEN_CLS.forward if UPSTREAM_COND_GEN_CLS is not None else None
_SUPERVISED_HEAD_MIN_TOKENS = env_int("HALO_MUSE_GLIMMER_SUPERVISED_HEAD_MIN_TOKENS", 2048)
_FUSED_HEAD_CE_MIN_TOKENS = env_int("HALO_MUSE_GLIMMER_FUSED_HEAD_CE_MIN_TOKENS", 2048)
_ADAPTIVE_GC = env_flag("HALO_MUSE_GLIMMER_ADAPTIVE_GC", True)
_GC_BUDGET_FRACTION = env_float("HALO_MUSE_GLIMMER_GC_BUDGET_FRACTION", 0.85)
_HEAD_TRANSFORM_ATTR = "_halo_glimmer_head_transform"
_ADAPTIVE_GC_ATTR = "_halo_glimmer_adaptive_gc_state"
_MIN_BYTES_PER_TOKEN_LAYER = 200 * 1024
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

    joint = try_joint_lora_3(hidden_states, self.q_proj, self.k_proj, self.v_proj, self.training)
    if joint is not None:
        q_raw, k_raw, v_raw = joint
        q_bsh = q_raw.view(hidden_shape)
        k_bsh = k_raw.view(hidden_shape)
        v_bsh = v_raw.view(hidden_shape)
    else:
        q_bsh = self.q_proj(hidden_states).view(hidden_shape)
        k_bsh = self.k_proj(hidden_states).view(hidden_shape)
        v_bsh = self.v_proj(hidden_states).view(hidden_shape)

    query_states, key_states = fused_qk_norm_rope(
        q_bsh, k_bsh, cos, sin, _norm_eps(self.qk_norm), float(self.qk_scale_factor)
    )

    value_states = v_bsh.transpose(1, 2)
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


def _fused_cond_gen_forward(self, *args, **kwargs):
    labels = kwargs.get("labels")
    shift_labels = kwargs.get("shift_labels")
    head = getattr(self, "lm_head", None)
    logits_to_keep = kwargs.get("logits_to_keep", 0)
    if (
        not self.training
        or not torch.is_grad_enabled()
        or (labels is None and shift_labels is None)
        or not isinstance(head, torch.nn.Linear)
        or type(head).forward is not torch.nn.Linear.forward
        or head.bias is not None
        or head.weight.requires_grad
        or not head.weight.is_cuda
        or logits_to_keep != 0
        or kwargs.get("return_dict", True) is False
    ):
        return UPSTREAM_COND_GEN_FORWARD(self, *args, **kwargs)

    model_kwargs = dict(kwargs)
    labels = model_kwargs.pop("labels", None)
    shift_labels = model_kwargs.pop("shift_labels", None)
    num_items_in_batch = model_kwargs.pop("num_items_in_batch", None)
    return_token_accuracy = bool(model_kwargs.pop("return_token_accuracy", False))
    model_kwargs.pop("logits_to_keep", None)
    model_kwargs["return_dict"] = True

    ref_targets = shift_labels if shift_labels is not None else labels
    if _ADAPTIVE_GC and ref_targets is not None:
        _maybe_update_adaptive_gc(self, int(ref_targets.numel()), head.weight.device)

    outputs = self.model(*args, **model_kwargs)
    hidden = outputs.last_hidden_state
    if not hidden.is_cuda:
        return UPSTREAM_COND_GEN_FORWARD(self, *args, **kwargs)

    transform = getattr(self, _HEAD_TRANSFORM_ATTR, None)
    if transform is None:
        transform = resolve_head_transform(self)
        setattr(self, _HEAD_TRANSFORM_ATTR, transform)
    weight, bias = transform.kept_rows(head.weight, head.bias)
    weight = weight.detach()
    scaled_hidden = transform.scale_hidden(hidden)
    flat_hidden = scaled_hidden.reshape(-1, scaled_hidden.shape[-1])
    if shift_labels is None:
        flat_targets = torch.nn.functional.pad(labels, (0, 1), value=-100)[:, 1:].reshape(-1)
    else:
        flat_targets = shift_labels.reshape(-1)

    n_tokens = flat_hidden.shape[0]
    n_valid: int | None = None
    if n_tokens >= _SUPERVISED_HEAD_MIN_TOKENS:
        valid_idx = torch.nonzero(flat_targets != -100, as_tuple=False).squeeze(-1)
        n_valid = int(valid_idx.numel())
        if n_valid == 0:
            out = CausalLMOutputWithPast(
                loss=hidden.sum() * 0.0,
                logits=None,
                past_key_values=getattr(outputs, "past_key_values", None),
                hidden_states=getattr(outputs, "hidden_states", None),
                attentions=getattr(outputs, "attentions", None),
            )
            if return_token_accuracy:
                out.token_accuracy = torch.zeros((), device=hidden.device, dtype=torch.float32)
            return out
        if n_valid < n_tokens:
            flat_hidden = flat_hidden.index_select(0, valid_idx)
            flat_targets = flat_targets.index_select(0, valid_idx)

    pred_tokens = None
    if flat_hidden.shape[0] >= _FUSED_HEAD_CE_MIN_TOKENS:
        liger_hidden = flat_hidden * transform.logit_scale if transform.logit_scale is not None else flat_hidden
        res = liger_fused_linear_cross_entropy(
            liger_hidden,
            weight,
            flat_targets,
            bias,
            ignore_index=-100,
            reduction="sum",
            softcap=transform.softcap,
            accum_dtype=torch.float32,
            return_predicted_tokens=return_token_accuracy,
        )
        loss_sum = res.loss if hasattr(res, "loss") else (res[0] if isinstance(res, tuple) else res)
        pred_tokens = (
            getattr(res, "predicted_tokens", None)
            if hasattr(res, "loss")
            else (res[1] if isinstance(res, tuple) and len(res) > 1 else None)
        )
    else:
        logits = torch.nn.functional.linear(flat_hidden, weight, bias)
        logits = transform.scale_logits(logits)
        loss_sum = torch.nn.functional.cross_entropy(
            logits.float(), flat_targets, ignore_index=-100, reduction="sum"
        )
        if return_token_accuracy:
            pred_tokens = logits.detach().argmax(dim=-1)

    if num_items_in_batch is not None:
        loss = loss_sum / num_items_in_batch
    elif n_valid is not None:
        loss = loss_sum / max(n_valid, 1)
    else:
        valid = (flat_targets != -100).sum().clamp(min=1)
        loss = loss_sum / valid

    out = CausalLMOutputWithPast(
        loss=loss,
        logits=None,
        past_key_values=getattr(outputs, "past_key_values", None),
        hidden_states=getattr(outputs, "hidden_states", None),
        attentions=getattr(outputs, "attentions", None),
    )
    if return_token_accuracy and pred_tokens is not None:
        valid_mask = flat_targets != -100
        out.token_accuracy = ((pred_tokens == flat_targets) & valid_mask).sum().float() / valid_mask.sum().clamp(min=1)
    return out


def _select_uncheckpointed_indices(layers: list, n_uncheck: int) -> set[int]:
    """Prioritize full-attention O(S^2) layers first, then evenly spaced sliding-window layers."""
    if n_uncheck <= 0:
        return set()
    if n_uncheck >= len(layers):
        return set(range(len(layers)))
    full_idx = [
        i for i, layer in enumerate(layers) if getattr(getattr(layer, "self_attn", None), "sliding_window", None) is None
    ]
    chosen = set(full_idx[:n_uncheck])
    remaining = n_uncheck - len(chosen)
    if remaining > 0:
        slide_idx = [i for i in range(len(layers)) if i not in chosen]
        if remaining >= len(slide_idx):
            chosen.update(slide_idx)
        else:
            step = len(slide_idx) / remaining
            chosen.update(slide_idx[int(k * step)] for k in range(remaining))
    return chosen


def _maybe_update_adaptive_gc(model: torch.nn.Module, n_tokens: int, device: torch.device) -> None:
    """Measure one uncheckpointed layer on step 1, then relax checkpointing within the VRAM budget on step 2."""
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        return
    state = getattr(model, _ADAPTIVE_GC_ATTR, None)
    if state is None:
        layers = plan_layers(model)
        if len(layers) < 4 or not all(getattr(layer, "gradient_checkpointing", False) for layer in layers):
            setattr(model, _ADAPTIVE_GC_ATTR, {"stage": "disabled"})
            return
        state = {"stage": "probing", "n_tokens": n_tokens, "layers": layers, "m0": 0, "per_layer": 0}
        setattr(model, _ADAPTIVE_GC_ATTR, state)
        layer0 = layers[0]
        layer0.gradient_checkpointing = False
        handles: list = []

        def _pre(_mod, _inp):
            state["m0"] = torch.cuda.memory_allocated(device)

        def _post(_mod, _inp, _out):
            state["per_layer"] = max(0, torch.cuda.memory_allocated(device) - state["m0"])
            for h in handles:
                h.remove()
            handles.clear()

        handles.append(layer0.register_forward_pre_hook(_pre))
        handles.append(layer0.register_forward_hook(_post))
        return

    stage = state["stage"]
    if stage in ("disabled", "fallback"):
        return
    layers = state["layers"]
    if n_tokens > state["n_tokens"]:
        for layer in layers:
            layer.gradient_checkpointing = True
        state["stage"] = "fallback"
        return
    if stage == "probing":
        step1_peak = torch.cuda.max_memory_allocated(device)
        step1_res = torch.cuda.max_memory_reserved(device)
        total_vram = torch.cuda.get_device_properties(device).total_memory
        budget = int(total_vram * _GC_BUDGET_FRACTION)
        used = max(step1_peak, int(step1_res * 0.95))
        headroom = max(0, budget - used)
        per_layer = max(state["per_layer"], state["n_tokens"] * _MIN_BYTES_PER_TOKEN_LAYER)
        n_uncheck = min(len(layers), 1 + int(headroom // int(per_layer * 1.15)))
        uncheck_set = _select_uncheckpointed_indices(layers, n_uncheck)
        for i, layer in enumerate(layers):
            layer.gradient_checkpointing = i not in uncheck_set
        state["stage"] = "active"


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
    if (
        env_flag("HALO_MUSE_GLIMMER_FUSED_HEAD_CE", True)
        and UPSTREAM_COND_GEN_CLS is not None
        and UPSTREAM_COND_GEN_CLS.forward is not _fused_cond_gen_forward
    ):
        patch_layer_forward(UPSTREAM_COND_GEN_CLS, _fused_cond_gen_forward)
