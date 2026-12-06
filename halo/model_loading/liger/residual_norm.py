"""Fused cross-layer residual-add + RMSNorm for Nemotron-H decoder blocks and final norm.

Defers each block's residual addition into the next block's RMSNorm (or ``norm_f``) when doing so adds
no persistent checkpoint memory, preserving FSDP2 hooks, selective gradient checkpointing, and MTP hooks.
"""

from __future__ import annotations

import functools
from types import ModuleType

import torch
import torch.nn as nn

from halo.kernels.fused_rms_norm import blackwell_rms_norm_enabled, meets_fused_rms_norm_threshold
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters

_PATCHED_ATTR = "_halo_residual_norm_patched"
_BLOCK_PARAMS = ("self", "hidden_states", "cache", "attention_mask", "position_ids", "use_cache", "kwargs")
_MODEL_PARAMS = ("self", "input_ids", "inputs_embeds", "position_ids", "cache", "use_cache", "attention_mask", "kwargs")
_CAPTURE_KWARGS = ("output_hidden_states", "output_attentions", "output_router_logits")


def _can_fuse_norm(norm: nn.Module) -> bool:
    return (
        getattr(norm, "native_rms_casting_mode", None) is not None
        and bool(getattr(norm, "with_scale", True))
        and isinstance(getattr(norm, "weight", None), torch.Tensor)
    )


def _layer_is_checkpointed(layer: nn.Module, grad_enabled: bool) -> bool:
    return bool(grad_enabled and getattr(layer, "gradient_checkpointing", False) and layer.training)


def _has_mtp_pre_hook(layer: nn.Module) -> bool:
    return any(
        getattr(hook, "__module__", "").startswith("halo.models.mtp")
        for hook in layer._forward_pre_hooks.values()
    )


def _should_use_stock_model_forward(
    model: nn.Module,
    input_ids: torch.LongTensor | None,
    inputs_embeds: torch.Tensor | None,
    cache,
    use_cache: bool | None,
    kwargs: dict,
) -> bool:
    if not blackwell_rms_norm_enabled() or not model.layers:
        return True
    if (input_ids is None) == (inputs_embeds is None):
        return True
    src = inputs_embeds if inputs_embeds is not None else input_ids
    if src.is_cuda:
        n_elems = inputs_embeds.numel() if inputs_embeds is not None else input_ids.numel() * model.config.hidden_size
        if not meets_fused_rms_norm_threshold(n_elems):
            return True
    effective_use_cache = use_cache if use_cache is not None else getattr(model.config, "use_cache", False)
    if effective_use_cache or cache is not None or kwargs.get("past_key_values") is not None:
        return True
    if kwargs.get("return_dict") is False or getattr(model.config, "return_dict", True) is False:
        return True
    return any(kwargs.get(flag) or getattr(model.config, flag, False) for flag in _CAPTURE_KWARGS)


def _build_block_forward(original_forward):
    @functools.wraps(original_forward)
    def forward(
        self,
        hidden_states,
        cache=None,
        attention_mask=None,
        position_ids=None,
        use_cache=False,
        _residual=None,
        _defer_residual=False,
        **kwargs,
    ):
        if _residual is None and not _defer_residual:
            return original_forward(
                self,
                hidden_states,
                cache=cache,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=use_cache,
                **kwargs,
            )

        weight = self.norm.weight
        if _residual is not None:
            if _can_fuse_norm(self.norm) and hidden_states.dtype == _residual.dtype == weight.dtype:
                hidden_states, residual = self.norm(hidden_states, _residual)
            else:
                residual = _residual + hidden_states
                hidden_states = self.norm(residual.to(dtype=weight.dtype))
        else:
            # View ensures reentrant checkpointing never receives a bare input tensor as an output leaf.
            residual = hidden_states.view_as(hidden_states) if _defer_residual else hidden_states
            hidden_states = self.norm(hidden_states.to(dtype=weight.dtype))

        if self.block_type == "linear_attention":
            hidden_states = self.mixer(
                hidden_states,
                cache=cache,
                attention_mask=attention_mask,
                **kwargs,
            )
        elif self.block_type == "full_attention":
            hidden_states, _ = self.mixer(
                hidden_states=hidden_states,
                cache=cache,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=use_cache,
                **kwargs,
            )
        else:
            hidden_states = self.mixer(hidden_states)

        if _defer_residual:
            return hidden_states, residual
        return residual + hidden_states

    setattr(forward, _PATCHED_ATTR, True)
    return forward


def _build_model_forward(module: ModuleType, original_forward):
    create_causal_mask = module.create_causal_mask
    create_recurrent_attention_mask = module.create_recurrent_attention_mask
    output_cls = module.MoeModelOutputWithPast

    @functools.wraps(original_forward)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        use_cache: bool | None = None,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ):
        if _should_use_stock_model_forward(self, input_ids, inputs_embeds, cache, use_cache, kwargs):
            return original_forward(
                self,
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                position_ids=position_ids,
                cache=cache,
                use_cache=use_cache,
                attention_mask=attention_mask,
                **kwargs,
            )

        layer_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k not in (*_CAPTURE_KWARGS, "return_dict", "past_key_values")
        }

        if inputs_embeds is None:
            inputs_embeds = self.embeddings(input_ids)
        hidden_states = inputs_embeds

        if position_ids is None:
            position_ids = torch.arange(hidden_states.shape[1], device=hidden_states.device).unsqueeze(0)

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": None,
                "position_ids": position_ids,
            }
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
                "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
            }

        grad_enabled = torch.is_grad_enabled()
        layers = self.layers
        n_layers = len(layers)
        residual: torch.Tensor | None = None

        for layer_idx, mixer_block in enumerate(layers):
            has_mtp = _has_mtp_pre_hook(mixer_block)
            if has_mtp and residual is not None:
                hidden_states = residual + hidden_states
                residual = None

            curr_ckpt = _layer_is_checkpointed(mixer_block, grad_enabled)
            if has_mtp:
                defer_next = False
            elif layer_idx + 1 < n_layers:
                next_layer = layers[layer_idx + 1]
                next_ckpt = _layer_is_checkpointed(next_layer, grad_enabled)
                # Never carry a 2-tensor deferred residual across ckpt->ckpt (would double checkpoint input memory).
                # When either side is un-checkpointed, persistent saved-tensor bytes stay identical to unfused.
                defer_next = (
                    not (curr_ckpt and next_ckpt)
                    and _can_fuse_norm(next_layer.norm)
                    and not _has_mtp_pre_hook(next_layer)
                )
            else:
                defer_next = _can_fuse_norm(self.norm_f)

            mask = causal_mask_mapping.get(mixer_block.block_type)
            if residual is not None or defer_next:
                # Pass `residual` positionally (slot 5) so reentrant checkpointing preserves gradient flow into it.
                out = mixer_block(
                    hidden_states,
                    None,
                    mask,
                    position_ids,
                    False,
                    residual,
                    _defer_residual=defer_next,
                    **layer_kwargs,
                )
                if defer_next:
                    hidden_states, residual = out
                else:
                    hidden_states = out
                    residual = None
            else:
                hidden_states = mixer_block(
                    hidden_states,
                    attention_mask=mask,
                    position_ids=position_ids,
                    cache=None,
                    use_cache=False,
                    **layer_kwargs,
                )

        if residual is not None:
            if _can_fuse_norm(self.norm_f) and hidden_states.dtype == residual.dtype == self.norm_f.weight.dtype:
                hidden_states, _ = self.norm_f(hidden_states, residual)
            else:
                hidden_states = self.norm_f(residual + hidden_states)
        else:
            hidden_states = self.norm_f(hidden_states)

        return output_cls(last_hidden_state=hidden_states, cache=None)

    setattr(forward, _PATCHED_ATTR, True)
    return forward


def apply_nemotron_residual_norm_fusion(module: ModuleType) -> bool:
    """Idempotently install fused cross-layer residual-add + RMSNorm on ``NemotronHBlock`` and ``NemotronHModel``."""
    block_cls = getattr(module, "NemotronHBlock", None)
    model_cls = getattr(module, "NemotronHModel", None)
    if not (isinstance(block_cls, type) and isinstance(model_cls, type)):
        return False
    if getattr(model_cls.forward, _PATCHED_ATTR, False):
        return False

    patch = "apply_nemotron_residual_norm_fusion"
    verify_upstream_parameters(block_cls.forward, _BLOCK_PARAMS, patch)
    verify_upstream_parameters(model_cls.forward, _MODEL_PARAMS, patch)

    patch_layer_forward(block_cls, _build_block_forward(block_cls.forward))
    patch_layer_forward(model_cls, _build_model_forward(module, model_cls.forward))
    return True
