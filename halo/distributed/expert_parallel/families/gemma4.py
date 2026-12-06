"""EP layer for Gemma-4 routed experts and dual-stream overlap with its sibling dense MLP."""

from __future__ import annotations

import functools

import torch
import torch.nn as nn
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextDecoderLayer

from halo.distributed.expert_parallel.moe_layer.layer import (
    EPMoELayerBase,
    run_with_side_stream,
    wait_side_stream_in_backward,
)
from halo.kernels.scalar_mul import fused_residual_add_scalar_mul, warm_scalar_mul_kernels
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.moe.family_specs import GEMMA4

_PATCHED_ATTR = "_halo_ep_overlap_patched"


def _build_gemma4_decoder_layer_forward(original_forward):
    @functools.wraps(original_forward)
    def _gemma4_decoder_layer_forward(
        self,
        hidden_states: torch.Tensor,
        per_layer_input: torch.Tensor | None = None,
        shared_kv_states: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        position_embeddings: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values=None,
        **kwargs,
    ) -> torch.Tensor:
        cache_kw = {} if ("cache" in kwargs and past_key_values is None) else {"past_key_values": past_key_values}
        if not (
            self.enable_moe_block
            and isinstance(self.experts, EPGemma4MoELayer)
            and self.experts.can_overlap_shared(hidden_states)
            and (not torch.is_grad_enabled() or hidden_states.requires_grad)
        ):
            return original_forward(
                self,
                hidden_states,
                per_layer_input=per_layer_input,
                shared_kv_states=shared_kv_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                **cache_kw,
                **kwargs,
            )

        # Join the side stream onto the current stream at layer-input backward, before FSDP2's post-backward
        # hook reshards or launches reduce_scatter on the sibling dense MLP weights.
        hidden_states = wait_side_stream_in_backward(hidden_states)
        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            shared_kv_states=shared_kv_states,
            position_ids=position_ids,
            **cache_kw,
            **kwargs,
        )
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        # Run router and pre-norm before launching dense_mlp on the side stream so dense_mlp overlaps DeepEP
        # dispatch and post-dispatch sorting rather than finishing while the router is still running.
        hidden_states_flat = residual.reshape(-1, residual.shape[-1])
        _, top_k_weights, top_k_index = self.router(hidden_states_flat)
        moe_input = self.pre_feedforward_layernorm_2(hidden_states_flat)

        def dense_mlp(x_side: torch.Tensor) -> torch.Tensor:
            return self.post_feedforward_layernorm_1(self.mlp(self.pre_feedforward_layernorm(x_side)))

        def routed_moe() -> torch.Tensor:
            hidden_states_2 = self.experts(moe_input, top_k_index, top_k_weights)
            hidden_states_2 = hidden_states_2.reshape(residual.shape)
            return self.post_feedforward_layernorm_2(hidden_states_2)

        hidden_states_2, hidden_states_1 = run_with_side_stream(residual, dense_mlp, routed_moe, residual.device)
        hidden_states = hidden_states_1 + hidden_states_2

        hidden_states = self.post_feedforward_layernorm(hidden_states)

        if self.hidden_size_per_layer_input:
            hidden_states = residual + hidden_states
            residual = hidden_states
            hidden_states = self.per_layer_input_gate(hidden_states)
            hidden_states = self.act_fn(hidden_states)
            hidden_states = hidden_states * per_layer_input
            hidden_states = self.per_layer_projection(hidden_states)
            hidden_states = self.post_per_layer_input_norm(hidden_states)

        return fused_residual_add_scalar_mul(residual, hidden_states, self.layer_scalar)

    setattr(_gemma4_decoder_layer_forward, _PATCHED_ATTR, True)
    return _gemma4_decoder_layer_forward


def install_gemma4_decoder_overlap(layer_cls: type = Gemma4TextDecoderLayer) -> None:
    """Idempotently replace ``layer_cls.forward`` through :func:`patch_layer_forward` so Gemma-4's sibling dense MLP
    runs on the side stream beside DeepEP dispatch/combine."""
    if getattr(layer_cls.forward, _PATCHED_ATTR, False):
        return
    patch_layer_forward(layer_cls, _build_gemma4_decoder_layer_forward(layer_cls.forward))


class EPGemma4MoELayer(EPMoELayerBase):
    """EP layer for ``Gemma4TextExperts``. Gemma4 inlines MoE compute in its decoder layer, so only the experts are
    replaced; the sibling router stays FSDP-managed and bf16 (fp32 would reach DeepEP's bf16-only combine)."""

    HF_MODULE_NAMES = ("Gemma4TextExperts",)
    FAMILY = GEMMA4

    # The router is a sibling module in the decoder layer, so only expert grad-sync hooks register.
    _ROUTER_ATTR = None

    @classmethod
    def _find_experts_container(cls, layer: nn.Module) -> nn.Module:
        """The wrapped module is itself the expert container."""
        return layer

    def _adopt_routing(self, original_layer: nn.Module) -> None:
        """No-op for routing (passed in by the sibling ``Gemma4TextRouter``); installs the decoder-layer overlap
        patch once."""
        install_gemma4_decoder_overlap()

    def _warm_expert_kernels(self, device: torch.device, dtype: torch.dtype, hidden: int, top_k: int) -> None:
        was_warmed = self._expert_kernels_warmed
        super()._warm_expert_kernels(device, dtype, hidden, top_k)
        if not was_warmed and self._expert_kernels_warmed:
            with (
                torch.inference_mode(False),
                torch.enable_grad(),
                torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
            ):
                for scalar_dtype in dict.fromkeys((dtype, torch.float32)):
                    warm_scalar_mul_kernels(device, dtype, scalar_dtype)

    def forward(  # type: ignore[override]
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Match ``Gemma4TextExperts.forward``: tokens are already flat ``[B*S, H]``."""
        return self._dispatch_compute_combine(
            hidden_states, top_k_index.long(), top_k_weights.float(), hidden_states.dtype
        )
