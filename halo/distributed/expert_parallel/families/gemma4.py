"""EP layer for Gemma-4 routed experts and dual-stream overlap with its sibling dense MLP."""

from __future__ import annotations

import functools

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextDecoderLayer

from halo.distributed.expert_parallel.moe_layer.layer import (
    EPMoELayerBase,
    _AttachSideGrad,
    _side_stream_for,
    _TwoPhaseSideHandle,
    bwd_combine_overlap_enabled,
    run_with_side_stream,
    wait_side_stream_in_backward,
)
from halo.env import env_flag
from halo.kernels.indexed_scale import indexed_scale
from halo.kernels.rmsnorm import (
    _should_use_fast_2816,
    fused_add_rms_norm,
    fused_rms_norm_residual_add,
    fused_triple_rms_norm_with_skip,
    warm_blackwell_rmsnorm_kernels,
)
from halo.kernels.scalar_mul import fused_residual_add_scalar_mul, warm_scalar_mul_kernels
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.models.moe.family_specs import GEMMA4

_PATCHED_ATTR = "_halo_ep_overlap_patched"
_GLU_MUL_ATTR = "_halo_glu_mul"


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _norm_eps(module: nn.Module) -> float:
    eps = getattr(module, "variance_epsilon", None)
    return module.eps if eps is None else eps


def _can_fuse_gemma_rms_norm(norm: nn.Module, tensor: torch.Tensor) -> bool:
    return (
        tensor.is_cuda
        and getattr(norm, "native_rms_casting_mode", None) == "gemma"
        and getattr(norm, "with_scale", True)
        and getattr(norm, "weight", None) is not None
        and not _has_hooks(norm)
    )


def _can_fuse_triple_post_attn_norms(layer: nn.Module, residual: torch.Tensor) -> bool:
    """Whether the three post-attention consumers of ``residual`` (router norm, ``pre_feedforward_layernorm_2``, and
    ``pre_feedforward_layernorm``) share identical eps/dtype and can fuse into one Blackwell triple-RMSNorm pass."""
    ln_moe = getattr(layer, "pre_feedforward_layernorm_2", None)
    if ln_moe is None or not _should_use_fast_2816(residual, getattr(ln_moe, "weight", None)):
        return False
    router = getattr(layer, "router", None)
    ln_mlp = getattr(layer, "pre_feedforward_layernorm", None)
    if router is None or ln_mlp is None:
        return False
    if not (_can_fuse_gemma_rms_norm(ln_moe, residual) and _can_fuse_gemma_rms_norm(ln_mlp, residual)):
        return False
    router_norm = getattr(router, "norm", None)
    if _has_hooks(router) or (router_norm is not None and _has_hooks(router_norm)):
        return False
    if not (
        hasattr(router, "scale")
        and hasattr(router, "scalar_root_size")
        and hasattr(router, "proj")
        and hasattr(router, "per_expert_scale")
        and hasattr(router, "eps")
        and hasattr(router, "config")
    ):
        return False
    eps = _norm_eps(ln_moe)
    if _norm_eps(ln_mlp) != eps or router.eps != eps:
        return False
    return (
        router.scale.dtype == residual.dtype
        and ln_moe.weight.dtype == residual.dtype
        and ln_mlp.weight.dtype == residual.dtype
        and env_flag("HALO_TRIPLE_RMSNORM", default=True)
    )


def _gemma4_router_tail(router: nn.Module, router_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Post-norm body of ``Gemma4TextRouter.forward`` (matches ``halo.models.families.gemma4._router_forward``)."""
    expert_scores = router.proj(router_in)
    router_probabilities = F.softmax(expert_scores, dim=-1, dtype=torch.float32)
    top_k_weights, top_k_index = torch.topk(router_probabilities, k=router.config.top_k_experts, dim=-1)
    top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
    top_k_weights = top_k_weights * indexed_scale(router.per_expert_scale, top_k_index)
    return top_k_weights, top_k_index


def _can_split_dense_mlp(mlp: nn.Module) -> bool:
    """Whether ``mlp`` is a standard gated MLP (``down(act(gate(x)) * up(x))``) safe to split across DeepEP dispatch
    and combine on the side stream."""
    return (
        hasattr(mlp, "gate_proj")
        and hasattr(mlp, "up_proj")
        and hasattr(mlp, "down_proj")
        and (getattr(mlp, _GLU_MUL_ATTR, None) is not None or hasattr(mlp, "act_fn"))
        and not _has_hooks(mlp)
    )


def _dense_mlp_phase1(layer: nn.Module, x_side: torch.Tensor, *, pre_normed: bool = False) -> torch.Tensor:
    """First half of ``dense_mlp`` (``[pre_ffn_ln ->] gate/up -> glu``), run beside DeepEP dispatch."""
    x_norm = x_side if pre_normed else layer.pre_feedforward_layernorm(x_side)
    gate = layer.mlp.gate_proj(x_norm)
    up = layer.mlp.up_proj(x_norm)
    glu_mul = getattr(layer.mlp, _GLU_MUL_ATTR, None)
    return glu_mul(gate, up) if glu_mul is not None else layer.mlp.act_fn(gate) * up


def _dense_mlp_phase2(layer: nn.Module, mid: torch.Tensor) -> torch.Tensor:
    """Second half of ``dense_mlp`` (``down_proj -> post_ffn_ln_1``), run beside DeepEP combine."""
    return layer.post_feedforward_layernorm_1(layer.mlp.down_proj(mid))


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
        use_overlap = (
            self.enable_moe_block
            and isinstance(self.experts, EPGemma4MoELayer)
            and self.experts.can_overlap_shared(hidden_states)
            and (not torch.is_grad_enabled() or hidden_states.requires_grad)
        )
        use_fused_path = (
            self.enable_moe_block
            and isinstance(self.experts, EPGemma4MoELayer)
            and hidden_states.is_cuda
            and not torch.compiler.is_compiling()
        )
        if not (use_overlap or use_fused_path):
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
        if use_overlap:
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
        if _can_fuse_gemma_rms_norm(self.post_attention_layernorm, hidden_states):
            hidden_states = fused_rms_norm_residual_add(
                hidden_states,
                residual,
                self.post_attention_layernorm.weight,
                _norm_eps(self.post_attention_layernorm),
            )
        else:
            hidden_states = self.post_attention_layernorm(hidden_states)
            hidden_states = residual + hidden_states

        residual = hidden_states
        scope = active_recompute_scope()
        eager_side_active = (
            use_overlap
            and residual.is_cuda
            and torch.is_grad_enabled()
            and residual.requires_grad
            and (scope is None or scope.is_recompute)
        )
        use_triple = _can_fuse_triple_post_attn_norms(self, residual)
        side_box: dict | None = {} if (use_triple and eager_side_active) else None

        if use_triple:
            w_router = self.router.scale * self.router.scalar_root_size
            router_in, moe_in, mlp_in, residual = fused_triple_rms_norm_with_skip(
                residual,
                w_router,
                self.pre_feedforward_layernorm_2.weight,
                self.pre_feedforward_layernorm.weight,
                _norm_eps(self.pre_feedforward_layernorm_2),
                side_wait_box=side_box,
            )
            top_k_weights, top_k_index = _gemma4_router_tail(self.router, router_in.reshape(-1, residual.shape[-1]))
            moe_input = moe_in.reshape(-1, residual.shape[-1])
            side_x = mlp_in
        else:
            # Run router and pre-norm before launching dense_mlp on the side stream so dense_mlp overlaps DeepEP
            # dispatch and post-dispatch sorting rather than finishing while the router is still running.
            hidden_states_flat = residual.reshape(-1, residual.shape[-1])
            _, top_k_weights, top_k_index = self.router(hidden_states_flat)
            moe_input = self.pre_feedforward_layernorm_2(hidden_states_flat)
            side_x = residual

        if not use_overlap:
            hidden_states_1 = (
                self.post_feedforward_layernorm_1(self.mlp(side_x))
                if use_triple
                else self.post_feedforward_layernorm_1(self.mlp(self.pre_feedforward_layernorm(side_x)))
            )
            hidden_states_2 = self.experts(moe_input, top_k_index, top_k_weights).reshape(residual.shape)
            hidden_states_2 = self.post_feedforward_layernorm_2(hidden_states_2)
        else:
            tokens = moe_input.shape[0]
            can_split_mlp = (
                residual.is_cuda
                and tokens >= 4096
                and _can_split_dense_mlp(self.mlp)
                and env_flag("HALO_EP_COMBINE_OVERLAP", default=True)
            )
            can_split_bwd = can_split_mlp and eager_side_active and bwd_combine_overlap_enabled()
            if side_box is None and can_split_bwd:
                side_box = {}
            phase_box: list[_TwoPhaseSideHandle] = []

            if can_split_mlp or (use_triple and eager_side_active):
                side = _side_stream_for(residual.device)
                current = torch.cuda.current_stream(residual.device)
            else:
                side = current = None

            if use_triple and eager_side_active and side_box is not None and side is not None and current is not None:
                moe_input = _AttachSideGrad.apply(moe_input, side_x, side_box, side, current, False)

            if can_split_mlp:
                assert side is not None and current is not None

                def dense_mlp(x_side: torch.Tensor):
                    mid = _dense_mlp_phase1(self, x_side, pre_normed=use_triple)
                    if can_split_bwd and mid.requires_grad:
                        detached_mid = mid.detach().requires_grad_(True)
                        handle = _TwoPhaseSideHandle(
                            lambda: _dense_mlp_phase2(self, detached_mid),
                            side,
                            current,
                            mid_graph=mid,
                            detached_mid=detached_mid,
                            shared_box=side_box,
                            external_grad_attach=use_triple,
                        )
                    else:
                        handle = _TwoPhaseSideHandle(
                            lambda: _dense_mlp_phase2(self, mid),
                            side,
                            current,
                            shared_box=side_box,
                            external_grad_attach=use_triple and eager_side_active,
                        )
                    phase_box.append(handle)
                    return handle

                def _after_combine(ready_event: torch.cuda.Event | None) -> None:
                    if phase_box:
                        phase_box[-1].launch_phase2(ready_event)

                if can_split_bwd and side_box is not None:

                    def _after_bwd_combine(ready_event: torch.cuda.Event | None) -> None:
                        finish = side_box.pop("finish_phase1", None)
                        if finish is not None:
                            finish(ready_event)

                else:
                    _after_bwd_combine = None
            else:

                def dense_mlp(x_side: torch.Tensor):
                    out = (
                        self.post_feedforward_layernorm_1(self.mlp(x_side))
                        if use_triple
                        else self.post_feedforward_layernorm_1(self.mlp(self.pre_feedforward_layernorm(x_side)))
                    )
                    if use_triple and eager_side_active and side is not None and current is not None:
                        return _TwoPhaseSideHandle(
                            None, side, current, out=out, shared_box=side_box, external_grad_attach=True
                        )
                    return out

                _after_combine = None
                _after_bwd_combine = None

            def routed_moe() -> torch.Tensor:
                if _after_combine is not None:
                    self.experts._pending_after_combine = _after_combine
                if _after_bwd_combine is not None:
                    self.experts._pending_after_bwd_combine = _after_bwd_combine
                try:
                    hidden_states_2 = self.experts(moe_input, top_k_index, top_k_weights)
                finally:
                    if _after_combine is not None:
                        self.experts._pending_after_combine = None
                    if _after_bwd_combine is not None:
                        self.experts._pending_after_bwd_combine = None
                hidden_states_2 = hidden_states_2.reshape(residual.shape)
                return self.post_feedforward_layernorm_2(hidden_states_2)

            hidden_states_2, hidden_states_1 = run_with_side_stream(side_x, dense_mlp, routed_moe, residual.device)
        if _can_fuse_gemma_rms_norm(self.post_feedforward_layernorm, hidden_states_1):
            hidden_states = fused_add_rms_norm(
                hidden_states_1,
                hidden_states_2,
                self.post_feedforward_layernorm.weight,
                _norm_eps(self.post_feedforward_layernorm),
            )
        else:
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
                    warm_blackwell_rmsnorm_kernels(device, dtype, scalar_dtype)

    def forward(  # type: ignore[override]
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Match ``Gemma4TextExperts.forward``: tokens are already flat ``[B*S, H]``."""
        after_combine = self._pending_after_combine
        self._pending_after_combine = None
        after_bwd_combine = self._pending_after_bwd_combine
        self._pending_after_bwd_combine = None
        return self._dispatch_compute_combine(
            hidden_states,
            top_k_index.long(),
            top_k_weights.float(),
            hidden_states.dtype,
            after_combine=after_combine,
            after_bwd_combine=after_bwd_combine,
        )
