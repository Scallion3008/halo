"""EP layer for Gemma-4 routed experts and dual-stream overlap with its sibling dense MLP."""

from __future__ import annotations

import functools

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules import module as _nn_module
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
from halo.env import env_flag, env_str
from halo.kernels.fused_router import fused_gemma4_router_tail, warm_fused_router_kernels
from halo.kernels.indexed_scale import indexed_scale
from halo.kernels.rmsnorm import (
    _FAST_2816_MIN_ROWS,
    _FAST_2816_WIDTH,
    _QUACK_MIN_NUMEL,
    _should_use_fast_2816,
    fused_add_rms_norm,
    fused_rms_norm_residual_add,
    fused_triple_rms_norm_with_skip,
    rms_norm_gemma,
    warm_blackwell_rmsnorm_kernels,
)
from halo.kernels.scalar_mul import fused_residual_add_scalar_mul, warm_scalar_mul_kernels
from halo.models.families.gemma4 import gemma4_dense_mlp_phase1
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.models.moe.family_specs import GEMMA4

_PATCHED_ATTR = "_halo_ep_overlap_patched"
_GLU_MUL_ATTR = "_halo_glu_mul"
_triple_rmsnorm_cache: tuple[str | None, bool] = (None, True)
_combine_overlap_cache: tuple[str | None, bool] = (None, True)
# Opt-in (`HALO_FUSED_ROUTER=1`): deterministic left-tie-breaking on exact bf16 router logit ties differs from
# PyTorch CUDA `torch.topk`'s bitonic tie order, shifting Gemma-4 2048x1 step-1 loss by +0.0405 (+1.054% vs base,
# just over compare.py's 1.0% STEP1_LOSS_FLOOR). Default off keeps exact 7.46469 (+0.51%) parity while retaining
# the O(N) deterministic `indexed_scale` backward speedup.
_fused_router_cache: tuple[str | None, bool] = (None, False)


def _fused_router_enabled() -> bool:
    global _fused_router_cache
    raw = env_str("HALO_FUSED_ROUTER")
    if raw is None:
        return False
    if raw == _fused_router_cache[0]:
        return _fused_router_cache[1]
    val = env_flag("HALO_FUSED_ROUTER", default=False)
    _fused_router_cache = (raw, val)
    return val


def _triple_rmsnorm_enabled() -> bool:
    global _triple_rmsnorm_cache
    raw = env_str("HALO_TRIPLE_RMSNORM")
    if raw is None:
        return True
    if raw == _triple_rmsnorm_cache[0]:
        return _triple_rmsnorm_cache[1]
    val = env_flag("HALO_TRIPLE_RMSNORM", default=True)
    _triple_rmsnorm_cache = (raw, val)
    return val


def _combine_overlap_enabled() -> bool:
    global _combine_overlap_cache
    raw = env_str("HALO_EP_COMBINE_OVERLAP")
    if raw is None:
        return True
    if raw == _combine_overlap_cache[0]:
        return _combine_overlap_cache[1]
    val = env_flag("HALO_EP_COMBINE_OVERLAP", default=True)
    _combine_overlap_cache = (raw, val)
    return val


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _has_global_hooks() -> bool:
    return bool(
        _nn_module._global_forward_hooks
        or _nn_module._global_forward_pre_hooks
        or _nn_module._global_backward_hooks
        or _nn_module._global_backward_pre_hooks
    )


def _norm_eps(module: nn.Module) -> float:
    eps = module.__dict__.get("variance_epsilon")
    return module.eps if eps is None else eps


def _fast_small_rms_norm(norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Direct ``F.rms_norm`` for unhooked Gemma RMSNorms below the Blackwell Triton/quack row floors (bit-for-bit
    identical to ``Gemma4RMSNorm.forward``, skipping ``nn.Module.__call__`` + threshold re-checks)."""
    if (
        not (norm._forward_hooks or norm._forward_pre_hooks or norm._backward_hooks or norm._backward_pre_hooks)
        and getattr(norm, "native_rms_casting_mode", None) == "gemma"
        and getattr(norm, "with_scale", True)
    ):
        w = norm._parameters.get("weight")
        if w is not None and w.dtype == x.dtype:
            eps = norm.__dict__.get("variance_epsilon")
            if eps is None:
                eps = norm.eps
            return F.rms_norm(x, (x.shape[-1],), w, eps)
    return norm(x)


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
    mods = layer._modules
    ln_moe = mods.get("pre_feedforward_layernorm_2")
    if ln_moe is None or not _should_use_fast_2816(residual, getattr(ln_moe, "weight", None)):
        return False
    router = mods.get("router")
    ln_mlp = mods.get("pre_feedforward_layernorm")
    if router is None or ln_mlp is None:
        return False
    if not (_can_fuse_gemma_rms_norm(ln_moe, residual) and _can_fuse_gemma_rms_norm(ln_mlp, residual)):
        return False
    router_norm = router._modules.get("norm")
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
        and _triple_rmsnorm_enabled()
    )


def _can_use_direct_router_tail(router: nn.Module, x: torch.Tensor) -> bool:
    """Whether ``router`` can bypass its 3-tuple return and run the fused deterministic Triton router tail."""
    if not (_fused_router_enabled() and x.is_cuda and not _has_hooks(router)):
        return False
    router_norm = router._modules.get("norm")
    if router_norm is not None and _has_hooks(router_norm):
        return False
    return (
        hasattr(router, "scale")
        and hasattr(router, "scalar_root_size")
        and hasattr(router, "proj")
        and hasattr(router, "per_expert_scale")
        and hasattr(router, "eps")
        and hasattr(router, "config")
        and router.scale.dtype == x.dtype
    )


def _gemma4_router_tail(router: nn.Module, router_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Post-norm body of ``Gemma4TextRouter.forward`` (matches ``halo.models.families.gemma4._router_forward``)."""
    expert_scores = router.proj(router_in)
    if _fused_router_enabled():
        return fused_gemma4_router_tail(expert_scores, router.per_expert_scale, top_k=router.config.top_k_experts)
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
    return gemma4_dense_mlp_phase1(layer.mlp, x_norm)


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
        mods = self._modules
        experts = mods.get("experts") if self.enable_moe_block else None
        if not isinstance(experts, EPGemma4MoELayer):
            cache_kw = {} if ("cache" in kwargs and past_key_values is None) else {"past_key_values": past_key_values}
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

        grad_enabled = torch.is_grad_enabled()
        is_cuda = hidden_states.is_cuda
        use_overlap = experts.can_overlap_shared(hidden_states) and (not grad_enabled or hidden_states.requires_grad)
        if not use_overlap and not (is_cuda and not torch.compiler.is_compiling()):
            cache_kw = {} if ("cache" in kwargs and past_key_values is None) else {"past_key_values": past_key_values}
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

        cache_kw = {} if ("cache" in kwargs and past_key_values is None) else {"past_key_values": past_key_values}
        no_global_hooks = not _has_global_hooks()
        shape = hidden_states.shape
        hidden_dim = shape[-1]
        tokens = shape[0] * shape[1] if len(shape) == 3 else (shape[0] if len(shape) == 2 else hidden_states.numel() // hidden_dim)
        can_direct_small_rms = (
            is_cuda and no_global_hooks and tokens < _FAST_2816_MIN_ROWS and tokens * hidden_dim < _QUACK_MIN_NUMEL
        )
        fast_2816_candidate = is_cuda and hidden_dim == _FAST_2816_WIDTH and tokens >= _FAST_2816_MIN_ROWS
        direct_experts = no_global_hooks and not _has_hooks(experts)

        # Join the side stream onto the current stream at layer-input backward, before FSDP2's post-backward
        # hook reshards or launches reduce_scatter on the sibling dense MLP weights.
        if use_overlap:
            hidden_states = wait_side_stream_in_backward(hidden_states)
        residual = hidden_states

        input_ln = mods["input_layernorm"]
        hidden_states = _fast_small_rms_norm(input_ln, hidden_states) if can_direct_small_rms else input_ln(hidden_states)
        hidden_states, _ = mods["self_attn"](
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            shared_kv_states=shared_kv_states,
            position_ids=position_ids,
            **cache_kw,
            **kwargs,
        )
        post_attn_ln = mods["post_attention_layernorm"]
        if can_direct_small_rms:
            hidden_states = residual + _fast_small_rms_norm(post_attn_ln, hidden_states)
        elif fast_2816_candidate and _can_fuse_gemma_rms_norm(post_attn_ln, hidden_states):
            hidden_states = fused_rms_norm_residual_add(
                hidden_states,
                residual,
                post_attn_ln.weight,
                _norm_eps(post_attn_ln),
            )
        else:
            hidden_states = post_attn_ln(hidden_states)
            hidden_states = residual + hidden_states

        residual = hidden_states
        if use_overlap and is_cuda and grad_enabled and residual.requires_grad:
            scope = active_recompute_scope()
            eager_side_active = scope is None or scope.is_recompute
        else:
            eager_side_active = False
        use_triple = fast_2816_candidate and _can_fuse_triple_post_attn_norms(self, residual)
        side_box: dict | None = {} if (use_triple and eager_side_active) else None

        router = mods["router"]
        pre_ffn_ln = mods["pre_feedforward_layernorm"]
        pre_ffn_ln2 = mods["pre_feedforward_layernorm_2"]
        mlp = mods["mlp"]
        post_ffn_ln1 = mods["post_feedforward_layernorm_1"]
        post_ffn_ln2 = mods["post_feedforward_layernorm_2"]

        if use_triple:
            w_router = router.scale * router.scalar_root_size
            router_in, moe_in, mlp_in, residual = fused_triple_rms_norm_with_skip(
                residual,
                w_router,
                pre_ffn_ln2.weight,
                pre_ffn_ln.weight,
                _norm_eps(pre_ffn_ln2),
                side_wait_box=side_box,
            )
            top_k_weights, top_k_index = _gemma4_router_tail(router, router_in.reshape(-1, hidden_dim))
            moe_input = moe_in.reshape(-1, hidden_dim)
            side_x = mlp_in
        else:
            # Run router and pre-norm before launching dense_mlp on the side stream so dense_mlp overlaps DeepEP
            # dispatch and post-dispatch sorting rather than finishing while the router is still running.
            hidden_states_flat = residual.reshape(-1, hidden_dim)
            if _can_use_direct_router_tail(router, hidden_states_flat):
                w_router = router.scale * router.scalar_root_size
                router_in = (
                    F.rms_norm(hidden_states_flat, (hidden_dim,), w_router, router.eps)
                    if can_direct_small_rms
                    else rms_norm_gemma(hidden_states_flat, w_router, router.eps)
                )
                top_k_weights, top_k_index = _gemma4_router_tail(router, router_in)
            else:
                _, top_k_weights, top_k_index = router(hidden_states_flat)
            moe_input = (
                _fast_small_rms_norm(pre_ffn_ln2, hidden_states_flat)
                if can_direct_small_rms
                else pre_ffn_ln2(hidden_states_flat)
            )
            side_x = residual

        if not use_overlap:
            if use_triple:
                mlp_out = mlp(side_x)
            elif can_direct_small_rms:
                mlp_out = mlp(_fast_small_rms_norm(pre_ffn_ln, side_x))
            else:
                mlp_out = mlp(pre_ffn_ln(side_x))
            hidden_states_1 = (
                _fast_small_rms_norm(post_ffn_ln1, mlp_out) if can_direct_small_rms else post_ffn_ln1(mlp_out)
            )
            moe_out = (
                experts.forward(moe_input, top_k_index, top_k_weights)
                if direct_experts
                else experts(moe_input, top_k_index, top_k_weights)
            )
            hidden_states_2 = moe_out.reshape(residual.shape)
            hidden_states_2 = (
                _fast_small_rms_norm(post_ffn_ln2, hidden_states_2)
                if can_direct_small_rms
                else post_ffn_ln2(hidden_states_2)
            )
        else:
            can_split_mlp = (
                is_cuda
                and moe_input.shape[0] >= 4096
                and _can_split_dense_mlp(mlp)
                and _combine_overlap_enabled()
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
                        post_ffn_ln1(mlp(x_side))
                        if use_triple
                        else post_ffn_ln1(mlp(pre_ffn_ln(x_side)))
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
                    experts._pending_after_combine = _after_combine
                if _after_bwd_combine is not None:
                    experts._pending_after_bwd_combine = _after_bwd_combine
                try:
                    hidden_states_2 = (
                        experts.forward(moe_input, top_k_index, top_k_weights)
                        if direct_experts
                        else experts(moe_input, top_k_index, top_k_weights)
                    )
                finally:
                    if _after_combine is not None:
                        experts._pending_after_combine = None
                    if _after_bwd_combine is not None:
                        experts._pending_after_bwd_combine = None
                hidden_states_2 = hidden_states_2.reshape(residual.shape)
                return post_ffn_ln2(hidden_states_2)

            hidden_states_2, hidden_states_1 = run_with_side_stream(side_x, dense_mlp, routed_moe, residual.device)
        post_ffn_ln = mods["post_feedforward_layernorm"]
        if can_direct_small_rms:
            hidden_states = _fast_small_rms_norm(post_ffn_ln, hidden_states_1 + hidden_states_2)
        elif fast_2816_candidate and _can_fuse_gemma_rms_norm(post_ffn_ln, hidden_states_1):
            hidden_states = fused_add_rms_norm(
                hidden_states_1,
                hidden_states_2,
                post_ffn_ln.weight,
                _norm_eps(post_ffn_ln),
            )
        else:
            hidden_states = hidden_states_1 + hidden_states_2
            hidden_states = post_ffn_ln(hidden_states)

        if self.hidden_size_per_layer_input:
            hidden_states = residual + hidden_states
            residual = hidden_states
            hidden_states = mods["per_layer_input_gate"](hidden_states)
            hidden_states = mods["act_fn"](hidden_states)
            hidden_states = hidden_states * per_layer_input
            hidden_states = mods["per_layer_projection"](hidden_states)
            hidden_states = mods["post_per_layer_input_norm"](hidden_states)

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
                    warm_fused_router_kernels(self.num_experts, top_k, device, dtype, scalar_dtype)

    def forward(  # type: ignore[override]
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Match ``Gemma4TextExperts.forward``: tokens are already flat ``[B*S, H]``."""
        after_combine = self._pending_after_combine
        if after_combine is not None:
            self._pending_after_combine = None
        after_bwd_combine = self._pending_after_bwd_combine
        if after_bwd_combine is not None:
            self._pending_after_bwd_combine = None
        if top_k_index.dtype != torch.long:
            top_k_index = top_k_index.long()
        if top_k_weights.dtype != torch.float32:
            top_k_weights = top_k_weights.float()
        return self._dispatch_compute_combine(
            hidden_states,
            top_k_index,
            top_k_weights,
            hidden_states.dtype,
            after_combine=after_combine,
            after_bwd_combine=after_bwd_combine,
        )
