"""``EPMoELayerBase``, the base of every family's EP layer: construction, the dispatch -> expert compute -> combine
forward and the expert-parameter views; the rest are mixins."""

from __future__ import annotations

import contextlib
import logging
from abc import ABC, abstractmethod
from collections.abc import Callable
from functools import partial
from typing import ClassVar

import torch
import torch.nn as nn

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.deepep.dispatcher import DeepEPDispatcher
from halo.distributed.expert_parallel.moe_layer.balancing_bias import EPBalancingBiasMixin
from halo.distributed.expert_parallel.moe_layer.compute import EPExpertComputeMixin
from halo.distributed.expert_parallel.moe_layer.expert_lora import EPExpertLoraMixin
from halo.distributed.expert_parallel.moe_layer.gather import EPGatherMixin
from halo.distributed.expert_parallel.moe_layer.grad_sync import EPGradSyncMixin
from halo.distributed.expert_parallel.moe_layer.routing import EPRoutingMixin
from halo.distributed.grad_reduce import SumAcrossGroup, SumGradAcrossGroup
from halo.env import env_flag, env_non_negative_int, env_str
from halo.hardware import current_device
from halo.models.gradient_checkpointing import active_recompute_scope
from halo.models.moe.balancing import BALANCING_BIASES_ATTR, NATIVE_BALANCING_BIAS_ADOPTED_ATTR
from halo.models.moe.family_specs import MoEFamilySpec
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Per-device side stream for overlapping shared/dense MLPs with DeepEP dispatch/combine.
_shared_overlap_streams: dict[int, torch.cuda.Stream] = {}


# Default minimum tokens per rank to launch the sibling dense/shared MLP on a side stream. Below this floor,
# stream/event + eager-backward Python overhead exceeds the DeepEP time hidden (nsys 2x B300 4096x1: 194x
# wait_stream + 60x nested run_backward = ~15 ms CPU overhead vs ~4-6 ms DeepEP hidden).
_DEFAULT_SHARED_OVERLAP_MIN_TOKENS = 8192
_RECORD_FUNCTION = torch.profiler.record_function
_PROFILER_ENABLED = getattr(torch.autograd, "_profiler_enabled", None)
_shared_overlap_cache: tuple[str | None, bool] = (None, True)
_shared_overlap_min_tokens_cache: tuple[str | None, int] = (None, _DEFAULT_SHARED_OVERLAP_MIN_TOKENS)
_bwd_combine_overlap_cache: tuple[str | None, bool] = (None, True)


def shared_overlap_enabled() -> bool:
    """Whether dual-stream overlap of shared/dense MLPs with DeepEP is enabled (default on; ``0`` disables)."""
    global _shared_overlap_cache
    raw = env_str("HALO_EP_SHARED_OVERLAP")
    if raw is None:
        return True
    if raw == _shared_overlap_cache[0]:
        return _shared_overlap_cache[1]
    val = env_flag("HALO_EP_SHARED_OVERLAP", default=True)
    _shared_overlap_cache = (raw, val)
    return val


def shared_overlap_min_tokens() -> int:
    """Minimum token count per rank for dual-stream shared/dense MLP overlap (``0`` always overlaps)."""
    global _shared_overlap_min_tokens_cache
    raw = env_str("HALO_EP_SHARED_OVERLAP_MIN_TOKENS")
    if raw is None:
        return _DEFAULT_SHARED_OVERLAP_MIN_TOKENS
    if raw == _shared_overlap_min_tokens_cache[0]:
        return _shared_overlap_min_tokens_cache[1]
    val = env_non_negative_int("HALO_EP_SHARED_OVERLAP_MIN_TOKENS", _DEFAULT_SHARED_OVERLAP_MIN_TOKENS)
    _shared_overlap_min_tokens_cache = (raw, val)
    return val


def bwd_combine_overlap_enabled() -> bool:
    """Whether two-phase backward overlaps dense-MLP phase-1 backward with DeepEP ``dispatch_backward``
    (``combine_impl``) on the side stream (default on; ``0`` disables)."""
    global _bwd_combine_overlap_cache
    raw = env_str("HALO_EP_BWD_COMBINE_OVERLAP")
    if raw is None:
        return True
    if raw == _bwd_combine_overlap_cache[0]:
        return _bwd_combine_overlap_cache[1]
    val = env_flag("HALO_EP_BWD_COMBINE_OVERLAP", default=True)
    _bwd_combine_overlap_cache = (raw, val)
    return val


def _side_stream_for(device: torch.device | int) -> torch.cuda.Stream:
    idx = (
        device
        if isinstance(device, int)
        else (device.index if device.index is not None else torch.cuda.current_device())
    )
    stream = _shared_overlap_streams.get(idx)
    if stream is None:
        stream = _shared_overlap_streams[idx] = torch.cuda.Stream(device=idx)
    return stream


class _SideStreamFork(torch.autograd.Function):
    """Hand tensors from ``current_stream`` to ``side_stream`` in forward and join their gradients back onto
    ``current_stream`` in backward, keeping every tensor alive across the stream boundary."""

    @staticmethod
    def forward(ctx, side_stream: torch.cuda.Stream, current_stream: torch.cuda.Stream, *tensors: torch.Tensor):
        ctx.side_stream = side_stream
        ctx.current_stream = current_stream
        side_stream.wait_stream(current_stream)
        for tensor in tensors:
            tensor.record_stream(side_stream)
        return tuple(tensor.view_as(tensor) for tensor in tensors)

    @staticmethod
    def backward(ctx, *grad_outputs: torch.Tensor | None):
        current = ctx.current_stream
        current.wait_stream(ctx.side_stream)
        for grad in grad_outputs:
            if grad is not None:
                grad.record_stream(current)
        return None, None, *grad_outputs


class _SideStreamJoin(torch.autograd.Function):
    """Hand a ``side_stream`` result back to ``current_stream`` in forward, and carry its backward gradient on
    ``side_stream`` so the side branch overlaps the main branch in both passes."""

    @staticmethod
    def forward(ctx, tensor: torch.Tensor, side_stream: torch.cuda.Stream, current_stream: torch.cuda.Stream):
        ctx.side_stream = side_stream
        ctx.current_stream = current_stream
        current_stream.wait_stream(side_stream)
        tensor.record_stream(current_stream)
        return tensor.view_as(tensor)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor | None):
        if grad_output is not None:
            grad_output.record_stream(ctx.side_stream)
        # Ensure late AccumulateGrad kernels on the side stream finish before backward returns on current_stream.
        torch.autograd.Variable._execution_engine.queue_callback(
            partial(ctx.current_stream.wait_stream, ctx.side_stream)
        )
        return grad_output, None, None


class _EagerSideStreamJoin(torch.autograd.Function):
    """Join ``side_out`` onto ``current_stream`` in forward; in backward launch ``side_fn``'s backward on
    ``side_stream`` first, before returning ``grad_main`` so the side branch runs concurrently with ``main_fn``'s
    backward instead of waiting behind its higher ``sequence_nr``."""

    @staticmethod
    def forward(
        ctx,
        main_out: torch.Tensor,
        side_out_detached: torch.Tensor,
        box: dict[str, torch.Tensor | None],
        side_stream: torch.cuda.Stream,
        current_stream: torch.cuda.Stream,
    ):
        current_stream.wait_stream(side_stream)
        side_out_detached.record_stream(current_stream)
        ctx.side_stream = side_stream
        ctx.current_stream = current_stream
        ctx.box = box
        return main_out.view_as(main_out), side_out_detached.view_as(side_out_detached)

    @staticmethod
    def backward(ctx, grad_main: torch.Tensor | None, grad_side: torch.Tensor | None):
        side = ctx.side_stream
        current = ctx.current_stream
        box = ctx.box
        side_out_graph = box.pop("side_out_graph", None)
        detached_x = box.pop("detached_x", None)
        mid_graph = box.pop("mid_graph", None)
        detached_mid = box.pop("detached_mid", None)
        if grad_side is not None and side_out_graph is not None:
            side.wait_stream(current)
            grad_side.record_stream(side)
            with torch.cuda.stream(side):
                torch.autograd.backward(side_out_graph, grad_side)
            if mid_graph is not None and detached_mid is not None:
                # Two-phase backward: Phase 2 (down_proj + post_ffn_ln_1) overlapped combine_bwd (dispatch_impl).
                # Defer Phase 1 (glu + gate/up) until DeepEP dispatch_backward (combine_impl) starts so it neither
                # contends with persistent grouped_mm nor leaves 44-SM combine_impl uncovered.
                grad_mid = detached_mid.grad
                detached_mid.grad = None
                box["mid_graph"] = mid_graph
                box["grad_mid"] = grad_mid
                box["detached_x"] = detached_x

                def _finish_phase1(ready_event: torch.cuda.Event | None = None) -> None:
                    mg = box.pop("mid_graph", None)
                    gm = box.pop("grad_mid", None)
                    dx = box.pop("detached_x", None)
                    box.pop("finish_phase1", None)
                    if mg is None or gm is None:
                        return
                    if ready_event is not None:
                        side.wait_event(ready_event)
                    with torch.cuda.stream(side):
                        torch.autograd.backward(mg, gm)
                    if dx is not None:
                        box["side_grad"] = dx.grad
                        dx.grad = None
                    torch.autograd.Variable._execution_engine.queue_callback(partial(current.wait_stream, side))

                box["finish_phase1"] = _finish_phase1
                torch.autograd.Variable._execution_engine.queue_callback(_finish_phase1)
            elif detached_x is not None:
                box["side_grad"] = detached_x.grad
                detached_x.grad = None
                torch.autograd.Variable._execution_engine.queue_callback(partial(current.wait_stream, side))
            else:
                torch.autograd.Variable._execution_engine.queue_callback(partial(current.wait_stream, side))
        return grad_main, None, None, None, None


class _DetachedSideStreamJoin(torch.autograd.Function):
    """Fallback join when ``main_out`` carries no gradient: runs ``side_fn``'s backward on ``side_stream`` and
    returns ``detached_x.grad`` directly to ``x`` without needing a downstream consumer on ``current_stream``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        side_out_detached: torch.Tensor,
        box: dict[str, torch.Tensor | None],
        side_stream: torch.cuda.Stream,
        current_stream: torch.cuda.Stream,
    ):
        del x
        current_stream.wait_stream(side_stream)
        side_out_detached.record_stream(current_stream)
        ctx.side_stream = side_stream
        ctx.current_stream = current_stream
        ctx.box = box
        return side_out_detached.view_as(side_out_detached)

    @staticmethod
    def backward(ctx, grad_side: torch.Tensor | None):
        side = ctx.side_stream
        current = ctx.current_stream
        box = ctx.box
        side_out_graph = box.pop("side_out_graph", None)
        detached_x = box.pop("detached_x", None)
        grad_x = None
        if grad_side is not None and side_out_graph is not None:
            side.wait_stream(current)
            grad_side.record_stream(side)
            with torch.cuda.stream(side):
                torch.autograd.backward(side_out_graph, grad_side)
            if detached_x is not None and detached_x.grad is not None:
                current.wait_stream(side)
                detached_x.grad.record_stream(current)
                grad_x = detached_x.grad
                detached_x.grad = None
            torch.autograd.Variable._execution_engine.queue_callback(partial(current.wait_stream, side))
        return grad_x, None, None, None, None


class _SideStreamBackwardWait(torch.autograd.Function):
    """Identity in forward; in backward, make the current stream wait on ``side_stream`` before an enclosing FSDP2
    post-backward hook reshards or launches ``reduce_scatter``."""

    @staticmethod
    def forward(ctx, tensor: torch.Tensor, side_stream: torch.cuda.Stream):
        ctx.side_stream = side_stream
        return tensor.view_as(tensor)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        torch.cuda.current_stream(ctx.side_stream.device).wait_stream(ctx.side_stream)
        return grad_output, None


class _BwdCombineEventMarker(torch.autograd.Function):
    """Identity in forward; in backward, records a CUDA event on ``current_stream`` right after expert compute
    backward finishes and right before DeepEP ``dispatch_backward`` (``combine_impl``) runs."""

    @staticmethod
    def forward(ctx, tensor: torch.Tensor, event_box: dict):
        ctx.event_box = event_box
        return tensor.view_as(tensor)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if grad_output is not None and grad_output.is_cuda:
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(grad_output.device))
            ctx.event_box["ev"] = ev
        return grad_output, None


class _BwdAfterDispatchCombineHook(torch.autograd.Function):
    """Identity in forward; in backward, runs immediately after DeepEP ``dispatch_backward`` enqueues
    ``combine_impl`` on the comm stream and triggers ``callback(ready_event)`` to launch non-contending side-stream
    work concurrently with ``combine_impl``."""

    @staticmethod
    def forward(ctx, tensor: torch.Tensor, callback: Callable[[torch.cuda.Event | None], None], event_box: dict):
        ctx.callback = callback
        ctx.event_box = event_box
        return tensor.view_as(tensor)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        ev = ctx.event_box.pop("ev", None)
        ctx.callback(ev)
        return grad_output, None, None


class _AttachSideGrad(torch.autograd.Function):
    """Identity on ``anchor`` in forward; in backward, delivers the side-stream input gradient stored in ``box`` to
    ``side_input`` without an extra add kernel (used when ``side_input`` has no other consumer on ``current_stream``).

    When ``wait_here`` is ``False``, records ``box['wait_stream'] = side`` so a stream-aware downstream consumer
    (such as fused triple RMSNorm backward) waits right before reading ``side_grad``, extending overlap across
    sibling ops like router backward.
    """

    @staticmethod
    def forward(
        ctx,
        anchor: torch.Tensor,
        side_input: torch.Tensor,
        box: dict,
        side: torch.cuda.Stream,
        current: torch.cuda.Stream,
        wait_here: bool = True,
    ):
        del side_input
        ctx.box = box
        ctx.side = side
        ctx.current = current
        ctx.wait_here = wait_here
        return anchor.view_as(anchor)

    @staticmethod
    def backward(ctx, grad_anchor: torch.Tensor | None):
        finish = ctx.box.pop("finish_phase1", None)
        if finish is not None:
            finish(None)
        side_grad = ctx.box.pop("side_grad", None)
        if side_grad is not None:
            if ctx.wait_here:
                ctx.current.wait_stream(ctx.side)
            else:
                ctx.box["wait_stream"] = ctx.side
            if side_grad.is_cuda:
                side_grad.record_stream(ctx.current)
        return grad_anchor, side_grad, None, None, None, None


class _TwoPhaseSideHandle:
    """Deferred phase-2 handle returned by a two-phase ``side_fn`` in :func:`run_with_side_stream`: phase 1 runs on
    ``side`` beside DeepEP dispatch; ``launch_phase2(ev)`` runs phase 2 on ``side`` after DeepEP combine is enqueued on
    ``current`` (waiting only on the pre-combine event ``ev``, so combine acquires its SMs first without starvation)."""

    __slots__ = (
        "_phase2_fn",
        "_side",
        "_current",
        "out",
        "mid_graph",
        "detached_mid",
        "shared_box",
        "external_grad_attach",
    )

    def __init__(
        self,
        phase2_fn: Callable[[], torch.Tensor] | None,
        side: torch.cuda.Stream,
        current: torch.cuda.Stream,
        *,
        out: torch.Tensor | None = None,
        mid_graph: torch.Tensor | None = None,
        detached_mid: torch.Tensor | None = None,
        shared_box: dict | None = None,
        external_grad_attach: bool = False,
    ):
        self._phase2_fn = phase2_fn
        self._side = side
        self._current = current
        self.out: torch.Tensor | None = out
        self.mid_graph = mid_graph
        self.detached_mid = detached_mid
        self.shared_box = shared_box
        self.external_grad_attach = external_grad_attach

    def launch_phase2(self, ready_event: torch.cuda.Event | None = None) -> None:
        if self.out is not None or self._phase2_fn is None:
            return
        if ready_event is not None:
            self._side.wait_event(ready_event)
        else:
            self._side.wait_stream(self._current)
        with torch.cuda.stream(self._side):
            self.out = self._phase2_fn()


def _resolve_two_phase_side_output(side_out: torch.Tensor | _TwoPhaseSideHandle) -> torch.Tensor:
    if isinstance(side_out, _TwoPhaseSideHandle):
        if side_out.out is None:
            side_out.launch_phase2()
        assert side_out.out is not None
        return side_out.out
    return side_out


def run_with_side_stream(
    x: torch.Tensor,
    side_fn: Callable[..., torch.Tensor | _TwoPhaseSideHandle],
    main_fn: Callable[[], torch.Tensor],
    device: torch.device | int,
    *extra_side_inputs: torch.Tensor,
    eager_side_backward: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ``side_fn(x_side, *extra_side)`` on a per-device side stream concurrently with ``main_fn()`` on the current
    stream in both forward and backward, returning ``(main_out, side_out)``. Falls back sequentially off CUDA."""
    if not x.is_cuda:
        return main_fn(), _resolve_two_phase_side_output(side_fn(x, *extra_side_inputs))
    side = _side_stream_for(device)
    current = torch.cuda.current_stream(device)
    scope = active_recompute_scope()
    if (
        eager_side_backward
        and torch.is_grad_enabled()
        and x.requires_grad
        and not extra_side_inputs
        and (scope is None or scope.is_recompute)
    ):
        side.wait_stream(current)
        x.record_stream(side)
        detached_x = x.detach().requires_grad_(True)
        with torch.cuda.stream(side):
            side_out_raw = side_fn(detached_x)
        main_out = main_fn()
        side_out_graph = _resolve_two_phase_side_output(side_out_raw)
        if not side_out_graph.requires_grad:
            current.wait_stream(side)
            side_out_graph.record_stream(current)
            return main_out, side_out_graph
        handle = side_out_raw if isinstance(side_out_raw, _TwoPhaseSideHandle) else None
        box: dict = handle.shared_box if (handle is not None and handle.shared_box is not None) else {}
        box["side_out_graph"] = side_out_graph
        box["detached_x"] = detached_x
        if handle is not None and handle.mid_graph is not None and handle.detached_mid is not None:
            box["mid_graph"] = handle.mid_graph
            box["detached_mid"] = handle.detached_mid
        if main_out.requires_grad:
            if not (handle is not None and handle.external_grad_attach):

                def _add_side_grad(grad: torch.Tensor) -> torch.Tensor:
                    finish = box.pop("finish_phase1", None)
                    if finish is not None:
                        finish(None)
                    side_grad = box.pop("side_grad", None)
                    if side_grad is None:
                        return grad
                    current.wait_stream(side)
                    side_grad.record_stream(current)
                    return grad + side_grad

                x.register_hook(_add_side_grad)
            return _EagerSideStreamJoin.apply(main_out, side_out_graph.detach(), box, side, current)
        return main_out, _DetachedSideStreamJoin.apply(x, side_out_graph.detach(), box, side, current)
    # Applied on ``current`` so ``_SideStreamFork.backward`` runs on ``current`` and joins ``side`` back to it.
    forked = _SideStreamFork.apply(side, current, x, *extra_side_inputs)
    with torch.cuda.stream(side):
        side_out_raw = side_fn(*forked)
    main_out = main_fn()
    side_out = _resolve_two_phase_side_output(side_out_raw)
    # Applied on ``side`` so ``_SideStreamJoin.backward`` is tagged with ``side``: autograd syncs ``current`` ->
    # ``side`` right after the downstream add's backward, before ``main_fn``'s backward launches on ``current``.
    with torch.cuda.stream(side):
        side_out = _SideStreamJoin.apply(side_out, side, current)
    return main_out, side_out


def wait_side_stream_in_backward(tensor: torch.Tensor) -> torch.Tensor:
    """No-op off CUDA or without grad; otherwise joins this device's side stream onto the current stream when backward
    reaches ``tensor``."""
    if not (torch.is_grad_enabled() and tensor.requires_grad and tensor.is_cuda):
        return tensor
    return _SideStreamBackwardWait.apply(tensor, _side_stream_for(tensor.device))


class EPMoELayerBase(
    EPExpertComputeMixin,
    EPRoutingMixin,
    EPGradSyncMixin,
    EPExpertLoraMixin,
    EPGatherMixin,
    EPBalancingBiasMixin,
    nn.Module,
    ABC,
):
    """Base class for EP MoE layers on DeepEP. A family subclasses it, fills in the declarations below, implements
    ``forward`` and overrides the ``_adopt_*`` hooks and compute kernels its expert layout needs."""

    FAMILY: ClassVar[MoEFamilySpec]

    # HF class name(s) of the MoE block this EP layer replaces; ``roster.MOE_LAYER_MAP`` claims them.
    HF_MODULE_NAMES: tuple[str, ...] = ()

    # Whether the layer adopts a container the frozen loader filled per ``FAMILY.frozen_expert_slots`` as frozen
    # quantized banks; ``roster.frozen_bank_families`` unions the families that do.
    SUPPORTS_FROZEN_BANKS: ClassVar[bool] = False

    # The family's checkpoint name, which becomes the export key in ``replicated_named_params``; resolved per instance
    # from ``FAMILY.shared_expert_attrs`` for a family that declares one.
    _shared_expert_attr: str = "shared_experts"

    # A declared shared expert is always built unless a family says otherwise, as adopting nothing after an upstream
    # rename would drop it from every output. False where the block may lack one, as a configuration and no rename.
    _SHARED_EXPERT_REQUIRED: bool = True

    # Attribute the router hangs off, on the wrapped HF block and on this EP layer, declared once per family so the
    # probe, the fp32 upcast and the grad-sync hook cannot point at different modules. ``None``: the router is external
    # (Gemma4's sibling module), so nothing is adopted, no routing knob read, and only expert grad-sync hooks register.
    _ROUTER_ATTR: str | None = "gate"
    _allow_shared_overlap: bool = True
    _pending_after_combine: Callable[[torch.cuda.Event | None], None] | None = None
    _pending_after_bwd_combine: Callable[[torch.cuda.Event | None], None] | None = None

    def __init__(self, original_layer: nn.Module, ep_config: EPConfig, weights_already_sharded: bool = False):
        """Wrap ``original_layer``'s MoE compute. Every family runs this order and overrides a step's hook, never the
        sequence. ``weights_already_sharded``: the lazy loader already sliced the experts to this rank's range."""
        router = self._declared_router(original_layer)
        experts = self._find_experts_container(original_layer)
        self._init_ep_state(ep_config, self._detect_hidden_dim(router, experts))
        if router is not None:
            setattr(self, self._ROUTER_ATTR, router)
        self._adopt_routing(original_layer)
        self._adopt_shared_experts(original_layer)
        self._adopt_expert_compute(original_layer, experts)
        self._adopt_expert_params(experts, weights_already_sharded=weights_already_sharded)
        self._finalize_expert_init()
        self._log_init_summary(*self._init_summary_extras(original_layer))

    @classmethod
    def detect_num_experts(cls, layer: nn.Module) -> int:
        """The routed-expert count off the expert container: a per-expert ``nn.ModuleList``'s length, else its
        ``num_experts``."""
        experts = cls._find_experts_container(layer)
        return len(experts) if isinstance(experts, nn.ModuleList) else experts.num_experts

    def frozen_bank_weight_count(self) -> int:
        """Weights of this rank's experts held in frozen banks: buffers, so no parameter count includes them."""
        return 0

    def expert_named_params(self) -> list:
        """``(name, param)`` for this rank's expert weights, then its expert LoRA adapters; a family's layout is
        declared in ``FAMILY.expert_weight_roots``, not overridden here."""
        return self._base_expert_named_params() + self.expert_lora_named_params()

    def replicated_named_params(self) -> list:
        """``(name, param)`` for the fully replicated submodules the router hook DP-averages: the shared expert, empty
        when its slot is ``None``. Qwen3.5/3.6 and Nemotron-H extend it for their other replicated modules."""
        return self._submodule_named_params(
            [(self._shared_expert_attr, getattr(self, self._shared_expert_attr, None))]
        )

    def disable_shared_overlap(self) -> None:
        """Keep shared/dense MLP compute on the current stream (e.g. when activation offloading is active)."""
        self._allow_shared_overlap = False

    def can_overlap_shared(self, tensor: torch.Tensor) -> bool:
        """Whether this layer may run its shared/dense MLP branch on the side stream for ``tensor``."""
        if not (self._allow_shared_overlap and self.ep_size > 1 and tensor.is_cuda and shared_overlap_enabled()):
            return False
        min_tokens = shared_overlap_min_tokens()
        if min_tokens > 0:
            shape = getattr(tensor, "shape", None)
            if shape is not None and len(shape) >= 2 and shape[-1] > 0:
                ndim = len(shape)
                tokens = (
                    shape[0]
                    if ndim == 2
                    else (shape[0] * shape[1] if ndim == 3 else tensor.numel() // shape[-1])
                )
                if tokens < min_tokens:
                    return False
        return not torch.compiler.is_compiling()

    @abstractmethod
    def forward(self, hidden_states: torch.Tensor, **kwargs): ...

    @classmethod
    def _find_experts_container(cls, layer: nn.Module) -> nn.Module:
        for attr in cls.FAMILY.experts_container_attrs:
            if hasattr(layer, attr):
                return getattr(layer, attr)
        raise AttributeError(
            f"{cls.__name__} declares FAMILY.experts_container_attrs={cls.FAMILY.experts_container_attrs}, "
            f"but {type(layer).__name__} carries none of them — the family renamed its expert container "
            f"upstream. Update the family spec."
        )

    @classmethod
    def _detect_hidden_dim(cls, router: nn.Module | None, experts: nn.Module) -> int:
        """The router projection's input width, else the fused experts' ``gate_up_proj [E, 2M, H]``."""
        if router is not None and hasattr(router, "weight"):
            return router.weight.shape[1]
        return cls._require_fused_experts(experts).gate_up_proj.shape[2]

    def _init_ep_state(self, ep_config: EPConfig, hidden_dim: int):
        """Build the EP state every EP layer shares; callable without an HF block, as construction probes do."""
        super().__init__()
        self.ep_config = ep_config
        self.num_experts = ep_config.num_experts
        self.experts_per_rank = ep_config.experts_per_rank
        self.ep_rank = ep_config.ep_rank
        self.ep_size = ep_config.ep_size
        self.expert_start = ep_config.expert_start_idx
        self.expert_end = ep_config.expert_end_idx
        self.hidden_dim = hidden_dim

        self.expert_tp_size = ep_config.expert_tp_size
        self.expert_tp_rank = ep_config.expert_tp_rank
        self.expert_tp_group = ep_config.expert_tp_group
        if self.expert_tp_size > 1 and self.expert_tp_group is None:
            raise RuntimeError(
                f"expert_tensor_parallel_size={self.expert_tp_size} requires expert_tp_group to be created in "
                f"EPConfig process group setup. Got expert_tp_group=None."
            )

        self.fp32_router = ep_config.fp32_router
        self.fp32_experts = ep_config.fp32_experts

        self.dispatcher = DeepEPDispatcher(ep_config, self.num_experts, hidden_dim)
        self._grad_sync_hooks = []

        self._use_grouped_mm = ep_config.grouped_gemm_enabled

        # Latched on the first forward: at init the eager loader may still hold this layer on CPU.
        self._expert_kernels_warmed = False

        # Not cacheable once experts are FSDP2-managed: the unsharded param's version counter is pinned,
        # so the per-step quant cache would serve step-0 weights forever.
        self._lowp = None
        self._lowp_weight_cacheable = True

        # Empty = no expert LoRA, so the hot path is one set-membership check.
        self._expert_lora_attrs: frozenset[str] = frozenset()
        self.expert_lora_scaling: float = 1.0
        self.expert_lora_dropout: nn.Module = nn.Identity()
        # Cleared by disable_expert_adapters: the adapters are not peft-managed.
        self._expert_adapters_enabled: bool = True

        # Routing replay (plain attrs, FSDP2-ignored, not exported): ``[T, top_k]`` global ids, -1 = natural.
        self._forced_topk_indices: torch.Tensor | None = None
        # The cursor wraps over a mask spanning chunked forwards; the total tells "never consumed" from
        # k full passes.
        self._forced_cursor: int = 0
        self._forced_consumed_total: int = 0
        self._capture_routing: bool = False
        self._captured_routing_chunks: list[torch.Tensor] = []
        # [flipped, forced] token counts, device-side; the reader syncs once per logging step.
        self._replay_flip_counts: torch.Tensor | None = None

        # Labels the dispatch / expert-compute / combine spans at no device cost; benchmark_sft_ep.py
        # --comm_profile swaps in EPSpanTimer.time_operation, which syncs per span to time it.
        self._perf: Callable[[str], contextlib.AbstractContextManager] = torch.profiler.record_function
        # Cleared when activation offloading is active, whose saved-tensor hooks assume the default stream.
        self._allow_shared_overlap: bool = True
        self._pending_after_combine: Callable[[torch.cuda.Event | None], None] | None = None
        self._pending_after_bwd_combine: Callable[[torch.cuda.Event | None], None] | None = None

    def _adopt_routing(self, original_layer: nn.Module) -> None:
        """Read the routing knobs the forward consumes. An override calls ``super()`` first and may read the router."""
        self.top_k = self._find_top_k(original_layer)

    def _adopt_shared_experts(self, original_layer: nn.Module) -> None:
        """Adopt the shared expert under the first ``FAMILY.shared_expert_attrs`` spelling carried (its export key)."""
        if not self.FAMILY.shared_expert_attrs:
            return
        for attr in self.FAMILY.shared_expert_attrs:
            if not hasattr(original_layer, attr):
                continue
            shared = getattr(original_layer, attr)
            if shared is None and self._SHARED_EXPERT_REQUIRED:
                continue  # a later declared spelling may still carry the module; else the raise below
            self._shared_expert_attr = attr
            setattr(self, attr, shared)
            return
        if self._SHARED_EXPERT_REQUIRED:
            raise AttributeError(
                f"{type(self).__name__} declares FAMILY.shared_expert_attrs={self.FAMILY.shared_expert_attrs} as "
                f"always built, but {type(original_layer).__name__} carries no such module — the "
                f"family renamed it upstream. A tolerant fallback would silently drop the shared "
                f"expert from every output."
            )
        # Declared but absent (LFM-2 ships none): register the slot so the shared leg reads None.
        self._shared_expert_attr = self.FAMILY.shared_expert_attrs[0]
        setattr(self, self._shared_expert_attr, None)

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """A family reads its extra constants here directly, so an upstream rename raises instead of defaulting."""
        self._resolve_activation(experts, original_layer=original_layer)

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False) -> None:
        self._init_fused_glu_params(experts, weights_already_sharded=weights_already_sharded)

    def _finalize_expert_init(self) -> None:
        """Device, expert LoRA, fp32 upcasts, grad-sync hooks. The upcast keeps the LoRA freeze's ``requires_grad`` and
        rebinds each tensor, so the hooks register after it."""
        self.to(self._resident_device())
        self._init_expert_lora()
        self._upcast_router_to_fp32()
        self._upcast_experts_to_fp32()
        self._install_gradient_sync_hooks()

    def _resident_device(self) -> torch.device:
        """A layer materialized on CPU stays for the trainer to move; one with no real device goes to this rank's."""
        device = next((p.device for p in self.parameters()), None)
        return current_device() if device is None or device.type == "meta" else device

    def _init_summary_extras(self, original_layer: nn.Module) -> tuple[str, ...]:
        """This family's extra fields for the construction line; an override extends ``super()``."""
        return ()

    def _log_init_summary(self, *extras: str) -> None:
        """Rank-uniform fields at INFO on the main process only (thousands of identical lines at scale otherwise), this
        rank's expert range at DEBUG."""
        logger.debug(
            f"{type(self).__name__}: EP rank {self.ep_rank} owns experts "
            f"{self.expert_start}-{self.expert_end - 1} of {self.num_experts}"
        )
        if not is_global_main_process():
            return
        fields = [f"{self.expert_end - self.expert_start}/{self.num_experts} experts per EP rank"]
        fields.append(f"wire_width={self.hidden_dim}")
        if hasattr(self, "top_k"):
            fields.append(f"top_k={self.top_k}")
        if self.FAMILY.shared_expert_attrs:
            shared = getattr(self, self._shared_expert_attr, None) is not None
            fields.append(f"{self._shared_expert_attr}={'yes' if shared else 'no'}")
        fields += [
            *extras,
            f"grouped_mm={self._use_grouped_mm}",
            f"glu_combine={self._glu_combine_name()}",
            f"fp32_router={self.fp32_router}",
            f"fp32_experts={self.fp32_experts}",
        ]
        logger.info(f"{type(self).__name__}: {', '.join(fields)}")

    def _base_expert_named_params(self) -> list:
        return [(n, getattr(self, n)) for n in self.FAMILY.expert_weight_roots if hasattr(self, n)]

    @staticmethod
    def _submodule_named_params(named_modules) -> list:
        out = []
        for prefix, mod in named_modules:
            if mod is not None:
                out += [(f"{prefix}.{n}", p) for n, p in mod.named_parameters()]
        return out

    def _dispatch_compute_combine_shared(
        self,
        flat: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        input_dtype: torch.dtype,
        orig_shape: torch.Size,
        shared_fn: Callable[..., torch.Tensor] | None,
        *,
        side_inputs: tuple[torch.Tensor, ...] = (),
    ) -> torch.Tensor:
        """The routed output reshaped to ``orig_shape`` plus ``shared_fn(*side_inputs)``, which runs beside DeepEP
        dispatch/combine on a side stream in forward and backward when overlap is enabled."""
        if shared_fn is None:
            return self._dispatch_compute_combine(flat, experts, weights, input_dtype).view(*orig_shape)

        if (
            self.can_overlap_shared(flat)
            and side_inputs
            and (not torch.is_grad_enabled() or any(tensor.requires_grad for tensor in side_inputs))
        ):
            routed, shared = run_with_side_stream(
                side_inputs[0],
                shared_fn,
                lambda: self._dispatch_compute_combine(flat, experts, weights, input_dtype).view(*orig_shape),
                flat.device,
                *side_inputs[1:],
                eager_side_backward=not (self.ep_config.uses_backward_grad_hooks and self.ep_config.has_grad_sync_peers),
            )
            return routed + shared

        routed = self._dispatch_compute_combine(flat, experts, weights, input_dtype).view(*orig_shape)
        return routed + shared_fn(*side_inputs)

    def _dispatch_compute_combine(
        self,
        flat: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        input_dtype: torch.dtype,
        *,
        after_combine: Callable[[torch.cuda.Event | None], None] | None = None,
        after_bwd_combine: Callable[[torch.cuda.Event | None], None] | None = None,
    ) -> torch.Tensor:
        """Dispatch -> expert compute -> combine, with the expert-TP sum in token space outside that span:
        inside it, the strided ETP all-reduce couples DeepEP dispatch groups and times out their barrier."""
        # Before the dispatch, not inside the span: a first-call trace between dispatch and combine
        # stalls every peer in DeepEP's barrier.
        if not self._expert_kernels_warmed:
            self._warm_expert_kernels(flat.device, input_dtype, flat.shape[-1], experts.shape[1])

        layer_dict = self.__dict__
        if (
            BALANCING_BIASES_ATTR in layer_dict
            or layer_dict.get(NATIVE_BALANCING_BIAS_ADOPTED_ATTR, False)
            or type(self).balancing_biases is not EPBalancingBiasMixin.balancing_biases
        ):
            self._record_expert_load(experts)

        if self._capture_routing:
            # Capture the global expert ids before dispatch localizes them; int16 (num_experts < 32768).
            self._captured_routing_chunks.append(experts.detach().to(torch.int16))

        if self.expert_tp_size > 1:
            # Both operands need the ETP backward sum; without either, the router and everything
            # upstream of it trains on a 1/expert_tp_size gradient.
            flat = SumGradAcrossGroup.apply(flat, self.expert_tp_group)
            weights = SumGradAcrossGroup.apply(weights, self.expert_tp_group)

        if not (flat.requires_grad or weights.requires_grad):
            flat = self._rank_uniform_dispatch_input(flat, weights)

        bwd_event_box: dict | None = None
        if after_bwd_combine is not None and flat.is_cuda and torch.is_grad_enabled() and flat.requires_grad:
            bwd_event_box = {}
            flat = _BwdAfterDispatchCombineHook.apply(flat, after_bwd_combine, bwd_event_box)

        perf = self._perf
        use_perf = perf is not _RECORD_FUNCTION or _PROFILER_ENABLED is None or _PROFILER_ENABLED()
        dispatcher = self.dispatcher
        if use_perf:
            with perf("ep.dispatch"):
                recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = dispatcher.dispatch(
                    flat, experts, weights, owner=self
                )
        else:
            recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = dispatcher.dispatch(
                flat, experts, weights, owner=self
            )

        if bwd_event_box is not None and recv_x.requires_grad:
            recv_x = _BwdCombineEventMarker.apply(recv_x, bwd_event_box)

        if use_perf:
            with perf("ep.expert_compute"):
                output = self._compute_experts(
                    recv_x, recv_topk_idx, recv_topk_weights, input_dtype, recv_counts=recv_counts
                )
        else:
            output = self._compute_experts(
                recv_x, recv_topk_idx, recv_topk_weights, input_dtype, recv_counts=recv_counts
            )

        combine_start_event = None
        if after_combine is not None and flat.is_cuda:
            combine_start_event = torch.cuda.Event()
            combine_start_event.record(torch.cuda.current_stream(flat.device))

        if use_perf:
            with perf("ep.combine"):
                combined = dispatcher.combine(output, recv_topk_weights, handle, owner=self)
        else:
            combined = dispatcher.combine(output, recv_topk_weights, handle, owner=self)

        # Launch side-stream phase 2 AFTER DeepEP combine is enqueued on current_stream (waiting only on
        # combine_start_event) so DeepEP acquires its SMs first without cross-rank NVLink skew.
        if after_combine is not None:
            after_combine(combine_start_event)

        if self.expert_tp_size > 1:
            # The partners' partial outputs summed in token space: exact because the combine is linear, and the
            # identity backward is right because SumGradAcrossGroup reduces the input grad before the dispatch.
            combined = SumAcrossGroup.apply(combined.clone(), self.expert_tp_group)

        return combined

    def _rank_uniform_dispatch_input(self, flat: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """``flat`` as a grad-requiring leaf when the experts train but no dispatch operand needs grad, so every rank
        builds the same dispatch/combine backward nodes."""
        # Without the leaf a rank whose experts got no token joins the graph only through a constant,
        # skips DeepEP collectives its peers enter, and hangs or mispairs them; its grad is discarded.
        if flat.requires_grad or weights.requires_grad:
            return flat
        if not (self.training and torch.is_grad_enabled()) or self.ep_size <= 1:
            return flat
        if not any(param.requires_grad for _, param in self.expert_named_params()):
            return flat
        return flat.detach().requires_grad_()


def named_ep_layers(model: nn.Module) -> list[tuple[str, EPMoELayerBase]]:
    """This model's EP layers as ``(module path, layer)``. By ``isinstance``, since a PEFT ``modules_to_save`` wrapper
    forwards ``__getattr__`` to the layer it holds and a probe would match it too."""
    return [(name, module) for name, module in model.named_modules() if isinstance(module, EPMoELayerBase)]
