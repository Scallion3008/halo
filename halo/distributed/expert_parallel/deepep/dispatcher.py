"""The DeepEP token dispatcher, its dispatch/combine autograd functions and their checkpoint-recompute replay."""

from __future__ import annotations

import contextlib
import logging
import sys
import weakref
from functools import partial

import torch
import torch.nn as nn

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.deepep.backends import (
    DeepEPBackend,
    build_ep_backend,
    deep_ep,
    deep_ep_available,
    free_all_ep_buffers,
)
from halo.distributed.expert_parallel.deepep.capacity import capacity_scope
from halo.models.gradient_checkpointing import active_recompute_scope, in_backward_pass
from halo.runtime.collectives import barrier
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Dispatchers holding a claim, which teardown drops. Weak, so it follows each rank's garbage collector and never
# decides which buffers are freed or in what order.
_live_dispatchers: weakref.WeakValueDictionary = weakref.WeakValueDictionary()


def _deterministic_dispatch() -> bool:
    """HF's ``Trainer.__init__`` turns torch's deterministic mode on for ``full_determinism``."""
    return torch.are_deterministic_algorithms_enabled()


def _release_uninitialized_memory_fill() -> None:
    """Switch off ``fill_uninitialized_memory`` under deterministic mode, for the process: DeepEP asserts the two are
    not on together (the fill races its communication-stream allocations)."""
    if torch.are_deterministic_algorithms_enabled() and torch.utils.deterministic.fill_uninitialized_memory:
        torch.utils.deterministic.fill_uninitialized_memory = False
        if is_global_main_process():
            logger.warning(
                "Deterministic algorithms are on with an EP model: setting "
                "torch.utils.deterministic.fill_uninitialized_memory=False for the rest of the process, "
                "which DeepEP's dispatch and combine require under deterministic mode."
            )


def _prepare_wire_tensor(x: torch.Tensor, backend: DeepEPBackend) -> torch.Tensor:
    """Keep a 2D row-strided tensor uncopied when the backend pads it directly into a contiguous wire buffer."""
    if backend.accepts_strided_input and x.ndim == 2 and x.stride(-1) == 1:
        return x
    return x if x.is_contiguous() else x.contiguous()


def _dispatch_backward(ctx, grad_recv_x: torch.Tensor, grad_recv_topk_weights) -> tuple[torch.Tensor, torch.Tensor]:
    """The gradient of a dispatch: a combine over the layout cached on ``ctx.handle``."""
    grad_x, grad_topk_weights = ctx.dispatcher.backend.dispatch_backward(
        _prepare_wire_tensor(grad_recv_x, ctx.dispatcher.backend), grad_recv_topk_weights, ctx.handle
    )
    if grad_x.dtype != ctx.input_dtype:
        grad_x = grad_x.to(ctx.input_dtype)
    return grad_x, grad_topk_weights


def _combine_backward(ctx, grad_combined_x: torch.Tensor) -> torch.Tensor:
    """The gradient of a combine: a dispatch over the layout cached on ``ctx.handle``."""
    grad_x = ctx.dispatcher.backend.combine_backward(
        _prepare_wire_tensor(grad_combined_x, ctx.dispatcher.backend), ctx.handle
    )
    if grad_x.dtype != ctx.input_dtype:
        grad_x = grad_x.to(ctx.input_dtype)
    return grad_x


class DeepEPDispatchFunction(torch.autograd.Function):
    """DeepEP dispatch; its backward is a combine. The handle and receive counts pass through as non-tensor outputs."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor, dispatcher):
        backend = dispatcher.backend
        x = _prepare_wire_tensor(x, backend)
        topk_idx_t = dispatcher._topk_idx_t
        if topk_idx_t is None:
            topk_idx_t = deep_ep().topk_idx_t
        if not topk_idx.is_contiguous():
            topk_idx = topk_idx.contiguous()
        if topk_idx.dtype is not topk_idx_t:
            topk_idx = topk_idx.to(topk_idx_t)
        # DeepEP asserts contiguous float32 top-k weights.
        if topk_weights.dtype is not torch.float32:
            topk_weights = topk_weights.to(dtype=torch.float32)
        if not topk_weights.is_contiguous():
            topk_weights = topk_weights.contiguous()
        recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = backend.dispatch_forward(
            x, topk_idx, topk_weights
        )
        ctx.dispatcher = dispatcher
        ctx.handle = handle
        ctx.input_dtype = x.dtype
        return recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts

    @staticmethod
    def backward(ctx, grad_recv_x, grad_recv_topk_idx, grad_recv_topk_weights, grad_handle, grad_recv_counts):
        grad_x, grad_topk_weights = _dispatch_backward(ctx, grad_recv_x, grad_recv_topk_weights)
        return grad_x, None, grad_topk_weights, None


class DeepEPCombineFunction(torch.autograd.Function):
    """DeepEP combine; its backward is a dispatch reusing the layout ``handle`` carries."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, topk_weights: torch.Tensor, handle: object, dispatcher):
        backend = dispatcher.backend
        x = _prepare_wire_tensor(x, backend)
        if topk_weights.dtype is not torch.float32:
            topk_weights = topk_weights.to(dtype=torch.float32)
        if not topk_weights.is_contiguous():
            topk_weights = topk_weights.contiguous()
        combined_x = backend.combine_forward(x, topk_weights, handle)
        ctx.dispatcher = dispatcher
        ctx.handle = handle
        ctx.input_dtype = x.dtype
        return combined_x

    @staticmethod
    def backward(ctx, grad_combined_x):
        return _combine_backward(ctx, grad_combined_x), None, None, None


class ReplayDispatchFunction(torch.autograd.Function):
    """A dispatch replayed from its cached results during the GC recompute; its backward is the combine."""

    @staticmethod
    def forward(
        ctx,
        x,
        topk_idx,
        topk_weights,
        dispatcher,
        cached_recv_x,
        cached_recv_topk_idx,
        cached_recv_topk_weights,
        cached_handle,
    ):
        ctx.dispatcher = dispatcher
        ctx.handle = cached_handle
        ctx.input_dtype = x.dtype
        return cached_recv_x, cached_recv_topk_idx, cached_recv_topk_weights, cached_handle

    @staticmethod
    def backward(ctx, grad_recv_x, grad_recv_topk_idx, grad_recv_topk_weights, grad_handle):
        grad_x, grad_topk_weights = _dispatch_backward(ctx, grad_recv_x, grad_recv_topk_weights)
        return grad_x, None, grad_topk_weights, None, None, None, None, None


class ReplayCombineFunction(torch.autograd.Function):
    """A combine replayed from its cached result during the GC recompute; its backward is the dispatch."""

    @staticmethod
    def forward(ctx, x, topk_weights, handle, dispatcher, cached_combined_x):
        ctx.dispatcher = dispatcher
        ctx.handle = handle
        ctx.input_dtype = x.dtype
        return cached_combined_x

    @staticmethod
    def backward(ctx, grad_combined_x):
        return _combine_backward(ctx, grad_combined_x), None, None, None, None


class ReplayCombineDeferredSideFunction(torch.autograd.Function):
    """Combine replay fused with a deferred side-stream branch during reentrant GC recompute.

    Pass 1 caches ``(routed + shared).detach()`` in place of the raw combine output, so recompute skips the side branch
    (when no DeepEP runs) while still returning the bit-exact sum to any downstream layer ops. In backward, the side
    branch's recompute and backward run on ``side_stream`` concurrently with ``combine_backward`` (``dispatch_impl`` on
    DeepEP's communication stream), hiding both behind DeepEP and avoiding holding side intermediates across the
    routed-experts backward peak.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        handle: object,
        dispatcher,
        cached_moe_out: torch.Tensor,
        side_stream: torch.cuda.Stream,
        current_stream: torch.cuda.Stream,
        side_fn,
        *side_inputs: torch.Tensor,
    ):
        ctx.dispatcher = dispatcher
        ctx.handle = handle
        ctx.input_dtype = x.dtype
        ctx.side_stream = side_stream
        ctx.current_stream = current_stream
        ctx.side_fn = side_fn
        ctx.input_requires_grad = tuple(t.requires_grad for t in side_inputs)
        ctx.cuda_autocast_enabled = torch.is_autocast_enabled("cuda")
        ctx.cuda_autocast_dtype = torch.get_autocast_dtype("cuda")
        ctx.autocast_cache_enabled = torch.is_autocast_cache_enabled()
        ctx.save_for_backward(*side_inputs)
        return cached_moe_out.view_as(cached_moe_out)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor | None):
        if grad_out is None:
            return (None,) * (8 + len(ctx.input_requires_grad))
        side = ctx.side_stream
        current = ctx.current_stream
        saved_inputs = ctx.saved_tensors
        # Gate ``side`` on ``current`` BEFORE ``_combine_backward`` makes ``current`` wait on DeepEP's stream, so the
        # side recompute + backward launches as soon as ``grad_out`` is ready (concurrently with ``combine_backward``).
        side.wait_stream(current)
        grad_out.record_stream(side)
        for tensor in saved_inputs:
            tensor.record_stream(side)

        grad_x = _combine_backward(ctx, grad_out.reshape(-1, grad_out.shape[-1]))

        detached_inputs = tuple(
            t.detach().requires_grad_(req) for t, req in zip(saved_inputs, ctx.input_requires_grad, strict=True)
        )
        autocast_ctx = (
            torch.amp.autocast(
                "cuda",
                enabled=True,
                dtype=ctx.cuda_autocast_dtype,
                cache_enabled=ctx.autocast_cache_enabled,
            )
            if ctx.cuda_autocast_enabled
            else contextlib.nullcontext()
        )
        with torch.cuda.stream(side), torch.enable_grad(), autocast_ctx:
            side_out = ctx.side_fn(*detached_inputs)
            if side_out.requires_grad:
                torch.autograd.backward(side_out, grad_out)

        grad_side_inputs = tuple(t.grad for t in detached_inputs)
        for grad in grad_side_inputs:
            if grad is not None:
                grad.record_stream(current)
        # Ensure late AccumulateGrad kernels on ``side`` finish before backward returns on ``current``.
        torch.autograd.Variable._execution_engine.queue_callback(partial(current.wait_stream, side))
        return grad_x, None, None, None, None, None, None, None, *grad_side_inputs


class DeepEPDispatcher:
    """One MoE layer's token dispatcher. At ``ep_size <= 1`` every expert is local (and DeepEP cannot run), so dispatch
    and combine are the identity and no backend is built."""

    _topk_idx_t: torch.dtype | None = None

    def __init__(self, ep_config: EPConfig, num_experts: int, hidden_dim: int):
        self.ep_config = ep_config
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        # Under expert TP each ETP group dispatches within its own sub-EP group; without it this is the EP group.
        self.dispatch_group = ep_config.dispatch_ep_group
        self.ep_size = ep_config.ep_size
        self.spans_domains = ep_config.spans_domains
        self._noop = self.ep_size <= 1
        self._live = False
        self.backend: DeepEPBackend | None = None

        if self._noop:
            if is_global_main_process():
                logger.info(f"DeepEPDispatcher (noop): all experts local, ep_size={self.ep_size}")
            return
        if not deep_ep_available():
            raise ImportError(
                "DeepEP is required for Expert Parallelism but is not installed. "
                "See agent-docs/infrastructure/deepep.md for installation instructions."
            )
        self._topk_idx_t = deep_ep().topk_idx_t
        self.backend = build_ep_backend(self, ep_config.ep_buffer_backend)

    def dispatch(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor, *, owner: nn.Module):
        """Dispatch tokens to their experts' ranks →
        ``(recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts)``; the identity in no-op mode. In a recompute
        scope the original pass caches its results under ``owner`` and the recompute replays them, since a second
        DeepEP dispatch invalidates the original backward's handle and corrupts every gradient."""
        if self._noop:
            return x, topk_idx, topk_weights, None, None
        scope = active_recompute_scope()
        if scope is None and owner.training and in_backward_pass():
            raise RuntimeError(
                f"{type(owner).__name__}: training forward inside backward with no EP checkpoint "
                f"scope — gradient checkpointing was re-enabled without install_recompute_scopes "
                f"(TRL's disable_gradient_checkpointing context manager re-installs a bare "
                f"checkpoint on exit). A second DeepEP dispatch here corrupts every gradient."
            )
        slot = scope.slot(owner, "dispatch") if scope is not None else None
        if scope is not None and scope.is_recompute:
            replayed = ReplayDispatchFunction.apply(
                x,
                topk_idx,
                topk_weights,
                self,
                slot["recv_x"],
                slot["recv_topk_idx"],
                slot["recv_topk_weights"],
                slot["handle"],
            )
            return (*replayed, slot["recv_counts"])
        self._ensure_buffer(x.shape[0], topk_idx.shape[1])
        recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = DeepEPDispatchFunction.apply(
            x, topk_idx, topk_weights, self
        )
        if slot is not None:
            # Detached aliases, not clones: DeepEP's copy epilogue lands every result in an allocator-owned
            # tensor (never a view of the shared arena) and nothing downstream writes into them in place.
            slot.update(
                recv_x=recv_x.detach(),
                recv_topk_idx=recv_topk_idx.detach() if recv_topk_idx is not None else None,
                recv_topk_weights=recv_topk_weights.detach() if recv_topk_weights is not None else None,
                handle=handle,
                recv_counts=recv_counts,
            )
        return recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts

    def _ensure_buffer(self, num_tokens: int, num_topk: int) -> None:
        """COLLECTIVE over the EP group."""
        deterministic = _deterministic_dispatch()
        if deterministic:
            _release_uninitialized_memory_fill()
        self.backend.ensure(num_tokens, num_topk, deterministic=deterministic)
        if not self._live:
            _live_dispatchers[id(self)] = self
            self._live = True

    def combine(
        self, x: torch.Tensor, topk_weights: torch.Tensor, handle: object, *, owner: nn.Module
    ) -> torch.Tensor:
        """Combine expert outputs back to their tokens' positions; the identity in no-op mode. Replayed under
        ``owner`` in a recompute like :meth:`dispatch`, since the combine writes the same shared buffer."""
        if self._noop:
            return x
        scope = active_recompute_scope()
        if scope is None:
            return DeepEPCombineFunction.apply(x, topk_weights, handle, self)
        slot = scope.slot(owner, "combine")
        if scope.is_recompute:
            deferred = getattr(owner, "_pending_deferred_side", None)
            if deferred is not None:
                owner._pending_deferred_side = None
                side_stream, current_stream, side_fn, forked_inputs, cached_moe_out = deferred
                return ReplayCombineDeferredSideFunction.apply(
                    x,
                    topk_weights,
                    handle,
                    self,
                    cached_moe_out,
                    side_stream,
                    current_stream,
                    side_fn,
                    *forked_inputs,
                )
            return ReplayCombineFunction.apply(x, topk_weights, handle, self, slot["combined"])
        combined = DeepEPCombineFunction.apply(x, topk_weights, handle, self)
        slot["combined"] = combined.detach()
        captured = getattr(owner, "_capture_combine_slots", None)
        if captured is not None:
            captured.append(slot)
        return combined

    def destroy(self, *, free_buffer: bool = True) -> None:
        """Drop this layer's claim (idempotent). With ``free_buffer``, COLLECTIVE over the EP group: freed once no
        layer on any rank claims it, so call only from a rank-synchronized point."""
        if not self._live:
            return
        self._live = False  # first, against re-entry
        _live_dispatchers.pop(id(self), None)
        self.backend.destroy(free_buffer=free_buffer)

    def __del__(self, _is_finalizing=sys.is_finalizing):
        # Interpreter teardown can clear this module's globals before the finalizer runs, so the
        # shutdown probe is bound as a default; past it the CUDA context may already be gone.
        if _is_finalizing():
            return
        # Drop the claim only: freeing is a collective, and the garbage collector fires at a moment no
        # other rank agrees on. destroy_all_dispatchers() frees what this leaves, at a barriered teardown.
        with contextlib.suppress(Exception):
            self.destroy(free_buffer=False)


def destroy_all_dispatchers() -> None:
    """COLLECTIVE over the world. Free every DeepEP buffer; call before ``dist.destroy_process_group()``, as Gin frees
    through the group communicator (after it, ``cudaErrorIllegalAddress``). The leading barrier aligns ranks after
    rank-asymmetric work under the process-group timeout, instead of the device-side
    ``HALO_DEEPEP_GPU_TIMEOUT_SECONDS`` spin of ``buffer.destroy()``; a MoE-less pipeline stage enters it too.
    Dispatchers only drop claims and arenas free in build order, since live dispatchers depend on each rank's GC and a
    free on the last claim would spin ranks in different barriers."""
    barrier()
    for dispatcher in list(_live_dispatchers.values()):
        dispatcher.destroy(free_buffer=False)
    free_all_ep_buffers()
    # The capacity entries hold their EP groups, which would pin every communicator past teardown.
    capacity_scope.clear()
