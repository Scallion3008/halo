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

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover — CPU-only environments without triton
    triton = None
    tl = None

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.deepep.dispatcher import DeepEPDispatcher
from halo.distributed.expert_parallel.moe_layer.balancing_bias import EPBalancingBiasMixin
from halo.distributed.expert_parallel.moe_layer.compute import EPExpertComputeMixin
from halo.distributed.expert_parallel.moe_layer.expert_lora import EPExpertLoraMixin
from halo.distributed.expert_parallel.moe_layer.gather import EPGatherMixin
from halo.distributed.expert_parallel.moe_layer.grad_sync import EPGradSyncMixin
from halo.distributed.expert_parallel.moe_layer.routing import EPRoutingMixin
from halo.distributed.grad_reduce import SumAcrossGroup, SumGradAcrossGroup
from halo.env import env_flag
from halo.hardware import current_device
from halo.models.gradient_checkpointing import active_recompute_scope
from halo.models.moe.family_specs import MoEFamilySpec
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Per-device side stream for overlapping shared/dense MLPs with DeepEP dispatch/combine.
_shared_overlap_streams: dict[int, torch.cuda.Stream] = {}
# Below this token count per rank, DeepEP combine completes before Python launches the side stream, so the event
# syncs and autograd fork/join nodes cost more than the overlap saves.
_SHARED_OVERLAP_MIN_TOKENS = 2048
_STRIDED_ADD_BLOCK_C = 1024
_STRIDED_ADD_ROWS = 4
_STRIDED_ADD_ALIGN_ELEMS = 8
_warmed_strided_add: set[tuple[int, int, int, torch.dtype]] = set()

if triton is not None:

    @triton.jit(do_not_specialize=["n_rows", "row_stride"])
    def _strided_add_kernel(
        a_ptr,
        b_ptr,
        out_ptr,
        n_rows,
        hidden,
        row_stride,
        ALIGNED_STRIDE: tl.constexpr,
        BLOCK_C: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        col_mask = cols < hidden
        hidden_i64 = hidden.to(tl.int64)
        row_stride_i64 = row_stride.to(tl.int64)
        if ALIGNED_STRIDE:
            stride_units = row_stride_i64 // 8
            hidden_units = hidden_i64 // 8
        for r in tl.static_range(ROWS):
            row = row0 + r
            row_valid = row < n_rows
            if ALIGNED_STRIDE:
                a_row_off = (row * stride_units) * 8
                b_row_off = (row * hidden_units) * 8
            else:
                a_row_off = row * row_stride_i64
                b_row_off = row * hidden_i64
            mask = row_valid & col_mask
            a = tl.load(a_ptr + a_row_off + cols, mask=mask)
            b = tl.load(b_ptr + b_row_off + cols, mask=mask)
            tl.store(out_ptr + b_row_off + cols, (a.to(tl.float32) + b.to(tl.float32)).to(a.dtype), mask=mask)


def _row_strided_layout(t: torch.Tensor) -> tuple[int, int, int] | None:
    """Return ``(n_rows, hidden, row_stride)`` if ``t`` is a non-contiguous row-strided view whose outer dimensions
    flatten cleanly over ``row_stride`` (e.g. a wire-padded DeepEP combine slice); else ``None``."""
    if t.is_contiguous() or t.ndim < 2 or t.stride(-1) != 1:
        return None
    hidden = t.shape[-1]
    row_stride = t.stride(-2)
    expected = row_stride
    n_rows = t.shape[-2]
    for dim in range(t.ndim - 3, -1, -1):
        size = t.shape[dim]
        if size > 1:
            expected *= t.shape[dim + 1]
            if t.stride(dim) != expected:
                return None
        n_rows *= size
    return n_rows, hidden, row_stride


def _launch_strided_add(a: torch.Tensor, b: torch.Tensor, n_rows: int, hidden: int, row_stride: int) -> torch.Tensor:
    out = torch.empty_like(b)
    if n_rows > 0:
        aligned = (row_stride % _STRIDED_ADD_ALIGN_ELEMS == 0) and (hidden % _STRIDED_ADD_ALIGN_ELEMS == 0)
        grid = (triton.cdiv(n_rows, _STRIDED_ADD_ROWS), triton.cdiv(hidden, _STRIDED_ADD_BLOCK_C))
        _strided_add_kernel[grid](
            a,
            b,
            out,
            n_rows,
            hidden,
            row_stride,
            ALIGNED_STRIDE=aligned,
            BLOCK_C=_STRIDED_ADD_BLOCK_C,
            ROWS=_STRIDED_ADD_ROWS,
            num_warps=4,
        )
    return out


class _StridedAddFunction(torch.autograd.Function):
    """Vectorized ``a + b`` where ``a`` is row-strided and ``b`` is contiguous; backward is identity."""

    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, n_rows: int, hidden: int, row_stride: int) -> torch.Tensor:
        return _launch_strided_add(a, b, n_rows, hidden, row_stride)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return grad_out, grad_out, None, None, None


def _add_routed_shared(routed: torch.Tensor, shared: torch.Tensor) -> torch.Tensor:
    """Add a wire-padded row-strided ``routed`` tensor and contiguous ``shared`` tensor using 128-bit vector loads,
    avoiding PyTorch's 4-element unvectorized ``elementwise_kernel`` fallback on strided views."""
    if (
        triton is not None
        and routed.is_cuda
        and shared.is_cuda
        and shared.is_contiguous()
        and routed.shape == shared.shape
        and routed.dtype == shared.dtype
        and routed.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and not torch.compiler.is_compiling()
    ):
        layout = _row_strided_layout(routed)
        if layout is not None:
            n_rows, hidden, row_stride = layout
            return _StridedAddFunction.apply(routed, shared, n_rows, hidden, row_stride)
    return routed + shared


def _warm_strided_add(hidden: int, padded_hidden: int, device: torch.device, dtype: torch.dtype) -> None:
    """Precompile :func:`_strided_add_kernel` before the first DeepEP dispatch so no JIT runs inside the EP span."""
    if triton is None or device.type != "cuda" or padded_hidden <= hidden:
        return
    if dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, hidden, padded_hidden, dtype)
    if key in _warmed_strided_add:
        return
    wide = torch.zeros((16, padded_hidden), device=device, dtype=dtype)
    rhs = torch.zeros((16, hidden), device=device, dtype=dtype)
    _launch_strided_add(wide[:, :hidden], rhs, 16, hidden, padded_hidden)
    _warmed_strided_add.add(key)


def shared_overlap_enabled() -> bool:
    """Whether dual-stream overlap of shared/dense MLPs with DeepEP is enabled (default on; ``0`` disables)."""
    return env_flag("HALO_EP_SHARED_OVERLAP", default=True)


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


def run_with_side_stream(
    x: torch.Tensor,
    side_fn: Callable[..., torch.Tensor],
    main_fn: Callable[[], torch.Tensor],
    device: torch.device | int,
    *extra_side_inputs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ``side_fn(x_side, *extra_side)`` on a per-device side stream concurrently with ``main_fn()`` on the current
    stream in both forward and backward, returning ``(main_out, side_out)``. Falls back sequentially off CUDA."""
    if not x.is_cuda:
        return main_fn(), side_fn(x, *extra_side_inputs)
    side = _side_stream_for(device)
    current = torch.cuda.current_stream(device)
    # Applied on ``current`` so ``_SideStreamFork.backward`` runs on ``current`` and joins ``side`` back to it.
    forked = _SideStreamFork.apply(side, current, x, *extra_side_inputs)
    main_out = main_fn()
    # Enqueue ``side_fn`` after ``main_fn`` so its full-SM GEMMs do not stall ``dispatch``'s leading pad/all-to-all
    # under ``CUDA_DEVICE_MAX_CONNECTIONS=1``; instead it runs concurrently with ``combine_impl``, which is async on
    # CPU and longer than ``dispatch_impl``.
    with torch.cuda.stream(side):
        side_out = side_fn(*forked)
        # Applied on ``side`` so ``_SideStreamJoin.backward`` is tagged with ``side``: autograd syncs ``current`` ->
        # ``side`` right after the downstream add's backward, overlapping ``side_fn`` backward with DeepEP backward.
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

    # Safe defaults for test stubs that bypass ``_init_ep_state``.
    _expert_kernels_warmed: bool = False
    _strided_add_warmed: bool = False
    _pending_combine_side_stream: torch.cuda.Stream | None = None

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
        if not (self._allow_shared_overlap and self.ep_size > 1 and tensor.is_cuda):
            return False
        n_tokens = (
            tensor.shape[0]
            if tensor.ndim == 2
            else (tensor.numel() // tensor.shape[-1] if tensor.ndim > 2 and tensor.shape[-1] else 0)
        )
        return (
            n_tokens >= _SHARED_OVERLAP_MIN_TOKENS and shared_overlap_enabled() and not torch.compiler.is_compiling()
        )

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
        self._strided_add_warmed = False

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
        # Transient per-call coordination for combine-side overlap and reentrant-GC deferred shared recompute.
        self._pending_combine_side_stream: torch.cuda.Stream | None = None
        self._capture_combine_slots: list[dict] | None = None
        self._pending_deferred_side: tuple | None = None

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

        scope = active_recompute_scope()
        slot_shared = scope.slot(self, "shared_replay") if scope is not None else None

        if slot_shared is not None and scope.is_recompute and slot_shared.get("deferred", False):
            side = _side_stream_for(flat.device)
            current = torch.cuda.current_stream(flat.device)
            # Applied before ``_dispatch_compute_combine`` so its lower ``sequence_nr`` makes autograd pop
            # ``_SideStreamFork.backward`` only after ``dispatch_backward`` is enqueued, avoiding stalling experts bwd.
            forked = _SideStreamFork.apply(side, current, *side_inputs)
            self._pending_deferred_side = (side, current, shared_fn, forked, slot_shared["moe_out"])
            try:
                moe_out = self._dispatch_compute_combine(flat, experts, weights, input_dtype)
                if self._pending_deferred_side is not None:
                    raise RuntimeError(
                        f"{type(self).__name__}: deferred shared-expert recompute was armed for checkpoint replay, "
                        "but dispatcher.combine did not consume it."
                    )
                return moe_out.view(*orig_shape)
            finally:
                self._pending_deferred_side = None

        can_overlap = (
            self.can_overlap_shared(flat)
            and bool(side_inputs)
            and (not torch.is_grad_enabled() or any(tensor.requires_grad for tensor in side_inputs))
        )
        if can_overlap:
            # Reentrant GC Pass 1 runs under ``no_grad`` with ``scope.grad_enabled=True``; non-reentrant Pass 1 runs
            # with grad enabled and must keep normal recompute so ``saved_tensors_hooks`` can repopulate.
            is_reentrant_pass1 = (
                slot_shared is not None
                and not scope.is_recompute
                and scope.grad_enabled
                and not torch.is_grad_enabled()
            )
            gate_combine = scope is None or not scope.is_recompute
            captured_slots: list[dict] = []
            if gate_combine:
                self._pending_combine_side_stream = _side_stream_for(flat.device)
            if is_reentrant_pass1:
                self._capture_combine_slots = captured_slots
            try:
                routed, shared = run_with_side_stream(
                    side_inputs[0],
                    shared_fn,
                    lambda: self._dispatch_compute_combine(flat, experts, weights, input_dtype).view(*orig_shape),
                    flat.device,
                    *side_inputs[1:],
                )
            finally:
                self._pending_combine_side_stream = None
                self._capture_combine_slots = None
            moe_out = _add_routed_shared(routed, shared)
            if slot_shared is not None and not scope.is_recompute:
                # Only fuse when nothing between ``dispatcher.combine`` and ``+ shared`` transformed ``combined``
                # (e.g. ``fc2_latent_proj`` is Identity and ``expert_tp_size == 1``), so ``routed`` aliases ``combined``.
                slot_combine = captured_slots[0] if len(captured_slots) == 1 else None
                cached_combined = slot_combine.get("combined") if slot_combine is not None else None
                can_defer = (
                    is_reentrant_pass1
                    and self.expert_tp_size == 1
                    and cached_combined is not None
                    and routed.data_ptr() == cached_combined.data_ptr()
                    and routed.numel() == cached_combined.numel()
                    and routed.dtype == cached_combined.dtype
                    and shared.shape == orig_shape
                    and moe_out.shape == orig_shape
                )
                if can_defer:
                    slot_shared["deferred"] = True
                    slot_shared["moe_out"] = moe_out.detach()
                    # Drop the (often wire-padded) raw combine tensor so peak replay memory shrinks rather than grows.
                    slot_combine["combined"] = None
                else:
                    slot_shared["deferred"] = False
            return moe_out

        if slot_shared is not None and not scope.is_recompute:
            slot_shared["deferred"] = False
        routed = self._dispatch_compute_combine(flat, experts, weights, input_dtype).view(*orig_shape)
        return _add_routed_shared(routed, shared_fn(*side_inputs))

    def _dispatch_compute_combine(
        self, flat: torch.Tensor, experts: torch.Tensor, weights: torch.Tensor, input_dtype: torch.dtype
    ) -> torch.Tensor:
        """Dispatch -> expert compute -> combine, with the expert-TP sum in token space outside that span:
        inside it, the strided ETP all-reduce couples DeepEP dispatch groups and times out their barrier."""
        # Before the dispatch, not inside the span: a first-call trace between dispatch and combine
        # stalls every peer in DeepEP's barrier.
        if not self._expert_kernels_warmed:
            self._warm_expert_kernels(flat.device, input_dtype, flat.shape[-1], experts.shape[1])
        backend = getattr(self.dispatcher, "backend", None)
        if not self._strided_add_warmed:
            padded_hidden = getattr(backend, "padded_hidden", None)
            if padded_hidden is not None:
                _warm_strided_add(self.hidden_dim, padded_hidden, flat.device, input_dtype)
            self._strided_add_warmed = True

        self._record_expert_load(experts)

        if self._capture_routing:
            # Capture the global expert ids before dispatch localizes them; int16 (num_experts < 32768).
            self._captured_routing_chunks.append(experts.detach().to(torch.int16))

        if self.expert_tp_size > 1:
            # Both operands need the ETP backward sum; without either, the router and everything
            # upstream of it trains on a 1/expert_tp_size gradient.
            flat = SumGradAcrossGroup.apply(flat, self.expert_tp_group)
            weights = SumGradAcrossGroup.apply(weights, self.expert_tp_group)

        flat = self._rank_uniform_dispatch_input(flat, weights)

        perf = self._perf
        if perf is not torch.profiler.record_function or torch.autograd._profiler_enabled():
            with perf("ep.dispatch"):
                recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = self.dispatcher.dispatch(
                    flat, experts, weights, owner=self
                )
            with perf("ep.expert_compute"):
                output = self._compute_experts(
                    recv_x, recv_topk_idx, recv_topk_weights, input_dtype, recv_counts=recv_counts
                )
            with perf("ep.combine"):
                combined = self._combine_routed(output, recv_topk_weights, handle, backend)
        else:
            recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = self.dispatcher.dispatch(
                flat, experts, weights, owner=self
            )
            output = self._compute_experts(
                recv_x, recv_topk_idx, recv_topk_weights, input_dtype, recv_counts=recv_counts
            )
            combined = self._combine_routed(output, recv_topk_weights, handle, backend)

        if self.expert_tp_size > 1:
            # The partners' partial outputs summed in token space: exact because the combine is linear, and the
            # identity backward is right because SumGradAcrossGroup reduces the input grad before the dispatch.
            combined = SumAcrossGroup.apply(combined.clone(), self.expert_tp_group)

        return combined

    def _combine_routed(
        self, output: torch.Tensor, recv_topk_weights: torch.Tensor, handle: object, backend: object
    ) -> torch.Tensor:
        try:
            side = self._pending_combine_side_stream
            if side is not None:
                # Gate ``side`` after expert compute and before ``combine`` waits on DeepEP so ``side_fn`` starts right
                # alongside ``combine_impl`` even when ``CUDA_DEVICE_MAX_CONNECTIONS > 1``.
                side.wait_stream(torch.cuda.current_stream(output.device))
            return self.dispatcher.combine(output, recv_topk_weights, handle, owner=self)
        finally:
            if backend is not None and getattr(backend, "_pending_zero_padded", None) is not None:
                backend.clear_pending_zero_padded()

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
