"""Gradient clipping: the ``clip_grad_norm_`` each parallel mode installs, the true global L2 norm they reduce across
EP/TP/FSDP/PP shards, and the primitives every clip path shares."""

from __future__ import annotations

import array
import math
from collections import defaultdict, deque
from collections.abc import Callable

import torch
import torch.distributed as dist
import torch.nn as nn
import triton
import triton.language as tl
from torch.distributed.tensor import DTensor

from halo.distributed.mesh import MeshDim, dp_group, mesh_dim_names, tp_group
from halo.hardware import current_device
from halo.trainers.parallelism.ep_layers import require_ep_config

_NORM_BLOCK_SIZE = tl.constexpr(4096)
_NORM_BLOCKS_PER_PROGRAM = 32
_NORM_PER_PROGRAM = _NORM_BLOCK_SIZE.value * _NORM_BLOCKS_PER_PROGRAM
_NORM_MAX_TENSORS_PER_LAUNCH = 256
_NORM_NUM_WARPS = 8
_NORM_INDEX_ROWS = 3
_NORM_MIN_TRITON_NUMEL = 65536
_NORM_MAX_STAGING_BYTES = 256 * 1024
_NORM_ALIGN_BYTES = tl.constexpr(16)
_NORM_TRITON_DTYPES = frozenset({torch.bfloat16, torch.float32})

_norm_staging_slots: dict[tuple[torch.device, int], deque[tuple[torch.Tensor, memoryview, torch.cuda.Event]]] = {}


@triton.constexpr_function
def _norm_halvings(size: int) -> int:
    return size.bit_length() - 1


@triton.jit(do_not_specialize=["num_tensors"])
def _multi_tensor_norm_sq_kernel(
    base_ptr,
    index_table,
    out_partials,
    num_tensors,
    ALIGNED: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Squared L2 norm across up to ``TABLE_SIZE`` contiguous tensors of one dtype in one launch. ``num_tensors`` is
    unspecialized so varying active-grad counts never recompile mid-run."""
    pid = tl.program_id(0)
    tensor = 0
    for level in tl.static_range(_norm_halvings(TABLE_SIZE)):
        probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
        tensor = tl.where(tl.load(index_table + probe) <= pid, probe, tensor)
    first_prog = tl.load(index_table + tensor)
    n_elements = tl.load(index_table + num_tensors + tensor)
    elem_off = tl.load(index_table + 2 * num_tensors + tensor)
    if ALIGNED:
        n_elements = tl.multiple_of(n_elements, _NORM_ALIGN_BYTES // base_ptr.dtype.element_ty.itemsize)
        elem_off = tl.multiple_of(elem_off, _NORM_ALIGN_BYTES // base_ptr.dtype.element_ty.itemsize)
    first_block = (pid - first_prog) * BLOCKS_PER_PROGRAM
    end_block = tl.minimum(first_block + BLOCKS_PER_PROGRAM, tl.cdiv(n_elements, BLOCK_SIZE))
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for block in range(first_block, end_block):
        offsets = block.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        vals = tl.load(base_ptr + elem_off + offsets, mask=mask, other=0.0).to(tl.float32)
        acc = tl.fma(vals, vals, acc)
    tl.store(out_partials + pid, tl.sum(acc, axis=0))


def _stage_norm_index_table(
    tensors: list[torch.Tensor], device: torch.device
) -> tuple[torch.Tensor, int]:
    """Pack ``(first_program, numel, elem_offset)`` into pinned memory and copy asynchronously to ``device``."""
    count = len(tensors)
    base_ptr = tensors[0].data_ptr()
    elem_size = tensors[0].element_size()
    first_programs = array.array("q")
    numels = array.array("q")
    elem_offs = array.array("q")
    num_programs = 0
    for tensor in tensors:
        n = tensor.numel()
        first_programs.append(num_programs)
        numels.append(n)
        elem_offs.append((tensor.data_ptr() - base_ptr) // elem_size)
        num_programs += (n + _NORM_PER_PROGRAM - 1) // _NORM_PER_PROGRAM

    total_bytes = _NORM_INDEX_ROWS * count * 8
    slot_bytes = _NORM_INDEX_ROWS * _NORM_MAX_TENSORS_PER_LAUNCH * 8
    key = (device, slot_bytes)
    pool = _norm_staging_slots.get(key)
    if pool is None:
        pool = deque()
        _norm_staging_slots[key] = pool

    slot = None
    if pool and pool[0][2].query():
        slot = pool.popleft()
    elif len(pool) < max(1, _NORM_MAX_STAGING_BYTES // slot_bytes):
        host_buf = torch.empty(slot_bytes, dtype=torch.uint8, pin_memory=True)
        slot = (host_buf, memoryview(host_buf.numpy()), torch.cuda.Event())

    if slot is not None:
        host_buf, host_mv, copy_event = slot
        idx_view = host_mv[:total_bytes].cast("q")
        idx_view[0:count] = first_programs
        idx_view[count : 2 * count] = numels
        idx_view[2 * count : 3 * count] = elem_offs
        dev_buf = torch.empty(total_bytes, dtype=torch.uint8, device=device)
        dev_buf.copy_(host_buf[:total_bytes], non_blocking=True)
        copy_event.record(torch.cuda.current_stream(device))
        pool.append(slot)
    else:
        host_buf = torch.empty(total_bytes, dtype=torch.uint8, pin_memory=True)
        idx_view = memoryview(host_buf.numpy()).cast("q")
        idx_view[0:count] = first_programs
        idx_view[count : 2 * count] = numels
        idx_view[2 * count : 3 * count] = elem_offs
        dev_buf = torch.empty(total_bytes, dtype=torch.uint8, device=device)
        dev_buf.copy_(host_buf, non_blocking=True)

    return dev_buf.view(torch.int64), num_programs


def _triton_norm_sq_chunk(tensors: list[torch.Tensor], device: torch.device) -> torch.Tensor:
    align_bytes = _NORM_ALIGN_BYTES.value
    elem_size = tensors[0].element_size()
    vec = align_bytes // elem_size
    aligned = all((t.data_ptr() % align_bytes == 0) and (t.numel() % vec == 0) for t in tensors)
    index_table, num_programs = _stage_norm_index_table(tensors, device)
    partials = torch.empty(num_programs, dtype=torch.float32, device=device)
    _multi_tensor_norm_sq_kernel[(num_programs,)](
        tensors[0],
        index_table,
        partials,
        len(tensors),
        ALIGNED=aligned,
        TABLE_SIZE=_NORM_MAX_TENSORS_PER_LAUNCH,
        BLOCKS_PER_PROGRAM=_NORM_BLOCKS_PER_PROGRAM,
        BLOCK_SIZE=_NORM_BLOCK_SIZE,
        num_warps=_NORM_NUM_WARPS,
    )
    return partials.sum()


def require_l2(norm_type, path: str) -> None:
    """Every distributed clip sums squared L2 shard norms across ranks, so any other norm would come back silently
    wrong."""
    if norm_type != 2:
        raise ValueError(
            f"{path} gradient clipping sums squared L2 norms across shards and supports norm_type=2 only, "
            f"got {norm_type}."
        )


def trainable_clip_params(parameters) -> list[nn.Parameter]:
    """``parameters`` may be a module or a one-shot iterable. Returns empty rather than short-circuit: the distributed
    clips issue collectives, so the caller answers with a zero norm."""
    if hasattr(parameters, "parameters"):
        parameters = parameters.parameters()
    return [p for p in parameters if p.requires_grad]


def is_clipping_enabled(max_norm) -> bool:
    """``max_grad_norm <= 0`` or unset disables clipping (HF's convention), where scaling by ``0 / norm`` would zero
    every gradient. transformers' infinite threshold at ``<= 0`` clips nothing either, so it skips the pass."""
    return bool(max_norm) and 0 < max_norm < math.inf


def local_grad_shards(params) -> list[torch.Tensor]:
    """``_foreach`` ops refuse DTensors and plain tensors together."""
    return [g.to_local() if isinstance(g, DTensor) else g for g in (p.grad for p in params) if g is not None]


def local_grad_norm_sq(shards: list[torch.Tensor], *, device) -> torch.Tensor:
    """This rank's summed squared L2 norms, 0-dim on ``device``, accumulated in fp32 rather than the shard's bf16. An
    empty list returns a zero, since every caller reduces the result across ranks."""
    if not shards:
        return torch.zeros((), device=device, dtype=torch.float32)

    by_group: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = defaultdict(list)
    fallback: list[torch.Tensor] = []
    for shard in shards:
        if shard.device.type == "cuda" and shard.dtype in _NORM_TRITON_DTYPES and shard.is_contiguous() and shard.numel():
            by_group[(shard.device, shard.dtype)].append(shard)
        else:
            fallback.append(shard)

    parts: list[torch.Tensor] = []
    for (group_device, _dtype), group in by_group.items():
        if sum(t.numel() for t in group) < _NORM_MIN_TRITON_NUMEL:
            fallback.extend(group)
            continue
        for start in range(0, len(group), _NORM_MAX_TENSORS_PER_LAUNCH):
            chunk = group[start : start + _NORM_MAX_TENSORS_PER_LAUNCH]
            base_ptr = chunk[0].data_ptr()
            elem_size = chunk[0].element_size()
            aligned = [t for t in chunk if (t.data_ptr() - base_ptr) % elem_size == 0]
            if len(aligned) != len(chunk):
                fallback.extend(t for t in chunk if (t.data_ptr() - base_ptr) % elem_size != 0)
            if aligned:
                parts.append(_triton_norm_sq_chunk(aligned, group_device).to(device))

    if fallback:
        norms = torch._foreach_norm(fallback, dtype=torch.float32)
        parts.append(torch.linalg.vector_norm(torch.stack(norms)).pow(2).to(device))

    if not parts:
        return torch.zeros((), device=device, dtype=torch.float32)
    total = parts[0]
    for part in parts[1:]:
        total = total + part
    return total


def clip_coefficient(max_norm: float | torch.Tensor, total_norm: torch.Tensor) -> torch.Tensor:
    """``min(1, max_norm / total_norm)``, device-resident. ``nan_to_num`` before the clamp leaves gradients untouched
    on a NaN norm; the epsilon guards an all-zero step, as torch's own clip does."""
    return torch.nan_to_num(max_norm / (total_norm + 1e-6), nan=1.0).clamp(max=1.0)


def scale_shards_to_max_norm_(
    shards: list[torch.Tensor], max_norm: float | torch.Tensor, total_norm: torch.Tensor
) -> None:
    """Scale unconditionally, so no path pays a host sync to decide whether to clip; ``max_norm`` is taken as given for
    the same reason."""
    if shards:
        torch._foreach_mul_(shards, clip_coefficient(max_norm, total_norm))


def _active_deferred_expert_grad_scale(trainer) -> float | None:
    """The pending ``1 / dp_size`` factor deferred onto the optimizer for this step's expert gradients, or ``None``
    when expert gradients were scaled in place."""
    pending = getattr(trainer, "_deferred_expert_grad_scale", None)
    if pending is None:
        return None
    state, step, optimizer, scale = pending
    if getattr(trainer, "state", None) is not state or state.global_step != step:
        return None
    has_deferred = getattr(optimizer, "has_deferred_param_grad_scale", None)
    if has_deferred is None or not has_deferred():
        return None
    return scale


def _same_rank_group(a: dist.ProcessGroup | None, b: dist.ProcessGroup | None) -> bool:
    """Whether ``a`` and ``b`` reduce over the exact same global rank list (identical object, or two real
    ``ProcessGroup``s spanning the same ranks, such as FSDP's world mesh and single-group EP's split group)."""
    if a is b:
        return True
    if a is None or b is None:
        return False
    if isinstance(a, dist.ProcessGroup) and isinstance(b, dist.ProcessGroup):
        return dist.get_process_group_ranks(a) == dist.get_process_group_ranks(b)
    return False


def pp_clip_grad_norm(parameters, max_norm, norm_type=2) -> torch.Tensor:
    """For a stage whose every parameter is a DTensor, each sharded across exactly one stage's DP group, so the world
    sum of local squared norms is the global one."""
    require_l2(norm_type, "Pipeline-parallel")
    shards = local_grad_shards(trainable_clip_params(parameters))
    local = local_grad_norm_sq(shards, device=current_device())
    dist.all_reduce(local, op=dist.ReduceOp.SUM)
    total_norm = local.sqrt()
    if is_clipping_enabled(max_norm):
        scale_shards_to_max_norm_(shards, max_norm, total_norm)
    return total_norm


class GradientClippingMixin:
    def _install_ep_clip(self) -> None:
        """A model without EP layers here skipped EP patching and its experts would drift apart silently, so it raises
        at install, as does a missing EP config."""
        if not self._ep_layers():
            raise RuntimeError(
                "EP gradient clipping is being installed on a model with no EP-patched layers, so expert "
                "gradient synchronization will not work and experts on different ranks would silently "
                "diverge. Load the model with EP patching (via load_distributed_model), or drop "
                "expert_parallel_size for a dense model."
            )
        require_ep_config(self._ep_config)

        def sync(params: list) -> None:
            # Before the norm, so the clip runs on fully-synced grads and matches on every rank.
            self._allow_deferred_expert_scale = True
            try:
                self._run_deferred_grad_sweep()
            finally:
                self._allow_deferred_expert_scale = False
            # EP+TP: TP-average replicated grads first, else norms / the shared expert drift across the TP axis.
            if self.parallelism_config.is_tp_mode:
                self._sync_tp_replicated_grads(self._non_expert_params(params))

        self.accelerator.clip_grad_norm_ = self._global_norm_clip("Expert-parallel", sync, defer_to_optimizer=True)

    def _install_tp_clip(self) -> None:
        """TP mixes DTensor params with plain replicated ones, which accelerate's ``torch._foreach_norm`` refuses
        together. Replicated grads are TP-averaged first, else the weights and the norm diverge across the TP group."""
        self.accelerator.clip_grad_norm_ = self._global_norm_clip(
            "Tensor-parallel", self._sync_tp_replicated_grads, defer_to_optimizer=False
        )

    def _install_qlora_clip(self) -> None:
        """Run the QLoRA DP average, a post-backward sweep, ahead of the norm, so every rank clips by the
        same coefficient instead of its own local one."""
        base_clip = self.accelerator.clip_grad_norm_

        def qlora_clip_grad_norm_(parameters, max_norm, norm_type=2):
            self._sync_qlora_grads()
            return base_clip(parameters, max_norm, norm_type)

        self.accelerator.clip_grad_norm_ = qlora_clip_grad_norm_

    def _global_norm_clip(self, path: str, sync: Callable[[list], None], *, defer_to_optimizer: bool):
        """A ``clip_grad_norm_`` that runs ``sync``, then clips to the global L2 norm; with ``defer_to_optimizer`` the
        coefficient goes to :meth:`_grad_scale_deferring_optimizer` instead of a pass over the grads."""

        def clip_grad_norm_(parameters, max_norm, norm_type=2) -> torch.Tensor:
            require_l2(norm_type, path)
            params = trainable_clip_params(parameters)
            # Structural, never grad-presence: the sync and the norm issue collectives.
            if not params:
                return torch.tensor(0.0, device=current_device())
            sync(params)
            global_norm = self._compute_global_grad_norm(params)
            # Device-resident: reading the norm back stalls the launch queue.
            if not is_clipping_enabled(max_norm):
                return global_norm
            deferred = self._grad_scale_deferring_optimizer(params) if defer_to_optimizer else None
            if deferred is not None:
                deferred.defer_grad_scale(clip_coefficient(float(max_norm), global_norm))
            else:
                scale_shards_to_max_norm_(local_grad_shards(params), float(max_norm), global_norm)
            return global_norm

        return clip_grad_norm_

    def _grad_scale_deferring_optimizer(self, params: list):
        """Only an optimizer exposing ``defer_grad_scale`` (AdamWBF16) whose parameters with gradients are exactly the
        clipped ones qualifies; any other set would leave a clipped parameter unclipped or scale one the clip did not
        select."""
        optimizer = getattr(self, "optimizer", None)
        optimizer = getattr(optimizer, "optimizer", optimizer)  # accelerate's AcceleratedOptimizer wrapper
        if optimizer is None or not hasattr(optimizer, "defer_grad_scale"):
            return None
        clipped = {id(p) for p in params if p.grad is not None}
        stepped = {id(p) for group in optimizer.param_groups for p in group["params"] if p.grad is not None}
        return optimizer if clipped == stepped else None

    def _compute_global_grad_norm(self, params: list[nn.Parameter]) -> torch.Tensor:
        """COLLECTIVE. Each bucket reduces over the group that tiles its shards once. Every reduce is gated on config,
        never on which grads exist; under PP each is stage-scoped and the chain sum adds the disjoint stages."""
        device = current_device()
        norm_sq = {
            name: local_grad_norm_sq(shards, device=device)
            for name, shards in self._bucket_grad_shards(params).items()
        }
        total_norm_sq = norm_sq["other"]
        # The EP config holds the expert groups; a dense TP run has none and no expert bucket.
        ep_cfg = self._ep_config
        expert_norm_sq = norm_sq["expert"] if ep_cfg is not None else None
        if expert_norm_sq is not None and (deferred_scale := _active_deferred_expert_grad_scale(self)) is not None:
            expert_norm_sq = expert_norm_sq * (deferred_scale * deferred_scale)
        if ep_cfg is not None and ep_cfg.expert_tp_size > 1 and ep_cfg.expert_tp_group is not None:
            dist.all_reduce(expert_norm_sq, op=dist.ReduceOp.SUM, group=ep_cfg.expert_tp_group)

        expert_reduced = False
        if self._device_mesh is not None:
            total_norm_sq = total_norm_sq + self._reduce_shard_norm_buckets(
                norm_sq["tp1d"], norm_sq["tp2d"], norm_sq["dp"]
            )
        elif self._fsdp_wrapped:
            # Off the first non-expert DTensor *parameter*, which exists in identical order on every rank
            # (unlike the first non-None grad); without one, the stage group, never a cross-stage reduce.
            expert_ids = self._get_sharded_expert_param_ids()
            sharded = next(
                (
                    p
                    for p in self._top_level_model().parameters()
                    if id(p) not in expert_ids and isinstance(p, DTensor)
                ),
                None,
            )
            group = self._pp_stage_group if sharded is None else self._fsdp_shard_group(sharded.device_mesh)
            if (
                ep_cfg is not None
                and ep_cfg.dispatch_ep_group is not None
                and _same_rank_group(group, ep_cfg.dispatch_ep_group)
            ):
                packed = torch.stack((norm_sq["fsdp_full"], expert_norm_sq))
                dist.all_reduce(packed, op=dist.ReduceOp.SUM, group=group)
                total_norm_sq = total_norm_sq + packed[0] + packed[1]
                expert_reduced = True
            else:
                dist.all_reduce(norm_sq["fsdp_full"], op=dist.ReduceOp.SUM, group=group)
                total_norm_sq = total_norm_sq + norm_sq["fsdp_full"]

        if ep_cfg is not None and not expert_reduced:
            if ep_cfg.dispatch_ep_group is not None:
                dist.all_reduce(expert_norm_sq, op=dist.ReduceOp.SUM, group=ep_cfg.dispatch_ep_group)
            total_norm_sq = total_norm_sq + expert_norm_sq

        if self._pp_chain_group is not None:
            dist.all_reduce(total_norm_sq, op=dist.ReduceOp.SUM, group=self._pp_chain_group)
        return total_norm_sq.sqrt()

    def _bucket_grad_shards(self, params: list[nn.Parameter]) -> dict[str, list[torch.Tensor]]:
        """Every bucket is declared so an empty one still joins its reduce: ``expert`` (EP/ETP-distributed shards),
        ``fsdp_full`` (EP-only / EP+CP FSDP2, no device mesh), the TP buckets, ``other`` (replicated)."""
        expert_ids = self._get_sharded_expert_param_ids()
        # Plain tensors the TP plan sharded by hand (GptOss sinks): disjoint slices, not replicas.
        tp_sharded_plain_ids = self._tp_sharded_plain_param_ids()
        shards: dict[str, list[torch.Tensor]] = {
            name: [] for name in ("expert", "fsdp_full", "tp1d", "tp2d", "dp", "other")
        }
        for param in params:
            grad = param.grad
            if grad is None:
                continue
            is_dtensor = isinstance(grad, DTensor)
            tp_disjoint = id(param) in tp_sharded_plain_ids
            if id(param) in expert_ids:
                bucket = "expert"
            elif is_dtensor and self._device_mesh is None:
                bucket = "fsdp_full"
            elif is_dtensor or tp_disjoint:
                bucket = self._sharded_grad_bucket(grad, tp_disjoint)
            else:
                bucket = "other"
            shards[bucket].append(grad._local_tensor if is_dtensor else grad)
        return shards

    @staticmethod
    def _sharded_grad_bucket(grad: torch.Tensor, tp_disjoint: bool) -> str:
        """``"tp1d"`` (1D ``tp`` mesh, or a plain TP-disjoint slice under pure TP), ``"tp2d"`` (2D ``(dp, tp)`` mesh,
        or a hand-sliced sink FSDP-sharded over ``dp``), ``"dp"`` (a 1D ``dp`` shard replicated across TP);
        ``tp_disjoint`` separates the last two."""
        dims = mesh_dim_names(getattr(grad, "device_mesh", None))
        if MeshDim.TP in dims:
            return "tp2d" if len(dims) > 1 else "tp1d"
        if tp_disjoint:
            return "tp2d" if dims else "tp1d"
        return "dp"

    def _reduce_shard_norm_buckets(
        self, tp1d_sq: torch.Tensor, tp2d_sq: torch.Tensor, dp_sq: torch.Tensor
    ) -> torch.Tensor:
        """COLLECTIVE. Each bucket summed over the ranks that tile it, and their total: ``tp1d`` over TP, ``dp`` over
        DP, ``tp2d`` over the ``(dp, tp)`` plane, which is the pipeline stage since other stages hold other layers."""
        if (group := tp_group(self._device_mesh)) is not None:
            dist.all_reduce(tp1d_sq, op=dist.ReduceOp.SUM, group=group)
        if (group := dp_group(self._device_mesh)) is not None:
            dist.all_reduce(tp2d_sq, op=dist.ReduceOp.SUM, group=self._pp_stage_group)
            dist.all_reduce(dp_sq, op=dist.ReduceOp.SUM, group=group)
        return tp1d_sq + tp2d_sq + dp_sq

    @staticmethod
    def _fsdp_shard_group(mesh) -> dist.ProcessGroup:
        """The DP group of a 1D full-shard mesh, the ``dp_shard`` sub-group of a 2D HSDP mesh. Any other shape raises
        rather than fall back to the world group, which under PP spans every stage."""
        if mesh.ndim == 1:
            return mesh.get_group()
        dim_names = mesh_dim_names(mesh)
        if MeshDim.DP_SHARD in dim_names:
            return mesh[MeshDim.DP_SHARD].get_group()
        raise RuntimeError(
            f"Cannot pick an FSDP shard group from a {mesh.ndim}D mesh with dims {dim_names}: "
            f"expected a 1D full-shard mesh or a 2D HSDP mesh carrying {MeshDim.DP_SHARD!r}."
        )

    def _has_mixed_mesh_grads(self, model) -> bool:
        """Always ``False``: HF would send mixed DTensor/plain gradients to its own per-mesh norm, bypassing the
        EP/TP/QLoRA clips that carry the global norm and the grad sweeps."""
        return False
