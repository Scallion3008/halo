"""AdamW with bf16 master weights and moments (6 B/param), stochastically rounded so a sub-ULP ``lr*step`` update
and the non-negative second moment stay unbiased. The fused step bumps ``_version`` itself, as its Triton stores are
invisible to ATen and the low-precision weight cache keys on the counter."""

import array
import functools
import logging
import math
from collections import defaultdict, deque
from collections.abc import Iterable, Sequence
from typing import Any, NamedTuple

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.distributed.tensor import DTensor

from halo.optimizers.param_groups import decay_groups
from halo.optimizers.step_skip import DeviceStepSkipMixin, write_unless_skipped
from halo.optimizers.stochastic_rounding import (
    _MASK64,
    _SR_SEED_MASK,
    SR_BLOCK_SIZE,
    require_param_names,
    sr_param_index,
    sr_round_to_bf16,
    sr_seed_from_mix,  # noqa: F401
    sr_seed_pair,
    sr_step_mix,
    stochastic_round_to_bf16,
)
from halo.runtime.dtensor import to_local
from halo.runtime.ranks import is_global_main_process

_get_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_adam_kernel_cache: dict[tuple, tuple] = {}
_INT32_MAX = 0x7FFFFFFF


def _cuda_stream_ptr(device: torch.device, dev_idx: int) -> int:
    if _get_raw_stream is not None:
        return _get_raw_stream(dev_idx)
    return torch.cuda.current_stream(device).cuda_stream


def _lookup_compiled(kernel, dev_idx: int, cache: dict[tuple, tuple], key: tuple) -> tuple | None:
    entry = cache.get(key)
    if entry is not None:
        dev_caches = getattr(kernel, "device_caches", None)
        if dev_caches is not None:
            dev_entry = dev_caches.get(dev_idx)
            if dev_entry is not None and dev_entry[0] is entry[0] and dev_entry[0]:
                return entry
    return None


def _store_compiled(kernel, dev_idx: int, cache: dict[tuple, tuple], key: tuple, ck) -> None:
    if hasattr(ck, "run") and hasattr(ck, "function") and hasattr(ck, "packed_metadata"):
        dev_caches = getattr(kernel, "device_caches", None)
        if dev_caches is not None:
            dev_entry = dev_caches.get(dev_idx)
            if dev_entry is not None:
                cache[key] = (dev_entry[0], ck.run, ck.function, ck.packed_metadata)

logger = logging.getLogger(__name__)

# Key of this optimizer's rounding noise; Muon keys its own, so the two never share a stream.
_SR_KEY = 0xB165EED
# One thread per Philox lane of four elements, which beats Triton's default 4 warps on a memory-bound step.
_ADAM_NUM_WARPS = SR_BLOCK_SIZE // 4 // 32
# Rows of the int64 index table (_launch_tables): first program, element count, seed, each role's element offset.
_ROW_FIRST_PROGRAM = tl.constexpr(0)
_ROW_NUMEL = tl.constexpr(1)
_ROW_SEED = tl.constexpr(2)
_ROW_P = tl.constexpr(3)
_ROW_GRAD = tl.constexpr(4)
_ROW_EA = tl.constexpr(5)
_ROW_EASQ = tl.constexpr(6)
_ROLE_ROWS = tuple(row.value for row in (_ROW_P, _ROW_GRAD, _ROW_EA, _ROW_EASQ))
_INDEX_ROWS = _ROW_EASQ.value + 1
# Rows of the fp32 scalar table, in _FusedUpdate.hparams order.
_ROW_BETA1 = tl.constexpr(0)
_ROW_BETA2 = tl.constexpr(1)
_ROW_STEP_SIZE = tl.constexpr(2)
_ROW_BC2_SQRT = tl.constexpr(3)
_ROW_EPS = tl.constexpr(4)
_ROW_WD_FACTOR = tl.constexpr(5)
# 1 - beta from the float64 betas, as the eager step and the bias corrections take it: 1 minus the fp32-rounded beta
# is off by that rounding over 1 - beta (1.3e-5 relative at beta2 0.999), which the bias correction does not cancel.
_ROW_ONE_MINUS_BETA1 = tl.constexpr(6)
_ROW_ONE_MINUS_BETA2 = tl.constexpr(7)
_HPARAM_ROWS = _ROW_ONE_MINUS_BETA2.value + 1
# Each program binary-searches its launch's first-program row, one probe per halving: 8 probes at this cap.
_MAX_TENSORS_PER_LAUNCH = 256
# H100/H200, B200 and B300, where the multi-tensor launch is measured. On H200 one tensor per launch spends ~100 us of
# host time per tensor, about as long as the GPU takes to step gpt-oss-20b's EP2 shard. Elsewhere each launch steps
# one tensor at TABLE_SIZE 1, which compiles to a lone tensor's per-element code.
_MULTI_TENSOR_LAUNCH_CAPABILITIES = frozenset({(9, 0), (10, 0), (10, 3)})
# A program's lookup and table reads run once for all its blocks (the two 1 - beta reads run per block), so a block
# costs about what a lone launch's program does; more would leave a launch of small tensors too few programs to fill
# the GPU.
_BLOCKS_PER_PROGRAM = 16
_PER_PROGRAM = SR_BLOCK_SIZE * _BLOCKS_PER_PROGRAM
# 64K registers over 2,048 threads, a lone tensor's launch's count. Uncapped on B200/B300, the per-tensor scalars a
# program holds across its blocks take 48, and an SM fits 5 programs instead of 8.
_ADAM_MAX_REGISTERS = 32
# On H100/H200 the cap of 32 spills: at 48 the step over gpt-oss-20b's EP2 shard runs at 4.1 TB/s against 3.6.
_ADAM_MAX_REGISTERS_BY_CAPABILITY = {(9, 0): 48}
# Triton's launcher specializes an integer argument as divisible when it is a multiple of this, and a pointer
# argument when its address is.
_DIVISIBILITY = tl.constexpr(16)
_DIVISIBILITY_MASK = _DIVISIBILITY.value - 1
_DIVISIBILITY_FLAGS = ("NUMEL_DIVISIBLE", "P_ALIGNED", "GRAD_ALIGNED", "EA_ALIGNED", "EASQ_ALIGNED")
# Upper bound on pooled pinned staging memory per optimizer instance; bursts past it stay async via one-shot buffers.
_MAX_STAGING_BYTES = 2 * 1024 * 1024


@triton.constexpr_function
def _halvings(size: int) -> int:
    return size.bit_length() - 1


@triton.jit
def _program_blocks(
    index_table,
    num_tensors,
    NUMEL_DIVISIBLE: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """The tensor slot this program steps, its element count and the range ``[first, end)`` of its blocks. The slot is
    binary-searched in the sorted first-program row; a probe past ``num_tensors`` reads the last tensor's entry."""
    pid = tl.program_id(0)
    tensor = 0
    for level in tl.static_range(_halvings(TABLE_SIZE)):
        probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
        tensor = tl.where(tl.load(index_table + probe) <= pid, probe, tensor)
    n_elements = tl.load(index_table + _ROW_NUMEL * num_tensors + tensor)
    # Hinted on the load, as Triton drops a hint applied to the value this call returns.
    if NUMEL_DIVISIBLE:
        n_elements = tl.multiple_of(n_elements, _DIVISIBILITY)
    first = (pid - tl.load(index_table + tensor)) * BLOCKS_PER_PROGRAM
    return tensor, n_elements, first, tl.minimum(first + BLOCKS_PER_PROGRAM, tl.cdiv(n_elements, BLOCK_SIZE))


@triton.jit(do_not_specialize=["num_tensors"])
def _adam_bf16_sr_kernel(
    p_base,
    grad_base,
    ea_base,
    easq_base,
    index_table,
    hparam_table,
    num_tensors,
    grad_scale_ptr,
    skip_ptr,
    HAS_GRAD_SCALE: tl.constexpr,
    HAS_SKIP: tl.constexpr,
    NUMEL_DIVISIBLE: tl.constexpr,
    P_ALIGNED: tl.constexpr,
    GRAD_ALIGNED: tl.constexpr,
    EA_ALIGNED: tl.constexpr,
    EASQ_ALIGNED: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused Adam step for a group of bf16 params: reads bf16, computes fp32, stochastically rounds the writes.
    A block's index within its tensor keys the noise exactly as a launch over that tensor alone would. The clip scale
    applies as CUDA's ``grad.mul_(scale)`` computes it, scale and product rounded to the gradient's dtype. The
    divisibility flags restore what the table loads hide from the compiler: the per-element code, each element's FMA
    association included, depends on them, so a tensor matches its lone launch bit for bit only under its own flags.
    ``num_tensors`` is unspecialized, so how many tensors a launch steps selects no variant."""
    # One Philox call per lane of four elements: 4 x 32 bits give each element two 16-bit draws (high half for the
    # second moment, low half for the weight). A call per element would make the Philox rounds the bound over memory.
    QUARTER: tl.constexpr = BLOCK_SIZE // 4
    tensor, n_elements, first_block, end_block = _program_blocks(
        index_table, num_tensors, NUMEL_DIVISIBLE, TABLE_SIZE, BLOCKS_PER_PROGRAM, BLOCK_SIZE
    )
    if HAS_SKIP:
        end_block = tl.where(tl.load(skip_ptr), first_block, end_block)
    seed = tl.load(index_table + _ROW_SEED * num_tensors + tensor)
    p_off = tl.load(index_table + _ROW_P * num_tensors + tensor)
    grad_off = tl.load(index_table + _ROW_GRAD * num_tensors + tensor)
    ea_off = tl.load(index_table + _ROW_EA * num_tensors + tensor)
    easq_off = tl.load(index_table + _ROW_EASQ * num_tensors + tensor)
    beta1 = tl.load(hparam_table + _ROW_BETA1 * num_tensors + tensor)
    beta2 = tl.load(hparam_table + _ROW_BETA2 * num_tensors + tensor)
    step_size = tl.load(hparam_table + _ROW_STEP_SIZE * num_tensors + tensor)
    bc2_sqrt = tl.load(hparam_table + _ROW_BC2_SQRT * num_tensors + tensor)
    eps = tl.load(hparam_table + _ROW_EPS * num_tensors + tensor)
    wd_factor = tl.load(hparam_table + _ROW_WD_FACTOR * num_tensors + tensor)
    if P_ALIGNED:
        p_off = tl.multiple_of(p_off, _DIVISIBILITY // p_base.dtype.element_ty.itemsize)
    if GRAD_ALIGNED:
        grad_off = tl.multiple_of(grad_off, _DIVISIBILITY // grad_base.dtype.element_ty.itemsize)
    if EA_ALIGNED:
        ea_off = tl.multiple_of(ea_off, _DIVISIBILITY // ea_base.dtype.element_ty.itemsize)
    if EASQ_ALIGNED:
        easq_off = tl.multiple_of(easq_off, _DIVISIBILITY // easq_base.dtype.element_ty.itemsize)

    for block in range(first_block, end_block):
        lane = tl.arange(0, QUARTER)
        offsets = block * BLOCK_SIZE + (lane[:, None] * 4 + tl.arange(0, 4)[None, :])
        mask = offsets < n_elements

        p = tl.load(p_base + p_off + offsets, mask=mask).to(tl.float32)
        grad_raw = tl.load(grad_base + grad_off + offsets, mask=mask)
        grad = grad_raw.to(tl.float32)
        if HAS_GRAD_SCALE:
            scale = tl.load(grad_scale_ptr).to(grad_raw.dtype).to(tl.float32)
            grad = (grad * scale).to(grad_raw.dtype).to(tl.float32)
        ea = tl.load(ea_base + ea_off + offsets, mask=mask).to(tl.float32)
        easq = tl.load(easq_base + easq_off + offsets, mask=mask).to(tl.float32)

        # Read here: hoisted, they change sm_100/sm_103's f32x2 pairing against the per-parameter kernel.
        one_minus_beta1 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA1 * num_tensors + tensor)
        one_minus_beta2 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA2 * num_tensors + tensor)
        ea = tl.fma(one_minus_beta1, grad, beta1 * ea)
        easq = tl.fma(one_minus_beta2 * grad, grad, beta2 * easq)

        # exp_avg is a signed ~zero-mean EMA, so nearest rounding is already unbiased.
        tl.store(ea_base + ea_off + offsets, ea.to(tl.bfloat16), mask=mask)

        r0, r1, r2, r3 = tl.randint4x(seed, block * QUARTER + lane)
        bits = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (QUARTER, 4)).to(tl.uint32, bitcast=True)
        easq_noise = (bits >> 16).to(tl.int32)
        rand_noise = (bits & 0xFFFF).to(tl.int32)

        # Near the bf16 underflow floor nearest rounding biases this accumulator, and the step, by tens of percent.
        tl.store(easq_base + easq_off + offsets, sr_round_to_bf16(easq, easq_noise), mask=mask)

        # The weight update reads the un-rounded second moment.
        p = p * wd_factor
        denom = tl.math.sqrt(easq) / bc2_sqrt + eps
        p = p - step_size * ea / denom
        tl.store(p_base + p_off + offsets, sr_round_to_bf16(p, rand_noise), mask=mask)


_ADAM_KERNEL = _adam_bf16_sr_kernel


class _FusedUpdate(NamedTuple):
    param: Tensor
    tensors: tuple[Tensor, Tensor, Tensor, Tensor]  # local p, grad, exp_avg, exp_avg_sq
    hparams: tuple[float, float, float, float, float, float, float, float]  # _ROW_BETA1 .. _ROW_ONE_MINUS_BETA2
    seed: int
    divisible: tuple[bool, bool, bool, bool, bool]  # _divisibility(tensors)

    @property
    def group_key(self) -> tuple:
        """A launch specializes on each role's dtype and device and on the divisibility flags."""
        return (*((tensor.device, tensor.dtype) for tensor in self.tensors), self.divisible)


class _ParamMeta:
    """Cached per-parameter static metadata (holds no tensor references so cleared state frees immediately)."""

    __slots__ = (
        "name",
        "param_index",
        "p_ptr",
        "ea_ptr",
        "easq_ptr",
        "numel",
        "num_programs",
        "dev_idx",
        "device",
        "dtype",
        "ea_dtype",
        "easq_dtype",
        "p_ea_easq_valid",
        "div_grad_aligned",
        "div_grad_unaligned",
        "key_grad_aligned",
        "key_grad_unaligned",
    )

    def __init__(
        self,
        name: str,
        param_index: int,
        p_ptr: int,
        ea_ptr: int,
        easq_ptr: int,
        numel: int,
        num_programs: int,
        dev_idx: int,
        device: torch.device,
        dtype: torch.dtype,
        ea_dtype: torch.dtype,
        easq_dtype: torch.dtype,
        p_ea_easq_valid: bool,
        div_grad_aligned: tuple[bool, bool, bool, bool, bool],
        div_grad_unaligned: tuple[bool, bool, bool, bool, bool],
        key_grad_aligned: tuple,
        key_grad_unaligned: tuple,
    ):
        self.name = name
        self.param_index = param_index
        self.p_ptr = p_ptr
        self.ea_ptr = ea_ptr
        self.easq_ptr = easq_ptr
        self.numel = numel
        self.num_programs = num_programs
        self.dev_idx = dev_idx
        self.device = device
        self.dtype = dtype
        self.ea_dtype = ea_dtype
        self.easq_dtype = easq_dtype
        self.p_ea_easq_valid = p_ea_easq_valid
        self.div_grad_aligned = div_grad_aligned
        self.div_grad_unaligned = div_grad_unaligned
        self.key_grad_aligned = key_grad_aligned
        self.key_grad_unaligned = key_grad_unaligned


class _StagingSlot:
    """One reusable pinned host staging buffer gated by the CUDA event of its last H2D copy."""

    __slots__ = ("host_buf", "host_mv", "copy_event")

    def __init__(self, size_bytes: int):
        self.host_buf = torch.empty(size_bytes, dtype=torch.uint8, pin_memory=True)
        self.host_mv = memoryview(self.host_buf.numpy())
        self.copy_event = torch.cuda.Event()


def _packed_table_layout(num_tensors: int) -> tuple[int, int, int]:
    """Byte offsets ``(index_bytes, hparam_offset, total_bytes)`` for one packed 16-byte-aligned staging buffer."""
    index_bytes = _INDEX_ROWS * num_tensors * 8
    hparam_offset = (index_bytes + _DIVISIBILITY_MASK) & ~_DIVISIBILITY_MASK
    total_bytes = hparam_offset + _HPARAM_ROWS * num_tensors * 4
    return index_bytes, hparam_offset, total_bytes


def _build_param_meta(
    name: str,
    local_p: Tensor,
    local_ea: Tensor,
    local_easq: Tensor,
    p_ptr: int,
    ea_ptr: int,
    easq_ptr: int,
    numel: int,
    dev_idx: int,
) -> _ParamMeta:
    numel_div = (numel & _DIVISIBILITY_MASK) == 0
    p_aligned = (p_ptr & _DIVISIBILITY_MASK) == 0
    ea_aligned = (ea_ptr & _DIVISIBILITY_MASK) == 0
    easq_aligned = (easq_ptr & _DIVISIBILITY_MASK) == 0
    div_aligned = (numel_div, p_aligned, True, ea_aligned, easq_aligned)
    div_unaligned = (numel_div, p_aligned, False, ea_aligned, easq_aligned)
    p_key = (local_p.device, local_p.dtype)
    ea_key = (local_ea.device, local_ea.dtype)
    easq_key = (local_easq.device, local_easq.dtype)
    p_ea_easq_valid = (
        local_p.is_contiguous()
        and local_ea.is_contiguous()
        and local_easq.is_contiguous()
        and local_ea.numel() == numel
        and local_easq.numel() == numel
    )
    return _ParamMeta(
        name=name,
        param_index=sr_param_index(name),
        p_ptr=p_ptr,
        ea_ptr=ea_ptr,
        easq_ptr=easq_ptr,
        numel=numel,
        num_programs=(numel + _PER_PROGRAM - 1) // _PER_PROGRAM,
        dev_idx=dev_idx,
        device=local_p.device,
        dtype=local_p.dtype,
        ea_dtype=local_ea.dtype,
        easq_dtype=local_easq.dtype,
        p_ea_easq_valid=p_ea_easq_valid,
        div_grad_aligned=div_aligned,
        div_grad_unaligned=div_unaligned,
        key_grad_aligned=(p_key, p_key, ea_key, easq_key, div_aligned),
        key_grad_unaligned=(p_key, p_key, ea_key, easq_key, div_unaligned),
    )


def _step_hparams(group: dict, step: int) -> tuple[float, float, float, float, float, float]:
    """In ``_ROW_BETA1 .. _ROW_WD_FACTOR`` order."""
    beta1, beta2 = group["betas"]
    lr = group["lr"]
    step_size = lr / (1.0 - beta1**step)
    bc2_sqrt = math.sqrt(1.0 - beta2**step)
    return beta1, beta2, step_size, bc2_sqrt, group["eps"], 1.0 - lr * group["weight_decay"]


def _flagged_fp32_operands(
    skip: Tensor, dtype: torch.dtype, beta1: float, beta2: float, wd_factor: float, eps: float
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """0-dim operands that let the skip flag ride the update's own ops: a -0.0 gradient, the moment decays, the weight
    decay factor and ``eps``. Unset, each holds its float's value, so the step writes the same bits. Set, the factors
    are one and ``eps`` is infinite: the moments keep their values and the weight update is a signed zero, which keeps
    every weight except a -0.0 one beside a negative (or -0.0) ``exp_avg``, which turns +0.0."""
    factors = tuple(
        torch.full((), value, dtype=dtype, device=skip.device).masked_fill_(skip, identity)
        for value, identity in ((beta1, 1.0), (beta2, 1.0), (wd_factor, 1.0), (eps, math.inf))
    )
    return torch.full((), -0.0, dtype=torch.float32, device=skip.device), *factors


def _divisibility(tensors: Sequence[Tensor]) -> tuple[bool, bool, bool, bool, bool]:
    """What Triton would mark divisible in a launch over ``tensors`` alone: the element count, each tensor's start."""
    divisor = _DIVISIBILITY.value
    return (tensors[0].numel() % divisor == 0, *(tensor.data_ptr() % divisor == 0 for tensor in tensors))


def _specialization(divisible: Iterable[tuple[bool, ...]]) -> dict[str, bool]:
    """The flags must agree, as flags other than a tensor's own compile other per-element code for it."""
    it = iter(divisible)
    first = next(it, None)
    if first is None:
        raise ValueError("a fused AdamWBF16 launch takes one specialization, got []")
    for flags in it:
        if flags is not first and flags != first:
            distinct = {first, flags, *it}
            raise ValueError(f"a fused AdamWBF16 launch takes one specialization, got {sorted(distinct)}")
    return dict(zip(_DIVISIBILITY_FLAGS, first, strict=True))


def _fused_update(p: Tensor, name: str, state: dict, group: dict) -> _FusedUpdate:
    tensors = (to_local(p), to_local(p.grad), to_local(state["exp_avg"]), to_local(state["exp_avg_sq"]))
    step = state["step"]
    # The kernel derives both noise streams from the first seed.
    seed = sr_seed_pair(_SR_KEY, step, sr_param_index(name))[0]
    beta1, beta2 = group["betas"]
    hparams = (*_step_hparams(group, step), 1.0 - beta1, 1.0 - beta2)
    return _FusedUpdate(p, tensors, hparams, seed, _divisibility(tensors))


def _fill_packed_tables(updates: Sequence[_FusedUpdate], host_mv: memoryview) -> int:
    """Pack the int64 index table and 16-byte-aligned fp32 scalar table into ``host_mv`` and return the program count.
    An empty update owns no program."""
    count = len(updates)
    first_tensors = updates[0].tensors
    base_p, base_g, base_ea, base_easq = (tensor.data_ptr() for tensor in first_tensors)
    size_p, size_g, size_ea, size_easq = (tensor.element_size() for tensor in first_tensors)

    first_programs = array.array("q")
    numels = array.array("q")
    seeds = array.array("q")
    p_offs = array.array("q")
    g_offs = array.array("q")
    ea_offs = array.array("q")
    easq_offs = array.array("q")
    num_programs = 0

    for update in updates:
        tp, tg, tea, teasq = update.tensors
        n = tp.numel()
        first_programs.append(num_programs)
        numels.append(n)
        seeds.append(update.seed)

        bp = tp.data_ptr() - base_p
        bg = tg.data_ptr() - base_g
        bea = tea.data_ptr() - base_ea
        beasq = teasq.data_ptr() - base_easq
        if (
            not tp.is_contiguous()
            or bp % size_p
            or tg.numel() != n
            or not tg.is_contiguous()
            or bg % size_g
            or tea.numel() != n
            or not tea.is_contiguous()
            or bea % size_ea
            or teasq.numel() != n
            or not teasq.is_contiguous()
            or beasq % size_easq
        ):
            for tensor, base, size in zip(
                update.tensors, (base_p, base_g, base_ea, base_easq), (size_p, size_g, size_ea, size_easq), strict=True
            ):
                byte_offset = tensor.data_ptr() - base
                if tensor.numel() != n or not tensor.is_contiguous() or byte_offset % size:
                    raise ValueError(
                        f"AdamWBF16 steps contiguous, element-aligned local shards: got a {tuple(tensor.shape)} "
                        f"tensor with strides {tensor.stride()} at byte offset {byte_offset} beside a "
                        f"{n}-element parameter"
                    )
        p_offs.append(bp // size_p)
        g_offs.append(bg // size_g)
        ea_offs.append(bea // size_ea)
        easq_offs.append(beasq // size_easq)
        num_programs += (n + _PER_PROGRAM - 1) // _PER_PROGRAM

    index_bytes, hparam_offset, total_bytes = _packed_table_layout(count)
    idx_view = host_mv[:index_bytes].cast("q")
    idx_view[0:count] = first_programs
    idx_view[count : 2 * count] = numels
    idx_view[2 * count : 3 * count] = seeds
    idx_view[3 * count : 4 * count] = p_offs
    idx_view[4 * count : 5 * count] = g_offs
    idx_view[5 * count : 6 * count] = ea_offs
    idx_view[6 * count : 7 * count] = easq_offs

    hp_view = host_mv[hparam_offset:total_bytes].cast("f")
    first_hparams = updates[0].hparams
    if all(update.hparams is first_hparams for update in updates):
        for row, value in enumerate(first_hparams):
            hp_view[row * count : (row + 1) * count] = array.array("f", (value,)) * count
    else:
        for row in range(_HPARAM_ROWS):
            hp_view[row * count : (row + 1) * count] = array.array("f", (u.hparams[row] for u in updates))
    return num_programs


def _fill_packed_tables_fast(
    updates: Sequence[_FusedUpdate],
    fast_meta: Sequence[tuple[int, int, int, int, int, int]],
    host_mv: memoryview,
) -> int:
    """Fast packer using pre-validated ``(p_ptr, g_ptr, ea_ptr, easq_ptr, numel, num_programs)`` metadata so
    ``step()`` pays zero redundant ``data_ptr``/``numel``/``is_contiguous`` C-API calls. Falls back to
    :func:`_fill_packed_tables` on any byte-offset misalignment so the exact ValueError is raised."""
    count = len(updates)
    first_tensors = updates[0].tensors
    size_p, size_g, size_ea, size_easq = (tensor.element_size() for tensor in first_tensors)
    base_p, base_g, base_ea, base_easq = fast_meta[0][:4]

    first_programs = array.array("q")
    numels = array.array("q")
    seeds = array.array("q")
    p_offs = array.array("q")
    g_offs = array.array("q")
    ea_offs = array.array("q")
    easq_offs = array.array("q")
    num_programs = 0

    if size_p == 2 and size_g == 2 and size_ea == 2 and size_easq == 2:
        for update, (p_ptr, g_ptr, ea_ptr, easq_ptr, n, n_prog) in zip(updates, fast_meta, strict=True):
            bp = p_ptr - base_p
            bg = g_ptr - base_g
            bea = ea_ptr - base_ea
            beasq = easq_ptr - base_easq
            if (bp | bg | bea | beasq) & 1:
                return _fill_packed_tables(updates, host_mv)
            first_programs.append(num_programs)
            numels.append(n)
            seeds.append(update.seed)
            p_offs.append(bp >> 1)
            g_offs.append(bg >> 1)
            ea_offs.append(bea >> 1)
            easq_offs.append(beasq >> 1)
            num_programs += n_prog
    else:
        for update, (p_ptr, g_ptr, ea_ptr, easq_ptr, n, n_prog) in zip(updates, fast_meta, strict=True):
            bp = p_ptr - base_p
            bg = g_ptr - base_g
            bea = ea_ptr - base_ea
            beasq = easq_ptr - base_easq
            if bp % size_p or bg % size_g or bea % size_ea or beasq % size_easq:
                return _fill_packed_tables(updates, host_mv)
            first_programs.append(num_programs)
            numels.append(n)
            seeds.append(update.seed)
            p_offs.append(bp // size_p)
            g_offs.append(bg // size_g)
            ea_offs.append(bea // size_ea)
            easq_offs.append(beasq // size_easq)
            num_programs += n_prog

    index_bytes, hparam_offset, total_bytes = _packed_table_layout(count)
    idx_view = host_mv[:index_bytes].cast("q")
    idx_view[0:count] = first_programs
    idx_view[count : 2 * count] = numels
    idx_view[2 * count : 3 * count] = seeds
    idx_view[3 * count : 4 * count] = p_offs
    idx_view[4 * count : 5 * count] = g_offs
    idx_view[5 * count : 6 * count] = ea_offs
    idx_view[6 * count : 7 * count] = easq_offs

    hp_view = host_mv[hparam_offset:total_bytes].cast("f")
    first_hparams = updates[0].hparams
    if all(update.hparams is first_hparams for update in updates):
        for row, value in enumerate(first_hparams):
            hp_view[row * count : (row + 1) * count] = array.array("f", (value,)) * count
    else:
        for row in range(_HPARAM_ROWS):
            hp_view[row * count : (row + 1) * count] = array.array("f", (u.hparams[row] for u in updates))
    return num_programs


def _launch_tables(updates: Sequence[_FusedUpdate]) -> tuple[Tensor, Tensor, int]:
    """The int64 index table, the fp32 scalar table (rounded from Python floats as the launcher rounds a float
    argument) and the total program count. An empty update owns no program."""
    count = len(updates)
    index_bytes, hparam_offset, total_bytes = _packed_table_layout(count)
    buf = torch.empty(total_bytes, dtype=torch.uint8)
    num_programs = _fill_packed_tables(updates, memoryview(buf.numpy()))
    index = buf[:index_bytes].view(torch.int64).view(_INDEX_ROWS, count)
    hparams = buf[hparam_offset:total_bytes].view(torch.float32).view(_HPARAM_ROWS, count)
    return index, hparams, num_programs


class _StagingPool:
    """Per-device FIFO pool of pinned host buffers for one-copy H2D staging of launch tables."""

    def __init__(self) -> None:
        self._slots: dict[tuple[torch.device, int], deque[_StagingSlot]] = {}
        self._dev_bufs: dict[tuple[int, int], Tensor] = {}

    def stage(
        self,
        updates: Sequence[_FusedUpdate],
        device: torch.device,
        capacity: int,
        fast_meta: Sequence[tuple[int, int, int, int, int, int]] | None = None,
        *,
        reuse_dev_buf: bool = False,
    ) -> tuple[Tensor, Tensor, int]:
        count = len(updates)
        index_bytes, hparam_offset, total_bytes = _packed_table_layout(count)
        if device.type != "cuda":
            buf = torch.empty(total_bytes, dtype=torch.uint8)
            mv = memoryview(buf.numpy())
            num_programs = (
                _fill_packed_tables_fast(updates, fast_meta, mv)
                if fast_meta is not None
                else _fill_packed_tables(updates, mv)
            )
            index = buf[:index_bytes].view(torch.int64).view(_INDEX_ROWS, count)
            hparams = buf[hparam_offset:total_bytes].view(torch.float32).view(_HPARAM_ROWS, count)
            return index, hparams, num_programs

        slot_bytes = _packed_table_layout(max(capacity, count))[2]
        key = (device, slot_bytes)
        pool = self._slots.get(key)
        if pool is None:
            pool = deque()
            self._slots[key] = pool

        slot: _StagingSlot | None = None
        if pool and pool[0].copy_event.query():
            slot = pool.popleft()
        elif len(pool) < max(1, _MAX_STAGING_BYTES // slot_bytes):
            slot = _StagingSlot(slot_bytes)

        if reuse_dev_buf:
            dev_idx = 0 if device.index is None else device.index
            buf_key = (dev_idx, _cuda_stream_ptr(device, dev_idx))
            dev_backing = self._dev_bufs.get(buf_key)
            if dev_backing is None or dev_backing.numel() < total_bytes:
                dev_backing = torch.empty(slot_bytes, dtype=torch.uint8, device=device)
                self._dev_bufs[buf_key] = dev_backing
            dev_buf = dev_backing[:total_bytes]
        else:
            dev_buf = torch.empty(total_bytes, dtype=torch.uint8, device=device)

        if slot is not None:
            num_programs = (
                _fill_packed_tables_fast(updates, fast_meta, slot.host_mv)
                if fast_meta is not None
                else _fill_packed_tables(updates, slot.host_mv)
            )
            # One packed copy avoids two H2D transfers and per-step pinned allocations.
            dev_buf.copy_(slot.host_buf[:total_bytes], non_blocking=True)
            slot.copy_event.record(torch.cuda.current_stream(device))
            pool.append(slot)
        else:
            host_buf = torch.empty(total_bytes, dtype=torch.uint8, pin_memory=True)
            mv = memoryview(host_buf.numpy())
            num_programs = (
                _fill_packed_tables_fast(updates, fast_meta, mv)
                if fast_meta is not None
                else _fill_packed_tables(updates, mv)
            )
            dev_buf.copy_(host_buf, non_blocking=True)

        index = dev_buf[:index_bytes].view(torch.int64).view(_INDEX_ROWS, count)
        hparams = dev_buf[hparam_offset:total_bytes].view(torch.float32).view(_HPARAM_ROWS, count)
        return index, hparams, num_programs


@functools.cache
def _max_registers(device: torch.device) -> int:
    """The interpreter steps host tensors and compiles nothing, so only a CUDA device has a capability to read."""
    if device.type != "cuda":
        return _ADAM_MAX_REGISTERS
    return _ADAM_MAX_REGISTERS_BY_CAPABILITY.get(torch.cuda.get_device_capability(device), _ADAM_MAX_REGISTERS)


def _launch_fused(
    updates: Sequence[_FusedUpdate],
    index: Tensor,
    hparams: Tensor,
    num_programs: int,
    grad_scale: Tensor | None,
    skip: Tensor | None,
    table_size: int,
) -> None:
    count = len(updates)
    if count > table_size or table_size & (table_size - 1):
        raise ValueError(
            f"a fused AdamWBF16 launch searches a power-of-two table no smaller than its tensors: got a table of "
            f"{table_size} for {count} tensors"
        )
    p, grad, exp_avg, exp_avg_sq = updates[0].tensors
    first_div = updates[0].divisible
    if all(update.divisible is first_div for update in updates):
        spec = dict(zip(_DIVISIBILITY_FLAGS, first_div, strict=True))
    else:
        spec = _specialization(update.divisible for update in updates)
    gs_arg = grad_scale if grad_scale is not None else grad
    sk_arg = skip if skip is not None else grad
    has_gs = grad_scale is not None
    has_sk = skip is not None

    can_direct = (
        _adam_bf16_sr_kernel is _ADAM_KERNEL
        and p.device.type == "cuda"
        and count <= _INT32_MAX
        and not torch.compiler.is_compiling()
        and (index.data_ptr() & _DIVISIBILITY_MASK) == 0
        and (hparams.data_ptr() & _DIVISIBILITY_MASK) == 0
    )
    if can_direct:
        dev_idx = p.get_device()
        gs_aligned = (gs_arg.data_ptr() & _DIVISIBILITY_MASK) == 0
        sk_aligned = (sk_arg.data_ptr() & _DIVISIBILITY_MASK) == 0
        key = (
            dev_idx,
            p.dtype,
            grad.dtype,
            exp_avg.dtype,
            exp_avg_sq.dtype,
            has_gs,
            gs_aligned,
            has_sk,
            sk_aligned,
            first_div,
            table_size,
        )
        entry = _lookup_compiled(_ADAM_KERNEL, dev_idx, _adam_kernel_cache, key)
        if entry is not None:
            st = _cuda_stream_ptr(p.device, dev_idx)
            entry[1](
                num_programs, 1, 1, st, entry[2], entry[3], None, None, None,
                p, grad, exp_avg, exp_avg_sq, index, hparams, count, gs_arg, sk_arg,
            )  # fmt: skip
            return
        ck = _adam_bf16_sr_kernel[(num_programs,)](
            p,
            grad,
            exp_avg,
            exp_avg_sq,
            index,
            hparams,
            count,
            gs_arg,
            sk_arg,
            HAS_GRAD_SCALE=has_gs,
            HAS_SKIP=has_sk,
            TABLE_SIZE=table_size,
            BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
            BLOCK_SIZE=SR_BLOCK_SIZE,
            num_warps=_ADAM_NUM_WARPS,
            maxnreg=_max_registers(p.device),
            **spec,
        )
        _store_compiled(_ADAM_KERNEL, dev_idx, _adam_kernel_cache, key, ck)
        return

    _adam_bf16_sr_kernel[(num_programs,)](
        p,
        grad,
        exp_avg,
        exp_avg_sq,
        index,
        hparams,
        count,
        gs_arg,
        sk_arg,
        HAS_GRAD_SCALE=has_gs,
        HAS_SKIP=has_sk,
        TABLE_SIZE=table_size,
        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
        BLOCK_SIZE=SR_BLOCK_SIZE,
        num_warps=_ADAM_NUM_WARPS,
        maxnreg=_max_registers(p.device),
        **spec,
    )


_DEFAULT_LAUNCH_FUSED = _launch_fused


@functools.cache
def _tensors_per_launch(device: torch.device) -> int:
    if torch.cuda.get_device_capability(device) in _MULTI_TENSOR_LAUNCH_CAPABILITIES:
        return _MAX_TENSORS_PER_LAUNCH
    return 1


def _fused_adam_bf16_step(
    updates: Sequence[_FusedUpdate],
    grad_scale: Tensor | None,
    skip: Tensor | None,
    staging: _StagingPool | None = None,
    fast_meta: Sequence[tuple[int, int, int, int, int, int]] | None = None,
) -> None:
    """Step non-empty ``updates``, at most :func:`_tensors_per_launch` sharing a group key, in one kernel launch."""
    device = updates[0].tensors[0].device
    table_size = _tensors_per_launch(device)
    if staging is not None:
        index, hparams, num_programs = staging.stage(
            updates,
            device,
            table_size,
            fast_meta,
            reuse_dev_buf=_launch_fused is _DEFAULT_LAUNCH_FUSED,
        )
    else:
        index, hparams, num_programs = _launch_tables(updates)
        # A pageable copy would synchronize the stream at the step's head.
        index = index.pin_memory().to(device, non_blocking=True)
        hparams = hparams.pin_memory().to(device, non_blocking=True)
    _launch_fused(updates, index, hparams, num_programs, grad_scale, skip, table_size)


def _scaled_grad(grad: Tensor, grad_scale: Tensor | None) -> Tensor:
    return grad if grad_scale is None else grad * grad_scale


def _eager_adam_bf16_step(
    p: Tensor,
    grad: Tensor,
    exp_avg: Tensor,
    exp_avg_sq: Tensor,
    step_size: float,
    bc2_sqrt: float,
    eps: float,
    wd_factor: float,
    beta1: float,
    beta2: float,
    sr_seeds: tuple[int, int],
    grad_scale: Tensor | None = None,
    skip: Tensor | None = None,
):
    """Eager Adam step for one bf16 parameter, seeding its two SR writes with ``sr_seeds``."""
    easq_seed, weight_seed = sr_seeds
    p_data = to_local(p).detach()
    grad_fp32 = _scaled_grad(to_local(grad), grad_scale).float()
    exp_avg = to_local(exp_avg)
    exp_avg_sq = to_local(exp_avg_sq)

    # In fp32, as in the kernel, since in-place bf16 ops would lose small gradients.
    ea_fp32 = exp_avg.float()
    ea_fp32.mul_(beta1).add_(grad_fp32, alpha=1.0 - beta1)
    write_unless_skipped(exp_avg, ea_fp32.bfloat16(), skip)

    easq_fp32 = exp_avg_sq.float()
    easq_fp32.mul_(beta2).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)

    # sqrt() stays out of place, as the SR store below reads the un-rounded second moment.
    p_fp32 = p_data.float() * wd_factor
    denom = easq_fp32.sqrt().div_(bc2_sqrt).add_(eps)
    p_fp32.addcdiv_(ea_fp32, denom, value=-step_size)
    del denom

    write_unless_skipped(exp_avg_sq, stochastic_round_to_bf16(easq_fp32, seed=easq_seed), skip)
    write_unless_skipped(p_data, stochastic_round_to_bf16(p_fp32, seed=weight_seed), skip)
    # A DTensor's copy_ bumps only the local shard's counter, not the wrapper's cached_fake_quant reads.
    torch.autograd.graph.increment_version(p)


class AdamWBF16(DeviceStepSkipMixin, torch.optim.Optimizer):
    """bf16 params take the fused Triton step (eager with ``use_triton=False`` or off CUDA), many per launch on
    sm_100/103 and one elsewhere; fp32 params (``fp32_router`` / ``fp32_experts``) take plain AdamW."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        use_triton: bool = True,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2: {betas[1]}")

        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay})
        require_param_names(self.param_groups, type(self).__name__)
        self._use_triton = use_triton
        self._grad_scale: Tensor | None = None
        self._param_grad_scales: list[tuple[frozenset[int] | set[int], float]] = []
        self._scalar_cache: dict[tuple[torch.device, float], Tensor] = {}
        self._param_meta: dict[int, _ParamMeta] = {}
        self._staging_pool = _StagingPool()

    def defer_grad_scale(self, scale: Tensor) -> None:
        """Multiply every gradient by ``scale`` (a device fp32 scalar) once, inside the next :meth:`step`. Each is
        scaled exactly as ``grad.mul_(scale)`` would, product rounded to its dtype, so the step matches clip-then-step
        bit for bit and bf16 rounding absorbs the coefficient's last-bit run-to-run noise as the in-place clip does."""
        self._grad_scale = scale.detach().to(dtype=torch.float32).reshape(())

    def defer_param_grad_scale(self, param_ids: frozenset[int] | set[int], scale: float) -> None:
        """Multiply gradients of parameters in ``param_ids`` by ``scale`` once inside the next :meth:`step`,
        composing with any global :meth:`defer_grad_scale` coefficient."""
        factor = float(scale)
        if param_ids and factor != 1.0:
            self._param_grad_scales.append((param_ids, factor))

    def zero_grad(self, set_to_none: bool = True) -> None:
        # A scale deferred for gradients that are being discarded must not reach the next step's.
        self._grad_scale = None
        self._param_grad_scales.clear()
        super().zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        grad_scale, self._grad_scale = self._grad_scale, None
        param_scales, self._param_grad_scales = self._param_grad_scales, []
        # Inline step-skip snapshot into the single parameter pass below (avoids a separate 1,400-param pass
        # calling Tensor.__hash__ twice per param in DeviceStepSkipMixin._take_step_skip).
        skip, self._armed_skip = self._armed_skip, None
        before_step: list[tuple[Tensor, int | dict | None]] | None = [] if skip is not None else None
        if skip is None:
            self._state_before_step = None
        # A full launch goes out at once, so the GPU starts on it while the host builds the rest.
        pending: dict[tuple, list[_FusedUpdate]] = defaultdict(list)
        pending_fast: dict[tuple, list[tuple[int, int, int, int, int, int]] | None] = {}
        pending_scales: dict[tuple, Tensor | None] = {}
        subset_scale_cache: dict[tuple[tuple[int, ...], torch.device], Tensor] = {}
        scalar_cache = self._scalar_cache
        fused_params: list[Tensor] = []
        state_map = self.state
        state_get = state_map.get
        use_triton = self._use_triton
        param_meta = self._param_meta
        param_meta_get = param_meta.get
        staging = self._staging_pool
        step_mix_by_step: dict[int, int] = {}
        cap_by_dev_idx: dict[int, int] = {}
        single_subset = param_scales[0] if len(param_scales) == 1 else None
        single_ids = single_subset[0] if single_subset is not None else None
        single_factor = single_subset[1] if single_subset is not None else 1.0
        single_scale_by_dev: dict[int, Tensor] = {}
        _tensor_cls = Tensor
        _dtensor_cls = DTensor
        _param_cls = torch.nn.Parameter
        _bf16 = torch.bfloat16
        _div_mask = _DIVISIBILITY_MASK
        _mask64 = _MASK64
        _seed_mask = _SR_SEED_MASK

        def _scale_for_param(param_id: int, device: torch.device, dev_idx: int) -> tuple[tuple[int, ...], Tensor | None]:
            if not param_scales:
                return (), grad_scale
            if single_ids is not None:
                if param_id not in single_ids:
                    return (), grad_scale
                resolved = single_scale_by_dev.get(dev_idx)
                if resolved is None:
                    if grad_scale is not None:
                        base = grad_scale if grad_scale.device == device else grad_scale.to(device)
                        resolved = base * single_factor
                    else:
                        resolved = scalar_cache.get((device, single_factor))
                        if resolved is None:
                            resolved = torch.tensor(single_factor, dtype=torch.float32, device=device)
                            scalar_cache[(device, single_factor)] = resolved
                    single_scale_by_dev[dev_idx] = resolved
                return (0,), resolved
            slot = tuple(i for i, (ids, _f) in enumerate(param_scales) if param_id in ids)
            if not slot:
                return (), grad_scale
            factor = math.prod(param_scales[i][1] for i in slot)
            cache_key = (slot, device)
            resolved = subset_scale_cache.get(cache_key)
            if resolved is None:
                if grad_scale is not None:
                    base = grad_scale if grad_scale.device == device else grad_scale.to(device)
                    resolved = base * factor
                else:
                    resolved = scalar_cache.get((device, factor))
                    if resolved is None:
                        resolved = torch.tensor(factor, dtype=torch.float32, device=device)
                        scalar_cache[(device, factor)] = resolved
                subset_scale_cache[cache_key] = resolved
            return slot, resolved

        try:
            for group in self.param_groups:
                beta1, beta2 = group["betas"]
                lr = group["lr"]
                eps = group["eps"]
                weight_decay = group["weight_decay"]
                wd_factor = 1.0 - lr * weight_decay
                one_minus_beta1 = 1.0 - beta1
                one_minus_beta2 = 1.0 - beta2
                hparams_by_step: dict[int, tuple[float, float, float, float, float, float, float, float]] = {}
                # They carry the group's hyperparameters, so they live per group (and dtype).
                flagged_operands: dict[torch.dtype, tuple[Tensor, ...]] = {}

                for p, name in zip(group["params"], group["param_names"], strict=True):
                    # A param with no grad counts too, so replicas whose grad presence differs agree on its seed's step.
                    state = state_get(p)
                    if before_step is not None:
                        if state is None:
                            before_step.append((p, None))
                        elif len(state) > 1 and "step" in state:
                            before_step.append((p, state["step"]))
                        else:
                            before_step.append((p, dict(state)))
                    if state is None:
                        state = state_map[p]
                    if not state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    step = state["step"] + 1
                    state["step"] = step
                    grad = p.grad
                    if grad is None:
                        continue

                    hparams = hparams_by_step.get(step)
                    if hparams is None:
                        hparams = (
                            beta1,
                            beta2,
                            lr / (1.0 - beta1**step),
                            math.sqrt(1.0 - beta2**step),
                            eps,
                            wd_factor,
                            one_minus_beta1,
                            one_minus_beta2,
                        )
                        hparams_by_step[step] = hparams

                    if p.dtype is _bf16 and use_triton and p.is_cuda:
                        fused_params.append(p)
                        tp = type(p)
                        local_p = p if tp is _param_cls else (p._local_tensor if tp is _dtensor_cls else to_local(p))
                        ea = state["exp_avg"]
                        tea = type(ea)
                        local_ea = ea._local_tensor if tea is _dtensor_cls else (ea if tea is _tensor_cls else to_local(ea))
                        easq = state["exp_avg_sq"]
                        teasq = type(easq)
                        local_easq = (
                            easq._local_tensor
                            if teasq is _dtensor_cls
                            else (easq if teasq is _tensor_cls else to_local(easq))
                        )
                        p_ptr = local_p.data_ptr()
                        ea_ptr = local_ea.data_ptr()
                        easq_ptr = local_easq.data_ptr()
                        n = local_p.numel()
                        p_dev_idx = local_p.get_device()
                        p_id = id(p)
                        meta = param_meta_get(p_id)
                        if (
                            meta is None
                            or meta.p_ptr != p_ptr
                            or meta.ea_ptr != ea_ptr
                            or meta.easq_ptr != easq_ptr
                            or meta.numel != n
                            or meta.name != name
                            or meta.dev_idx != p_dev_idx
                            or meta.ea_dtype is not local_ea.dtype
                            or meta.easq_dtype is not local_easq.dtype
                        ):
                            meta = _build_param_meta(
                                name, local_p, local_ea, local_easq, p_ptr, ea_ptr, easq_ptr, n, p_dev_idx
                            )
                            param_meta[p_id] = meta
                        if not n:
                            continue

                        tg = type(grad)
                        local_grad = (
                            grad._local_tensor
                            if tg is _dtensor_cls
                            else (grad if tg is _tensor_cls else to_local(grad))
                        )
                        g_ptr = local_grad.data_ptr()
                        grad_aligned = (g_ptr & _div_mask) == 0
                        if local_grad.dtype is meta.dtype and local_grad.get_device() == p_dev_idx:
                            divisible = meta.div_grad_aligned if grad_aligned else meta.div_grad_unaligned
                            group_key = meta.key_grad_aligned if grad_aligned else meta.key_grad_unaligned
                        else:
                            divisible = (
                                meta.div_grad_aligned[0],
                                meta.div_grad_aligned[1],
                                grad_aligned,
                                meta.div_grad_aligned[3],
                                meta.div_grad_aligned[4],
                            )
                            group_key = (
                                (meta.device, meta.dtype),
                                (local_grad.device, local_grad.dtype),
                                (local_ea.device, local_ea.dtype),
                                (local_easq.device, local_easq.dtype),
                                divisible,
                            )

                        step_mix = step_mix_by_step.get(step)
                        if step_mix is None:
                            step_mix = sr_step_mix(_SR_KEY, step)
                            step_mix_by_step[step] = step_mix
                        x = ((step_mix ^ meta.param_index) + 0x9E3779B97F4A7C15) & _mask64
                        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _mask64
                        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _mask64
                        seed = (x ^ (x >> 31)) & _seed_mask

                        if not param_scales:
                            p_scale = grad_scale
                            launch_key = group_key
                        elif single_ids is not None:
                            if p_id in single_ids:
                                p_scale = single_scale_by_dev.get(p_dev_idx)
                                if p_scale is None:
                                    _, p_scale = _scale_for_param(p_id, meta.device, p_dev_idx)
                                launch_key = ((0,), group_key)
                            else:
                                p_scale = grad_scale
                                launch_key = group_key
                        else:
                            scale_slot, p_scale = _scale_for_param(p_id, meta.device, p_dev_idx)
                            launch_key = (scale_slot, group_key) if scale_slot else group_key

                        update = _FusedUpdate(p, (local_p, local_grad, local_ea, local_easq), hparams, seed, divisible)
                        launch = pending[launch_key]
                        if not launch:
                            pending_scales[launch_key] = p_scale
                            pending_fast[launch_key] = []
                        launch.append(update)
                        fast_list = pending_fast[launch_key]
                        if fast_list is not None:
                            if meta.p_ea_easq_valid and local_grad.is_contiguous() and local_grad.numel() == n:
                                fast_list.append((p_ptr, g_ptr, ea_ptr, easq_ptr, n, meta.num_programs))
                            else:
                                pending_fast[launch_key] = None
                        cap = cap_by_dev_idx.get(p_dev_idx)
                        if cap is None:
                            cap = _tensors_per_launch(meta.device)
                            cap_by_dev_idx[p_dev_idx] = cap
                        if len(launch) == cap:
                            _fused_adam_bf16_step(launch, p_scale, skip, staging, pending_fast[launch_key])
                            launch.clear()
                            pending_fast[launch_key] = []
                        continue

                    step_size, bc2_sqrt = hparams[2], hparams[3]
                    _, p_scale = _scale_for_param(id(p), p.device, p.get_device())
                    if p.dtype == _bf16:
                        _eager_adam_bf16_step(
                            p,
                            grad,
                            state["exp_avg"],
                            state["exp_avg_sq"],
                            step_size,
                            bc2_sqrt,
                            eps,
                            wd_factor,
                            beta1,
                            beta2,
                            sr_seed_pair(_SR_KEY, step, sr_param_index(name)),
                            p_scale,
                            skip,
                        )
                        continue

                    # _foreach_* cannot mix FSDP2 DTensor params with plain tensors. All four tensors share one sharding,
                    # so the pointwise update on local shards writes through.
                    p_data = to_local(p).detach()
                    exp_avg = to_local(state["exp_avg"])
                    exp_avg_sq = to_local(state["exp_avg_sq"])
                    grad_fp32 = _scaled_grad(to_local(grad), p_scale).float()
                    ea_decay, easq_decay, p_decay, denom_eps = beta1, beta2, wd_factor, eps
                    if skip is not None:
                        if p_data.dtype not in flagged_operands:
                            flagged_operands[p_data.dtype] = _flagged_fp32_operands(
                                skip, p_data.dtype, beta1, beta2, wd_factor, eps
                            )
                        skipped_grad, ea_decay, easq_decay, p_decay, denom_eps = flagged_operands[p_data.dtype]
                        # A select, as a non-finite gradient survives multiplication by zero.
                        grad_fp32 = torch.where(skip, skipped_grad, grad_fp32)
                    exp_avg.mul_(ea_decay).add_(grad_fp32, alpha=one_minus_beta1)
                    exp_avg_sq.mul_(easq_decay).addcmul_(grad_fp32, grad_fp32, value=one_minus_beta2)
                    if weight_decay != 0.0:
                        p_data.mul_(p_decay)
                    denom = (exp_avg_sq.sqrt() / bc2_sqrt).add_(denom_eps)
                    p_data.addcdiv_(exp_avg, denom, value=-step_size)

            for launch_key, launch in pending.items():
                if launch:
                    _fused_adam_bf16_step(launch, pending_scales[launch_key], skip, staging, pending_fast[launch_key])
            if fused_params:
                torch.autograd.graph.increment_version(fused_params)
        finally:
            if before_step is not None:
                self._state_before_step = before_step
        return loss


def adamw_bf16_optimizer_from_args(model: torch.nn.Module, args: Any, decay_parameters: Sequence[str]):
    # Two groups even when one is empty, as the count defines the index space of a saved state dict.
    grouped = decay_groups(model.named_parameters(), decay_parameters, args.weight_decay, keep_empty=True)
    optimizer = AdamWBF16(
        grouped,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_epsilon,
        weight_decay=args.weight_decay,
    )
    if is_global_main_process():
        bf16_params = [p for g in grouped for p in g["params"] if p.dtype == torch.bfloat16]
        bf16_count = sum(p.numel() for p in bf16_params)
        fp32_count = sum(p.numel() for g in grouped for p in g["params"] if p.dtype == torch.float32)
        launch_device = next((p.device for p in bf16_params if p.is_cuda), None)
        bf16_step = (
            "eager step"
            if launch_device is None
            else f"fused Triton step, up to {_tensors_per_launch(launch_device)} per launch"
        )
        logger.info(
            f"✓ AdamWBF16 optimizer: {bf16_count / 1e6:.1f}M bf16 params (SR, {bf16_step}), "
            f"{fp32_count / 1e6:.1f}M fp32 params (standard)"
        )
    return optimizer
