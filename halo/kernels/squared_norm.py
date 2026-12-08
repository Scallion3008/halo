"""Summed squared L2 norm of many bf16 tensors in a few Triton launches, each covering up to 256 tensors through a
device table, where a per-tensor norm spends one launch and its host dispatch on every tensor."""

from collections.abc import Sequence

import torch
import triton
import triton.language as tl
from torch import Tensor

# Columns of a tensor's row in the int64 launch table (_launch_plan): its first program within its launch, its
# element count, its element offset from the launch's first tensor.
_COLUMN_FIRST_PROGRAM = tl.constexpr(0)
_COLUMN_NUMEL = tl.constexpr(1)
_COLUMN_OFFSET = tl.constexpr(2)
_TABLE_COLUMNS = tl.constexpr(3)
# A power of two: each program binary-searches its launch's first-program column, one probe per halving, 8 at this
# cap.
_TENSORS_PER_LAUNCH = 256
# 8 bf16 elements, one 128-bit load, per thread at Triton's default 4 warps.
_BLOCK_SIZE = 1024
# A program's lookup runs once for all its blocks; more blocks would leave a launch of small tensors too few programs
# to fill the GPU.
_BLOCKS_PER_PROGRAM = 16
# Triton's launcher marks a pointer argument divisible when its address is a multiple of this, and a load reads as
# many elements at once as its pointer is known to be aligned to.
_ALIGNMENT_BYTES = tl.constexpr(16)

_warmed_devices: set[torch.device] = set()


@triton.constexpr_function
def _halvings(size: int) -> int:
    return size.bit_length() - 1


@triton.jit(do_not_specialize=["index_table", "partials", "num_tensors"])
def _squared_norm_kernel(
    base,
    index_table,
    partials,
    num_tensors,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Each program sums the squares of up to ``BLOCKS_PER_PROGRAM`` blocks of one tensor in fp32 and stores the sum at
    its own index of ``partials``. The tensor is binary-searched in the sorted first-program column; a probe past
    ``num_tensors`` reads the last tensor's row. Full blocks load unmasked, since a mask Triton cannot prove constant
    over a thread's elements makes every load a single element. ``num_tensors`` and the two table pointers are
    unspecialized, so one compile serves every launch whose ``base`` is 16-byte aligned."""
    pid = tl.program_id(0)
    tensor = 0
    for level in tl.static_range(_halvings(TABLE_SIZE)):
        probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
        tensor = tl.where(tl.load(index_table + probe * _TABLE_COLUMNS + _COLUMN_FIRST_PROGRAM) <= pid, probe, tensor)
    row = index_table + tensor * _TABLE_COLUMNS
    n_elements = tl.load(row + _COLUMN_NUMEL)
    start = tl.multiple_of(tl.load(row + _COLUMN_OFFSET), _ALIGNMENT_BYTES // base.dtype.element_ty.itemsize)
    first_block = (pid - tl.load(row + _COLUMN_FIRST_PROGRAM)) * BLOCKS_PER_PROGRAM
    end_block = tl.minimum(first_block + BLOCKS_PER_PROGRAM, tl.cdiv(n_elements, BLOCK_SIZE))
    full_end_block = tl.minimum(end_block, n_elements // BLOCK_SIZE)

    total = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for block in range(first_block, full_end_block):
        offsets = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        values = tl.load(base + start + offsets).to(tl.float32)
        total += values * values
    # The tensor's short last block, in the one program that owns it.
    for block in range(full_end_block, end_block):
        offsets = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        values = tl.load(base + start + offsets, mask=offsets < n_elements, other=0.0).to(tl.float32)
        total += values * values
    tl.store(partials + pid, tl.sum(total, axis=0))


def _launch_plan(tensors: Sequence[Tensor]) -> tuple[Tensor, list[int]]:
    """The int64 launch table, one row per tensor, and each launch's program count. Launch ``i`` covers the
    ``_TENSORS_PER_LAUNCH`` tensors and rows from ``i * _TENSORS_PER_LAUNCH``; a row's first program and offset are
    relative to its own launch. Raises on a tensor that is empty or not 16-byte aligned."""
    per_program = _BLOCK_SIZE * _BLOCKS_PER_PROGRAM
    alignment = _ALIGNMENT_BYTES.value
    rows: list[tuple[int, int, int]] = []
    programs: list[int] = []
    base = element_size = 0
    for position, tensor in enumerate(tensors):
        address, n = tensor.data_ptr(), tensor.numel()
        if not n or address % alignment:
            raise ValueError(
                f"the fused squared norm reads non-empty tensors that start on a {alignment}-byte boundary: got "
                f"{n} elements at address {address:#x}. Gate the call on supports_fused_squared_norm."
            )
        if position % _TENSORS_PER_LAUNCH == 0:
            base, element_size = address, tensor.element_size()
            programs.append(0)
        rows.append((programs[-1], n, (address - base) // element_size))
        programs[-1] += (n + per_program - 1) // per_program
    return torch.tensor(rows, dtype=torch.int64).reshape(len(rows), _TABLE_COLUMNS.value), programs


def _launch_squared_norms(tensors: Sequence[Tensor], table: Tensor, programs: Sequence[int]) -> Tensor:
    """Every program's fp32 partial sum, in launch order, for a ``table`` already on the tensors' device."""
    partials = torch.empty(sum(programs), dtype=torch.float32, device=table.device)
    first_program = 0
    for launch, num_programs in enumerate(programs):
        first_tensor = launch * _TENSORS_PER_LAUNCH
        _squared_norm_kernel[(num_programs,)](
            tensors[first_tensor],
            table[first_tensor:],
            partials[first_program:],
            min(_TENSORS_PER_LAUNCH, len(tensors) - first_tensor),
            TABLE_SIZE=_TENSORS_PER_LAUNCH,
            BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
            BLOCK_SIZE=_BLOCK_SIZE,
        )
        first_program += num_programs
    return partials


def supports_fused_squared_norm(tensors: Sequence[Tensor]) -> bool:
    """Whether :func:`fused_squared_norm` reads ``tensors``: plain contiguous bf16 tensors outside autograd, each
    starting on a 16-byte boundary, on one CUDA device whose kernel :func:`warm_squared_norm_kernel` compiled."""
    if not tensors or tensors[0].device not in _warmed_devices:
        return False
    device = tensors[0].device
    alignment = _ALIGNMENT_BYTES.value
    return all(
        type(tensor) is Tensor
        and tensor.dtype is torch.bfloat16
        and tensor.device == device
        and tensor.is_contiguous()
        and not tensor.requires_grad
        and tensor.data_ptr() % alignment == 0
        for tensor in tensors
    )


def fused_squared_norm(tensors: Sequence[Tensor]) -> Tensor:
    """The summed squared L2 norms of ``tensors``, 0-dim fp32 on their device, with no host sync. Each program's
    partial sum accumulates in fp32 and the partials reduce in fp64, so a non-finite element reaches the result.
    ``tensors`` must satisfy :func:`supports_fused_squared_norm`."""
    device = tensors[0].device
    tensors = [tensor for tensor in tensors if tensor.numel()]
    table, programs = _launch_plan(tensors)
    # A pageable copy would synchronize the stream.
    table = table.pin_memory().to(device, non_blocking=True)
    partials = _launch_squared_norms(tensors, table, programs)
    return partials.sum(dtype=torch.float64).to(torch.float32)


def warm_squared_norm_kernel(device: torch.device) -> None:
    """Compile the one variant every launch selects and admit ``device`` to :func:`supports_fused_squared_norm`.
    Idempotent; a no-op off CUDA, where the kernel never runs. Raises when the compiled kernel missums a known
    tensor."""
    device = torch.device(device)
    if device.type != "cuda":
        return
    probe = torch.ones(_BLOCK_SIZE + 1, dtype=torch.bfloat16, device=device)
    if probe.device in _warmed_devices:
        return
    table, programs = _launch_plan([probe])
    partials = _launch_squared_norms([probe], table.to(probe.device), programs)
    # One full block and a short one of ones: both load paths, exact in fp32.
    if partials.sum().item() != probe.numel():
        raise RuntimeError(
            f"the fused squared-norm kernel summed {probe.numel()} ones to {partials.sum().item()} on {probe.device}: "
            f"its compiled code is wrong for this GPU or Triton build, so gradient norms would be too"
        )
    _warmed_devices.add(probe.device)
