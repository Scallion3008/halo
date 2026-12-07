"""``torch.nn.functional.grouped_mm`` with a backward that materializes the broadcast (zero-stride) grads SM100+
rejects (``"Invalid strides/sizes, got [0, 0, 0]"``) and offsets cast to the int32 the kernel requires. On sm_90 a bf16
grouped GEMM of at least :data:`QUACK_MIN_ROWS` rows and :data:`QUACK_MIN_WIDTH` wide runs QuACK's varlen GEMM, which
returns torch's bits (``HALO_QUACK_GROUPED_MM=0`` keeps torch's)."""

import functools

import torch
import torch.nn.functional as F
from torch.autograd import Function

from halo.env import env_flag

# torch's grouped GEMM reads every operand's trailing stride as a multiple of this; a rank or width below it is refused
# with a stride error at the first matmul, not at construction.
GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
# torch's bf16 grouped GEMM (GroupMM.cu, SM 9.x and 10.x) takes a small CUTLASS tile where the rows per group (for the
# weight gradient, the weight's input width) or the output width is at most this, else a large one: two per layout.
GROUPED_MM_SMALL_TILE_DIM = 128
# QuACK builds a launch plan per operand shape, about 60 us of host time, and a receive's length is new on nearly every
# call. From this many rows its GEMM runs 6-18% faster than torch's on H200 and the step is GPU-bound; below, torch's.
QUACK_MIN_ROWS = 16384
# Both widths of the weight; measured at gpt-oss-20b's 2880, so narrower GEMMs (adapter ranks, small experts) keep torch's.
QUACK_MIN_WIDTH = 2048

# Operand layouts QuACK has compiled for on this process.
_quack_layouts: set[tuple] = set()


@functools.cache
def find_quack_gemm(device: torch.device):
    """QuACK's varlen GEMM where ``device`` is an sm_90 GPU and QuACK imports, else ``None``."""
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (9, 0):
        return None
    try:
        from quack.gemm_interface import gemm  # noqa: PLC0415 — optional dep, absent off the CUDA images
    except ImportError:
        return None
    return gemm


@functools.cache
def _quack_gemm(device: torch.device):
    """:func:`find_quack_gemm` where ``HALO_QUACK_GROUPED_MM`` is on, else ``None``."""
    return find_quack_gemm(device) if env_flag("HALO_QUACK_GROUPED_MM", True) else None


def _route(kind: str, a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor | None, rows: int, widths: tuple[int, int]):
    """``(gemm, compile_only)``: QuACK's GEMM when this call is eligible (bf16 on sm_90, wide enough, some rows), and
    whether it only compiles here. A layout's first call compiles QuACK and still runs torch's kernel, so the EP
    warm-up, which runs every layout at a few rows per expert, loads torch's tiles and QuACK's alike."""
    if offs is None or rows == 0 or min(widths) < QUACK_MIN_WIDTH:
        return None, False
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16 or not a.is_cuda:
        return None, False
    gemm = _quack_gemm(a.device)
    if gemm is None:
        return None, False
    layout = (kind, a.device, a.stride(-1) == 1, b.stride(-1) == 1)
    if layout not in _quack_layouts:
        _quack_layouts.add(layout)
        return gemm, True
    return (gemm, False) if rows >= QUACK_MIN_ROWS else (None, False)


def _grouped_mm_rows(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor | None) -> torch.Tensor:
    """``F.grouped_mm(a, b, offs=offs)`` for ``a`` ``[M, K]`` stacked by group and ``b`` ``[G, K, N]``."""
    gemm, compile_only = (None, False)
    if a.dim() == 2 and b.dim() == 3:
        gemm, compile_only = _route("rows", a, b, offs, a.shape[0], b.shape[-2:])
    if gemm is None or compile_only:
        if gemm is not None:
            gemm(a, b, cu_seqlens_m=F.pad(offs, (1, 0)), tuned=False)
        return F.grouped_mm(a, b, offs=offs)
    return gemm(a, b, cu_seqlens_m=F.pad(offs, (1, 0)), tuned=False)


def _grouped_mm_inner(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor | None) -> torch.Tensor:
    """``F.grouped_mm(a, b, offs=offs)`` for ``a`` ``[K, M]`` and ``b`` ``[M, N]`` grouped along ``M``, the weight
    gradient, into ``[G, K, N]``."""
    gemm, compile_only = (None, False)
    if a.dim() == 2 and b.dim() == 2:
        gemm, compile_only = _route("inner", a, b, offs, a.shape[-1], (a.shape[0], b.shape[-1]))
    if gemm is None or compile_only:
        if gemm is not None:
            gemm(a, b, cu_seqlens_k=F.pad(offs, (1, 0)), tuned=False)
        return F.grouped_mm(a, b, offs=offs)
    return gemm(a, b, cu_seqlens_k=F.pad(offs, (1, 0)), tuned=False)


def grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a: bool, needs_b: bool):
    """``grad_output`` and the operands must already share a dtype, as mixed-dtype ``grouped_mm`` raises."""
    if any(s == 0 for s in grad_output.stride()):
        if grad_output.numel() == 0:
            # ``contiguous()`` keeps a 0-element broadcast grad's [0, 0] strides, and the kernel validates strides even
            # at M == 0, which an EP rank routed zero tokens reaches.
            grad_output = torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
        else:
            grad_output = grad_output.contiguous()
    grad_a = _grouped_mm_rows(grad_output, mat_b.transpose(-2, -1), offs) if needs_a else None
    grad_b = _grouped_mm_inner(mat_a.transpose(-2, -1), grad_output, offs) if needs_b else None
    return grad_a, grad_b


class _GroupedMMFunction(Function):
    """``aten::_grouped_mm`` registers no autocast kernel, so the output carries ``mat_a``'s dtype even
    inside the expert compute's ``autocast`` scope, and ``backward`` hands ``grad_output`` on uncast."""

    @staticmethod
    def forward(ctx, mat_a, mat_b, offs):
        if offs is not None:
            offs = offs.to(torch.int32)
        ctx.save_for_backward(mat_a, mat_b, offs)
        return _grouped_mm_rows(mat_a, mat_b, offs)

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b, offs = ctx.saved_tensors
        grad_mat_a, grad_mat_b = grouped_mm_grads(
            mat_a, mat_b, grad_output, offs, ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        )
        return grad_mat_a, grad_mat_b, None


def grouped_mm(mat_a, mat_b, *, offs=None):
    return _GroupedMMFunction.apply(mat_a, mat_b, offs)
