"""Deterministic 1D indexed scale lookup ``scale[idx]`` with a single-launch Triton gather-reduce backward, avoiding
PyTorch's ``cub::DeviceRadixSort``-backed ``index_put_`` backward on router per-expert scales."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_BLOCK_N = 2048


# ``n_elements`` varies with batch size and sequence length; leaving it unspecialized compiles one binary for all E/N.
@triton.jit(do_not_specialize=["n_elements"])
def _indexed_scale_bwd_kernel(
    idx_ptr,
    grad_ptr,
    out_ptr,
    n_elements,
    BLOCK_N: tl.constexpr,
):
    # One program per expert scans L2-resident (idx, grad) in vectorized BLOCK_N chunks and reduces once at the end.
    expert = tl.program_id(0)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for start in range(0, n_elements, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = offs < n_elements
        idx = tl.load(idx_ptr + offs, mask=mask, other=-1)
        g = tl.load(grad_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        acc += tl.where(idx == expert, g, 0.0)
    tl.store(out_ptr + expert, tl.sum(acc, axis=0).to(out_ptr.dtype.element_ty))


def _indexed_scale_bwd_cuda(
    grad_out: torch.Tensor, idx: torch.Tensor, num_experts: int, scale_dtype: torch.dtype
) -> torch.Tensor:
    n_elements = idx.numel()
    if n_elements == 0 or num_experts == 0:
        return torch.zeros(num_experts, device=grad_out.device, dtype=scale_dtype)
    idx_flat = idx.reshape(-1).contiguous()
    grad_flat = grad_out.reshape(-1).contiguous()
    out = torch.empty(num_experts, device=grad_out.device, dtype=scale_dtype)
    _indexed_scale_bwd_kernel[(num_experts,)](
        idx_flat,
        grad_flat,
        out,
        n_elements,
        BLOCK_N=_BLOCK_N,
        num_warps=8,
    )
    return out


class _IndexedScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scale: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        ctx.num_experts = scale.shape[0]
        ctx.scale_dtype = scale.dtype
        ctx.save_for_backward(idx if ctx.needs_input_grad[0] else None)
        return scale.index_select(0, idx.reshape(-1)).view(idx.shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (idx,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None
        if grad_out.is_cuda:
            return _indexed_scale_bwd_cuda(grad_out, idx, ctx.num_experts, ctx.scale_dtype), None
        accumulate = torch.promote_types(ctx.scale_dtype, torch.float32)
        grad_scale = torch.zeros(ctx.num_experts, device=grad_out.device, dtype=accumulate)
        if idx.numel():
            grad_scale.index_add_(0, idx.reshape(-1), grad_out.reshape(-1).to(accumulate))
        return grad_scale.to(ctx.scale_dtype), None


def indexed_scale(scale: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather 1D ``scale[idx]`` with an atomic-free, radix-sort-free fp32 gather-reduce backward."""
    return _IndexedScale.apply(scale, idx)


def warm_indexed_scale_kernel(num_experts: int, device: torch.device, dtype: torch.dtype) -> None:
    """Precompile :func:`_indexed_scale_bwd_kernel` for ``dtype`` on zero operands."""
    if device.type != "cuda":
        return
    idx = torch.zeros((16,), dtype=torch.long, device=device)
    grad = torch.zeros((16,), dtype=dtype, device=device)
    _indexed_scale_bwd_cuda(grad, idx, max(1, num_experts), dtype)
