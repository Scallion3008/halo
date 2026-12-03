"""Deterministic 1D indexed scale lookup ``scale[idx]`` with a two-stage Triton gather-reduce backward, avoiding
PyTorch's ``cub::DeviceRadixSort``-backed ``index_put_`` backward on router per-expert scales."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_TILE_N = 32
_STEPS = 32
_CHUNK_N = _TILE_N * _STEPS
_MIN_BLOCK_E = 16
_MAX_BLOCK_E = 64


# ``n_elements`` varies with batch size and sequence length; leaving it unspecialized compiles one binary per E.
@triton.jit(do_not_specialize=["n_elements"])
def _indexed_scale_bwd_kernel(
    idx_ptr,
    grad_ptr,
    partial_ptr,
    n_elements,
    num_experts,
    TILE_N: tl.constexpr,
    STEPS: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid_n = tl.program_id(0).to(tl.int64)
    pid_e = tl.program_id(1)
    e_offs = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
    e_mask = e_offs < num_experts
    acc = tl.zeros((BLOCK_E,), dtype=tl.float32)
    base = pid_n * (TILE_N * STEPS)
    for step in range(STEPS):
        offs = base + step * TILE_N + tl.arange(0, TILE_N)
        n_mask = offs < n_elements
        idx = tl.load(idx_ptr + offs, mask=n_mask, other=-1)
        g = tl.load(grad_ptr + offs, mask=n_mask, other=0.0).to(tl.float32)
        match = (idx[:, None] == e_offs[None, :]) & n_mask[:, None]
        acc += tl.sum(tl.where(match, g[:, None], 0.0), axis=0)
    tl.store(partial_ptr + pid_n * num_experts + e_offs, acc, mask=e_mask)


def _indexed_scale_bwd_cuda(
    grad_out: torch.Tensor, idx: torch.Tensor, num_experts: int, scale_dtype: torch.dtype
) -> torch.Tensor:
    n_elements = idx.numel()
    if n_elements == 0:
        return torch.zeros(num_experts, device=grad_out.device, dtype=scale_dtype)
    idx_flat = idx.reshape(-1).contiguous()
    grad_flat = grad_out.reshape(-1).contiguous()
    num_n_blocks = triton.cdiv(n_elements, _CHUNK_N)
    block_e = min(_MAX_BLOCK_E, max(_MIN_BLOCK_E, triton.next_power_of_2(num_experts)))
    partials = torch.empty((num_n_blocks, num_experts), device=grad_out.device, dtype=torch.float32)
    grid = (num_n_blocks, triton.cdiv(num_experts, block_e))
    _indexed_scale_bwd_kernel[grid](
        idx_flat,
        grad_flat,
        partials,
        n_elements,
        num_experts,
        TILE_N=_TILE_N,
        STEPS=_STEPS,
        BLOCK_E=block_e,
        num_warps=4,
    )
    reduced = partials[0] if num_n_blocks == 1 else partials.sum(dim=0)
    return reduced.to(scale_dtype)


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
    """Precompile :func:`_indexed_scale_bwd_kernel` for ``(num_experts, dtype)`` on zero operands."""
    if device.type != "cuda":
        return
    idx = torch.zeros((_TILE_N,), dtype=torch.long, device=device)
    grad = torch.zeros((_TILE_N,), dtype=dtype, device=device)
    _indexed_scale_bwd_cuda(grad, idx, num_experts, dtype)
