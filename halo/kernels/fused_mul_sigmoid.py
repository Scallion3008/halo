"""Vectorized fused Triton elementwise ``x * sigmoid(gate)`` forward and backward kernel."""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl


@triton.jit
def _mul_sigmoid_fwd_kernel(
    x_ptr,
    g_ptr,
    y_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if EVEN_N:
        x = tl.load(x_ptr + offs).to(tl.float32)
        g = tl.load(g_ptr + offs).to(tl.float32)
        y = x * tl.sigmoid(g)
        tl.store(y_ptr + offs, y.to(y_ptr.dtype.element_ty))
    else:
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = x * tl.sigmoid(g)
        tl.store(y_ptr + offs, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _mul_sigmoid_bwd_kernel(
    dy_ptr,
    x_ptr,
    g_ptr,
    dx_ptr,
    dg_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if EVEN_N:
        dy = tl.load(dy_ptr + offs).to(tl.float32)
        x = tl.load(x_ptr + offs).to(tl.float32)
        g = tl.load(g_ptr + offs).to(tl.float32)
        s = tl.sigmoid(g)
        dx = dy * s
        dg = dy * x * s * (1.0 - s)
        tl.store(dx_ptr + offs, dx.to(dx_ptr.dtype.element_ty))
        tl.store(dg_ptr + offs, dg.to(dg_ptr.dtype.element_ty))
    else:
        mask = offs < n_elements
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        s = tl.sigmoid(g)
        dx = dy * s
        dg = dy * x * s * (1.0 - s)
        tl.store(dx_ptr + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)
        tl.store(dg_ptr + offs, dg.to(dg_ptr.dtype.element_ty), mask=mask)


class _FusedMulSigmoidFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        x_c = x if x.is_contiguous() else x.contiguous()
        g_c = gate if gate.is_contiguous() else gate.contiguous()
        y = torch.empty_like(x_c)
        n_elements = x_c.numel()
        block_size = 2048
        grid = (triton.cdiv(n_elements, block_size),)
        _mul_sigmoid_fwd_kernel[grid](
            x_c,
            g_c,
            y,
            n_elements,
            BLOCK_SIZE=block_size,
            EVEN_N=(n_elements % block_size == 0),
            num_warps=8,
        )
        ctx.save_for_backward(x_c, g_c)
        return y

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_c, g_c = ctx.saved_tensors
        dy_c = dy if dy.is_contiguous() else dy.contiguous()
        dx = torch.empty_like(x_c)
        dg = torch.empty_like(g_c)
        n_elements = x_c.numel()
        block_size = 2048
        grid = (triton.cdiv(n_elements, block_size),)
        _mul_sigmoid_bwd_kernel[grid](
            dy_c,
            x_c,
            g_c,
            dx,
            dg,
            n_elements,
            BLOCK_SIZE=block_size,
            EVEN_N=(n_elements % block_size == 0),
            num_warps=8,
        )
        return dx, dg


def fused_mul_sigmoid(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Compute ``x * torch.sigmoid(gate)`` in one vectorized Triton pass for forward and one for backward."""
    return _FusedMulSigmoidFn.apply(x, gate)
