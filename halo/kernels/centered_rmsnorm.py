"""1-pass persistent Triton kernel for centered ``(1 + w)`` RMSNorm skipping frozen ``dW`` under LoRA."""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rmsnorm_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    n_rows,
    n_cols: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    offset = row * n_cols + cols

    x = tl.load(x_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / n_cols
    rstd = tl.rsqrt(mean_sq + eps)
    y = x * rstd * (1.0 + w)

    tl.store(y_ptr + offset, y.to(y_ptr.dtype.element_ty), mask=mask)
    tl.store(rstd_ptr + row, rstd)


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rmsnorm_bwd_dx_kernel(
    dy_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    n_rows,
    n_cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    offset = row * n_cols + cols

    dy = tl.load(dy_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    w_eff = 1.0 + tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)

    m = dy * w_eff
    x_hat = x * rstd
    dot = tl.sum(m * x_hat, axis=0) / n_cols
    dx = rstd * (m - x_hat * dot)

    tl.store(dx_ptr + offset, dx.to(dx_ptr.dtype.element_ty), mask=mask)


def _num_warps_for_block(block_size: int) -> int:
    if block_size >= 8192:
        return 8
    if block_size >= 2048:
        return 8
    return 4


class _FrozenWeightCenteredRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        n_cols = orig_shape[-1]
        x_2d = x.contiguous().view(-1, n_cols)
        n_rows = x_2d.shape[0]
        block_size = triton.next_power_of_2(n_cols)
        num_warps = _num_warps_for_block(block_size)

        y = torch.empty_like(x_2d)
        rstd = torch.empty(n_rows, device=x.device, dtype=torch.float32)
        _centered_rmsnorm_fwd_kernel[(n_rows,)](
            x_2d,
            weight,
            y,
            rstd,
            n_rows,
            n_cols=n_cols,
            eps=eps,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
        ctx.save_for_backward(x_2d, weight, rstd)
        ctx.n_cols = n_cols
        ctx.block_size = block_size
        ctx.num_warps = num_warps
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor) -> tuple[torch.Tensor | None, None, None]:
        x_2d, weight, rstd = ctx.saved_tensors
        dy_2d = dy.contiguous().view(-1, ctx.n_cols)
        n_rows = dy_2d.shape[0]
        dx = torch.empty_like(x_2d)
        _centered_rmsnorm_bwd_dx_kernel[(n_rows,)](
            dy_2d,
            x_2d,
            weight,
            rstd,
            dx,
            n_rows,
            n_cols=ctx.n_cols,
            BLOCK_SIZE=ctx.block_size,
            num_warps=ctx.num_warps,
        )
        return dx.view(dy.shape), None, None


@triton.jit(do_not_specialize=["n_rows"])
def _fused_postnorm_res_fwd_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    n_rows,
    n_cols: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    offset = row * n_cols + cols

    x = tl.load(x_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(res_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / n_cols
    rstd = tl.rsqrt(mean_sq + eps)
    y = res + x * rstd * (1.0 + w)

    tl.store(y_ptr + offset, y.to(y_ptr.dtype.element_ty), mask=mask)
    tl.store(rstd_ptr + row, rstd)


class _FrozenWeightCenteredRMSNormAddFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        n_cols = orig_shape[-1]
        x_2d = x.contiguous().view(-1, n_cols)
        res_2d = residual.contiguous().view(-1, n_cols)
        n_rows = x_2d.shape[0]
        block_size = triton.next_power_of_2(n_cols)
        num_warps = _num_warps_for_block(block_size)

        y = torch.empty_like(x_2d)
        rstd = torch.empty(n_rows, device=x.device, dtype=torch.float32)
        _fused_postnorm_res_fwd_kernel[(n_rows,)](
            x_2d,
            res_2d,
            weight,
            y,
            rstd,
            n_rows,
            n_cols=n_cols,
            eps=eps,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
        ctx.save_for_backward(x_2d, weight, rstd)
        ctx.n_cols = n_cols
        ctx.block_size = block_size
        ctx.num_warps = num_warps
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None]:
        x_2d, weight, rstd = ctx.saved_tensors
        dy_2d = dy.contiguous().view(-1, ctx.n_cols)
        n_rows = dy_2d.shape[0]
        dx = torch.empty_like(x_2d)
        _centered_rmsnorm_bwd_dx_kernel[(n_rows,)](
            dy_2d,
            x_2d,
            weight,
            rstd,
            dx,
            n_rows,
            n_cols=ctx.n_cols,
            BLOCK_SIZE=ctx.block_size,
            num_warps=ctx.num_warps,
        )
        return dx.view(dy.shape), dy, None, None


def centered_rmsnorm_frozen_weight(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Apply ``x * rsqrt(mean(x^2) + eps) * (1 + weight)`` in one persistent Triton pass when ``weight`` is frozen."""
    return _FrozenWeightCenteredRMSNormFn.apply(x, weight, eps)


def centered_rmsnorm_add_frozen_weight(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """Apply ``residual + centered_rmsnorm(x, weight, eps)`` in one persistent Triton pass (new output tensor)."""
    return _FrozenWeightCenteredRMSNormAddFn.apply(x, residual, weight, eps)
