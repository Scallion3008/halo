"""Blackwell Triton channel-last backward kernel for depthwise causal Conv1d (width=4, SiLU) with native ``seq_idx``
document resets. Uses upstream ``causal_conv1d`` CUDA forward and replaces the register-bound (~201 regs/thr) CUDA
channel-last backward with a 64-register peeled shift-register Triton kernel for large token counts."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

try:
    from causal_conv1d.causal_conv1d_interface import causal_conv1d_fwd_function as _causal_conv1d_fwd_function
except ImportError:
    _causal_conv1d_fwd_function = None

_LOG2E = tl.constexpr(math.log2(math.e))
# Below 8192 tokens, upstream CUDA backward's single-kernel atomic weight reduction beats the two-kernel Triton sum.
_MIN_TRITON_BWD_TOKENS = 8192
_TILE_L = 128
_BLOCK_D = 256


@triton.jit(
    do_not_specialize=[
        "B",
        "L",
        "D",
        "n_l_tiles",
        "tile_l",
        "stride_xb",
        "stride_xl",
        "stride_dyb",
        "stride_dyl",
        "stride_dxb",
        "stride_dxl",
        "stride_wd",
        "stride_ww",
        "stride_sb",
        "stride_sl",
    ]
)
def _causal_conv1d_bwd_w4_silu_kernel(
    x_ptr,
    dy_ptr,
    w_ptr,
    bias_ptr,
    seq_idx_ptr,
    dx_ptr,
    dw_part_ptr,
    db_part_ptr,
    B,
    L,
    D,
    n_l_tiles,
    tile_l,
    stride_xb,
    stride_xl,
    stride_dyb,
    stride_dyl,
    stride_dxb,
    stride_dxl,
    stride_wd,
    stride_ww,
    stride_sb,
    stride_sl,
    HAS_BIAS: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    d_blk = tl.program_id(0).to(tl.int64)
    bl_tile = tl.program_id(1).to(tl.int64)
    b = bl_tile // n_l_tiles
    lt = bl_tile % n_l_tiles

    d_offs = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_offs < D
    dx_dtype = dx_ptr.dtype.element_ty

    w0 = tl.load(w_ptr + d_offs * stride_wd + 0 * stride_ww, mask=d_mask, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + d_offs * stride_wd + 1 * stride_ww, mask=d_mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + d_offs * stride_wd + 2 * stride_ww, mask=d_mask, other=0.0).to(tl.float32)
    w3 = tl.load(w_ptr + d_offs * stride_wd + 3 * stride_ww, mask=d_mask, other=0.0).to(tl.float32)
    bias = tl.load(bias_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32) if HAS_BIAS else 0.0

    t_start = lt * tile_l
    t_end = tl.minimum(t_start + tile_l, L)

    x_b = x_ptr + b * stride_xb + d_offs
    dy_b = dy_ptr + b * stride_dyb + d_offs
    dx_b = dx_ptr + b * stride_dxb + d_offs
    s_b = seq_idx_ptr + b * stride_sb

    x_m3 = tl.load(x_b + (t_start - 3) * stride_xl, mask=d_mask & (t_start >= 3), other=0.0)
    x_m2 = tl.load(x_b + (t_start - 2) * stride_xl, mask=d_mask & (t_start >= 2), other=0.0)
    x_m1 = tl.load(x_b + (t_start - 1) * stride_xl, mask=d_mask & (t_start >= 1), other=0.0)
    if HAS_SEQ_IDX:
        s_m3 = tl.load(s_b + (t_start - 3) * stride_sl, mask=(t_start >= 3), other=-1).to(tl.int32)
        s_m2 = tl.load(s_b + (t_start - 2) * stride_sl, mask=(t_start >= 2), other=-1).to(tl.int32)
        s_m1 = tl.load(s_b + (t_start - 1) * stride_sl, mask=(t_start >= 1), other=-1).to(tl.int32)
    else:
        s_m3 = 0
        s_m2 = 0
        s_m1 = 0

    du_m3 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    du_m2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    du_m1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    dw0 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    dw1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    dw2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    dw3 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    db = tl.zeros((BLOCK_D,), dtype=tl.float32)

    # Prologue: fill the 3-slot du shift register before emitting dx[t_start].
    pro_end = tl.minimum(t_start + 3, t_end)
    for t in range(t_start, pro_end):
        x_0 = tl.load(x_b + t * stride_xl, mask=d_mask, other=0.0)
        x0_f = x_0.to(tl.float32)
        if HAS_SEQ_IDX:
            s_0 = tl.load(s_b + t * stride_sl).to(tl.int32)
            xm1_v = tl.where((t >= 1) & (s_m1 == s_0), x_m1.to(tl.float32), 0.0)
            xm2_v = tl.where((t >= 2) & (s_m2 == s_0), x_m2.to(tl.float32), 0.0)
            xm3_v = tl.where((t >= 3) & (s_m3 == s_0), x_m3.to(tl.float32), 0.0)
        else:
            s_0 = 0
            xm1_v = tl.where(t >= 1, x_m1.to(tl.float32), 0.0)
            xm2_v = tl.where(t >= 2, x_m2.to(tl.float32), 0.0)
            xm3_v = tl.where(t >= 3, x_m3.to(tl.float32), 0.0)
        u = bias + w3 * x0_f + w2 * xm1_v + w1 * xm2_v + w0 * xm3_v
        sig = 1.0 / (1.0 + tl.math.exp2(-u * _LOG2E))
        dy_0 = tl.load(dy_b + t * stride_dyl, mask=d_mask, other=0.0).to(tl.float32)
        du_0 = dy_0 * sig * (1.0 + u * (1.0 - sig))
        dw3 += du_0 * x0_f
        dw2 += du_0 * xm1_v
        dw1 += du_0 * xm2_v
        dw0 += du_0 * xm3_v
        if HAS_BIAS:
            db += du_0
        x_m3, x_m2, x_m1 = x_m2, x_m1, x_0
        s_m3, s_m2, s_m1 = s_m2, s_m1, s_0
        du_m3, du_m2, du_m1 = du_m2, du_m1, du_0

    # Branchless interior loop: t in [t_start + 3, t_end), guaranteed t >= 3 and t < L.
    for t in range(pro_end, t_end):
        x_0 = tl.load(x_b + t * stride_xl, mask=d_mask, other=0.0)
        dy_0 = tl.load(dy_b + t * stride_dyl, mask=d_mask, other=0.0).to(tl.float32)
        x0_f = x_0.to(tl.float32)
        if HAS_SEQ_IDX:
            s_0 = tl.load(s_b + t * stride_sl).to(tl.int32)
            xm1_v = tl.where(s_m1 == s_0, x_m1.to(tl.float32), 0.0)
            xm2_v = tl.where(s_m2 == s_0, x_m2.to(tl.float32), 0.0)
            xm3_v = tl.where(s_m3 == s_0, x_m3.to(tl.float32), 0.0)
        else:
            s_0 = 0
            xm1_v = x_m1.to(tl.float32)
            xm2_v = x_m2.to(tl.float32)
            xm3_v = x_m3.to(tl.float32)
        u = bias + w3 * x0_f + w2 * xm1_v + w1 * xm2_v + w0 * xm3_v
        sig = 1.0 / (1.0 + tl.math.exp2(-u * _LOG2E))
        du_0 = dy_0 * sig * (1.0 + u * (1.0 - sig))
        dw3 += du_0 * x0_f
        dw2 += du_0 * xm1_v
        dw1 += du_0 * xm2_v
        dw0 += du_0 * xm3_v
        if HAS_BIAS:
            db += du_0
        if HAS_SEQ_IDX:
            dx_out = (
                w3 * du_m3
                + w2 * tl.where(s_m2 == s_m3, du_m2, 0.0)
                + w1 * tl.where(s_m1 == s_m3, du_m1, 0.0)
                + w0 * tl.where(s_0 == s_m3, du_0, 0.0)
            )
        else:
            dx_out = w3 * du_m3 + w2 * du_m2 + w1 * du_m1 + w0 * du_0
        tl.store(dx_b + (t - 3) * stride_dxl, dx_out.to(dx_dtype), mask=d_mask)
        x_m3, x_m2, x_m1 = x_m2, x_m1, x_0
        s_m3, s_m2, s_m1 = s_m2, s_m1, s_0
        du_m3, du_m2, du_m1 = du_m2, du_m1, du_0

    # Epilogue: 3 halo tokens to drain dx[t_end - 3 .. t_end - 1] without double-counting dw/db.
    for t in range(t_end, t_end + 3):
        in_L = t < L
        x_0 = tl.load(x_b + t * stride_xl, mask=d_mask & in_L, other=0.0)
        dy_0 = tl.load(dy_b + t * stride_dyl, mask=d_mask & in_L, other=0.0).to(tl.float32)
        x0_f = x_0.to(tl.float32)
        if HAS_SEQ_IDX:
            s_0 = tl.load(s_b + t * stride_sl, mask=in_L, other=-2).to(tl.int32)
            xm1_v = tl.where((t >= 1) & (s_m1 == s_0), x_m1.to(tl.float32), 0.0)
            xm2_v = tl.where((t >= 2) & (s_m2 == s_0), x_m2.to(tl.float32), 0.0)
            xm3_v = tl.where((t >= 3) & (s_m3 == s_0), x_m3.to(tl.float32), 0.0)
        else:
            s_0 = 0
            xm1_v = tl.where(t >= 1, x_m1.to(tl.float32), 0.0)
            xm2_v = tl.where(t >= 2, x_m2.to(tl.float32), 0.0)
            xm3_v = tl.where(t >= 3, x_m3.to(tl.float32), 0.0)
        u = bias + w3 * x0_f + w2 * xm1_v + w1 * xm2_v + w0 * xm3_v
        sig = 1.0 / (1.0 + tl.math.exp2(-u * _LOG2E))
        du_0 = tl.where(in_L, dy_0 * sig * (1.0 + u * (1.0 - sig)), 0.0)
        t_out = t - 3
        if t_out >= t_start:
            if HAS_SEQ_IDX:
                dm2 = (t_out + 1 < L) & (s_m2 == s_m3)
                dm1 = (t_out + 2 < L) & (s_m1 == s_m3)
                dm0 = (t_out + 3 < L) & (s_0 == s_m3)
            else:
                dm2 = t_out + 1 < L
                dm1 = t_out + 2 < L
                dm0 = t_out + 3 < L
            dx_out = (
                w3 * du_m3
                + w2 * tl.where(dm2, du_m2, 0.0)
                + w1 * tl.where(dm1, du_m1, 0.0)
                + w0 * tl.where(dm0, du_0, 0.0)
            )
            tl.store(dx_b + t_out * stride_dxl, dx_out.to(dx_dtype), mask=d_mask)
        x_m3, x_m2, x_m1 = x_m2, x_m1, x_0
        s_m3, s_m2, s_m1 = s_m2, s_m1, s_0
        du_m3, du_m2, du_m1 = du_m2, du_m1, du_0

    dw_base = bl_tile * (4 * D)
    tl.store(dw_part_ptr + dw_base + 0 * D + d_offs, dw0, mask=d_mask)
    tl.store(dw_part_ptr + dw_base + 1 * D + d_offs, dw1, mask=d_mask)
    tl.store(dw_part_ptr + dw_base + 2 * D + d_offs, dw2, mask=d_mask)
    tl.store(dw_part_ptr + dw_base + 3 * D + d_offs, dw3, mask=d_mask)
    if HAS_BIAS:
        tl.store(db_part_ptr + bl_tile * D + d_offs, db, mask=d_mask)


def causal_conv1d_bwd_w4_silu_triton(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    dout: torch.Tensor,
    seq_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run the Triton channel-last width=4 SiLU backward, returning ``(dx, dweight, dbias)``."""
    batch, dim, seqlen = x.shape
    if x.stride(1) != 1:
        x = x.transpose(1, 2).contiguous().transpose(1, 2)
    if dout.stride(1) != 1:
        dout = dout.transpose(1, 2).contiguous().transpose(1, 2)
    bias_c = bias.contiguous() if bias is not None else weight
    has_bias = bias is not None
    has_seq_idx = seq_idx is not None
    seq_t = seq_idx.contiguous() if has_seq_idx else weight

    dx = torch.empty((batch, seqlen, dim), device=x.device, dtype=x.dtype).transpose(1, 2)
    n_l_tiles = (seqlen + _TILE_L - 1) // _TILE_L
    total_tiles = batch * n_l_tiles
    dw_part = torch.empty((total_tiles, 4, dim), device=x.device, dtype=torch.float32)
    db_part = torch.empty((total_tiles, dim), device=x.device, dtype=torch.float32) if has_bias else dw_part

    _causal_conv1d_bwd_w4_silu_kernel[(triton.cdiv(dim, _BLOCK_D), total_tiles)](
        x,
        dout,
        weight,
        bias_c,
        seq_t,
        dx,
        dw_part,
        db_part,
        batch,
        seqlen,
        dim,
        n_l_tiles,
        _TILE_L,
        x.stride(0),
        x.stride(2),
        dout.stride(0),
        dout.stride(2),
        dx.stride(0),
        dx.stride(2),
        weight.stride(0),
        weight.stride(1),
        seq_t.stride(0) if has_seq_idx else 0,
        seq_t.stride(1) if has_seq_idx else 0,
        HAS_BIAS=has_bias,
        HAS_SEQ_IDX=has_seq_idx,
        BLOCK_D=_BLOCK_D,
        num_warps=4,
        maxnreg=64,
    )

    dweight = dw_part.sum(dim=0).transpose(0, 1).to(weight.dtype)
    dbias = db_part.sum(dim=0).to(bias.dtype) if has_bias else None
    return dx, dweight, dbias


class _CausalConv1dTritonBwdFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        seq_idx: torch.Tensor | None,
    ) -> torch.Tensor:
        if _causal_conv1d_fwd_function is None:
            raise RuntimeError("causal_conv1d package is required for causal_conv1d_fn_triton_bwd")
        if x.stride(1) != 1 and x.stride(2) != 1:
            x = x.contiguous()
        bias_c = bias.contiguous() if bias is not None else None
        seq_c = seq_idx.contiguous() if seq_idx is not None else None
        out = _causal_conv1d_fwd_function(x, weight, bias_c, seq_c, None, None, True)
        ctx.save_for_backward(x, weight, bias_c, seq_c)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dout: torch.Tensor):
        x, weight, bias, seq_idx = ctx.saved_tensors
        dx, dweight, dbias = causal_conv1d_bwd_w4_silu_triton(x, weight, bias, dout, seq_idx)
        return dx, dweight, dbias, None


def supports_triton_causal_conv1d_bwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    activation: str | None,
    *,
    initial_states: torch.Tensor | None = None,
    return_final_states: bool = False,
    final_states_out: torch.Tensor | None = None,
    min_tokens: int = _MIN_TRITON_BWD_TOKENS,
) -> bool:
    """Whether ``causal_conv1d_fn_triton_bwd`` applies and is faster than upstream CUDA backward."""
    if not x.is_cuda or x.ndim != 3 or x.numel() == 0 or _causal_conv1d_fwd_function is None:
        return False
    if x.stride(1) != 1 or x.shape[1] % 8 != 0 or weight.ndim != 2 or weight.shape[1] != 4:
        return False
    if activation not in ("silu", "swish"):
        return False
    if initial_states is not None or return_final_states or final_states_out is not None:
        return False
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    if not torch.is_grad_enabled() or not (x.requires_grad or weight.requires_grad):
        return False
    return x.shape[0] * x.shape[2] >= min_tokens


def causal_conv1d_fn_triton_bwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Channel-last width=4 SiLU causal conv1d using upstream CUDA forward and Triton backward."""
    return _CausalConv1dTritonBwdFunction.apply(x, weight, bias, seq_idx)
