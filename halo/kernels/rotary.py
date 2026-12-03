"""Fused Blackwell Triton RoPE for full and partial ``rotate_half`` layouts, supporting single-tensor (Gemma 4)
and fused query/key pairs in one launch per direction without ``torch.cat``."""

from __future__ import annotations

import inspect
import logging
from collections.abc import Callable

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag

logger = logging.getLogger(__name__)

_SUPPORTED_DTYPES = frozenset({torch.bfloat16, torch.float16, torch.float32})
_MAX_HALF_DIM = 1024
_MAX_PASS_DIM = 1024
_BLOCK_H = 4
_PROBE_ATOL = 1e-6
_PROBE_RTOL = 1e-6


def fused_rope_enabled() -> bool:
    """Whether the fused Triton RoPE runs on CUDA (``HALO_FUSED_ROPE``, default on)."""
    return env_flag("HALO_FUSED_ROPE", True)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def eager_apply_rotary_pos_emb_single(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> torch.Tensor:
    """Reference PyTorch single-tensor ``rotate_half`` RoPE, supporting both full and partial rotary widths."""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    rot_dim = cos.shape[-1]
    if rot_dim == x.shape[-1]:
        return (x * cos) + (_rotate_half(x) * sin)
    x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
    out_rot = (x_rot * cos) + (_rotate_half(x_rot) * sin)
    return torch.cat((out_rot, x_pass.to(out_rot.dtype)), dim=-1)


def eager_apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference PyTorch query/key ``rotate_half`` RoPE, supporting both full and partial rotary widths."""
    return (
        eager_apply_rotary_pos_emb_single(q, cos, sin, unsqueeze_dim=unsqueeze_dim),
        eager_apply_rotary_pos_emb_single(k, cos, sin, unsqueeze_dim=unsqueeze_dim),
    )


def _ensure_unit_last_stride(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


def _layout_dims_and_strides(tensor: torch.Tensor, unsqueeze_dim: int) -> tuple[int, int, int, int, int, int, int]:
    """``(B, S, H, D, stride_b, stride_s, stride_h)`` for ``unsqueeze_dim`` 1 (BHSD) or 2 (BSHD)."""
    if unsqueeze_dim == 1:
        b, h, s, d = tensor.shape
        return b, s, h, d, tensor.stride(0), tensor.stride(2), tensor.stride(1)
    b, s, h, d = tensor.shape
    return b, s, h, d, tensor.stride(0), tensor.stride(1), tensor.stride(2)


def _can_use_fused_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int) -> bool:
    if not (fused_rope_enabled() and x.is_cuda and cos.is_cuda and sin.is_cuda):
        return False
    if cos.requires_grad or sin.requires_grad:
        return False
    if unsqueeze_dim not in (1, 2) or x.ndim != 4 or cos.ndim != 3 or sin.ndim != 3:
        return False
    if cos.shape != sin.shape:
        return False
    if x.dtype not in _SUPPORTED_DTYPES or cos.dtype not in _SUPPORTED_DTYPES or sin.dtype not in _SUPPORTED_DTYPES:
        return False
    b, s, _, d, _, _, _ = _layout_dims_and_strides(x, unsqueeze_dim)
    rot_dim = cos.shape[-1]
    if cos.shape[0] not in (1, b) or cos.shape[1] != s:
        return False
    if rot_dim < 2 or (rot_dim % 2) != 0 or rot_dim > d:
        return False
    return (rot_dim // 2) <= _MAX_HALF_DIM and (d - rot_dim) <= _MAX_PASS_DIM


def _can_use_fused_pair(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int
) -> bool:
    if not (_can_use_fused_single(q, cos, sin, unsqueeze_dim) and _can_use_fused_single(k, cos, sin, unsqueeze_dim)):
        return False
    if q.dtype != k.dtype or q.shape[-1] != k.shape[-1]:
        return False
    qb, qs, _, _, _, _, _ = _layout_dims_and_strides(q, unsqueeze_dim)
    kb, ks, _, _, _, _, _ = _layout_dims_and_strides(k, unsqueeze_dim)
    return qb == kb and qs == ks


def _rope_tile_config(half_dim: int, pass_dim: int) -> tuple[int, int, int]:
    """``(BLOCK_HALF, BLOCK_PASS, num_warps)`` keyed only on rotary/pass widths."""
    block_half = max(16, triton.next_power_of_2(half_dim))
    block_pass = max(16, triton.next_power_of_2(pass_dim)) if pass_dim > 0 else 16
    num_warps = 4 if max(block_half, block_pass) <= 256 else 8
    return block_half, block_pass, num_warps


@triton.jit
def _cast_rtne(x, dtype: tl.constexpr):
    if dtype == tl.float32:
        return x.to(tl.float32)
    return x.to(dtype, fp_downcast_rounding="rtne")


@triton.jit
def _add_no_fma(a, b):
    # Separate-round fp32 add: prevents LLVM/NVPTX from contracting ``bf16(x1 * c1) + bf16(...)``
    # into ``fma.rn.bf16``, keeping both forward and backward bitwise-identical to eager PyTorch.
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;",
        "=f,f,f",
        [a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _sub_no_fma(a, b):
    return tl.inline_asm_elementwise(
        "sub.rn.f32 $0, $1, $2;",
        "=f,f,f",
        [a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "n_heads",
        "half_dim",
        "pass_dim",
        "x_stride_b",
        "x_stride_s",
        "x_stride_h",
        "y_stride_b",
        "y_stride_s",
        "y_stride_h",
        "cos_stride_b",
        "cos_stride_s",
        "sin_stride_b",
        "sin_stride_s",
    ]
)
def _rope_single_kernel(
    x_ptr,
    cos_ptr,
    sin_ptr,
    y_ptr,
    seq_len,
    n_heads,
    half_dim,
    pass_dim,
    x_stride_b,
    x_stride_s,
    x_stride_h,
    y_stride_b,
    y_stride_s,
    y_stride_h,
    cos_stride_b,
    cos_stride_s,
    sin_stride_b,
    sin_stride_s,
    HAS_PASS: tl.constexpr,
    IS_BACKWARD: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    BLOCK_PASS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    b = bs // seq_len
    s = bs - b * seq_len
    h0 = tl.program_id(1).to(tl.int64) * BLOCK_H

    half_offs = tl.arange(0, BLOCK_HALF)
    half_mask = half_offs < half_dim

    cos_base = b * cos_stride_b + s * cos_stride_s
    sin_base = b * sin_stride_b + s * sin_stride_s
    c1 = tl.load(cos_ptr + cos_base + half_offs, mask=half_mask, other=0.0).to(tl.float32)
    c2 = tl.load(cos_ptr + cos_base + half_dim + half_offs, mask=half_mask, other=0.0).to(tl.float32)
    s1 = tl.load(sin_ptr + sin_base + half_offs, mask=half_mask, other=0.0).to(tl.float32)
    s2 = tl.load(sin_ptr + sin_base + half_dim + half_offs, mask=half_mask, other=0.0).to(tl.float32)

    if HAS_PASS:
        pass_offs = tl.arange(0, BLOCK_PASS)
        pass_mask = pass_offs < pass_dim
        rot_dim = 2 * half_dim

    x_bs = b * x_stride_b + s * x_stride_s
    y_bs = b * y_stride_b + s * y_stride_s

    term_ty = x_ptr.dtype.element_ty if IS_BACKWARD else y_ptr.dtype.element_ty
    for h_off in tl.static_range(BLOCK_H):
        h = h0 + h_off
        if h < n_heads:
            x_base = x_bs + h * x_stride_h
            y_base = y_bs + h * y_stride_h
            x1 = tl.load(x_ptr + x_base + half_offs, mask=half_mask, other=0.0).to(tl.float32)
            x2 = tl.load(x_ptr + x_base + half_dim + half_offs, mask=half_mask, other=0.0).to(tl.float32)
            if IS_BACKWARD:
                y1 = _add_no_fma(
                    _cast_rtne(x1 * c1, term_ty).to(tl.float32), _cast_rtne(x2 * s2, term_ty).to(tl.float32)
                )
                y2 = _sub_no_fma(
                    _cast_rtne(x2 * c2, term_ty).to(tl.float32), _cast_rtne(x1 * s1, term_ty).to(tl.float32)
                )
            else:
                y1 = _sub_no_fma(
                    _cast_rtne(x1 * c1, term_ty).to(tl.float32), _cast_rtne(x2 * s1, term_ty).to(tl.float32)
                )
                y2 = _add_no_fma(
                    _cast_rtne(x2 * c2, term_ty).to(tl.float32), _cast_rtne(x1 * s2, term_ty).to(tl.float32)
                )
            tl.store(y_ptr + y_base + half_offs, _cast_rtne(y1, y_ptr.dtype.element_ty), mask=half_mask)
            tl.store(y_ptr + y_base + half_dim + half_offs, _cast_rtne(y2, y_ptr.dtype.element_ty), mask=half_mask)
            if HAS_PASS:
                p = tl.load(x_ptr + x_base + rot_dim + pass_offs, mask=pass_mask, other=0.0)
                tl.store(y_ptr + y_base + rot_dim + pass_offs, p.to(y_ptr.dtype.element_ty), mask=pass_mask)


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "n_q_heads",
        "n_k_heads",
        "q_head_blocks",
        "half_dim",
        "pass_dim",
        "q_stride_b",
        "q_stride_s",
        "q_stride_h",
        "k_stride_b",
        "k_stride_s",
        "k_stride_h",
        "oq_stride_b",
        "oq_stride_s",
        "oq_stride_h",
        "ok_stride_b",
        "ok_stride_s",
        "ok_stride_h",
        "cos_stride_b",
        "cos_stride_s",
        "sin_stride_b",
        "sin_stride_s",
    ]
)
def _rope_qk_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    oq_ptr,
    ok_ptr,
    seq_len,
    n_q_heads,
    n_k_heads,
    q_head_blocks,
    half_dim,
    pass_dim,
    q_stride_b,
    q_stride_s,
    q_stride_h,
    k_stride_b,
    k_stride_s,
    k_stride_h,
    oq_stride_b,
    oq_stride_s,
    oq_stride_h,
    ok_stride_b,
    ok_stride_s,
    ok_stride_h,
    cos_stride_b,
    cos_stride_s,
    sin_stride_b,
    sin_stride_s,
    HAS_PASS: tl.constexpr,
    IS_BACKWARD: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    BLOCK_PASS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    b = bs // seq_len
    s = bs - b * seq_len
    pid_h = tl.program_id(1)

    half_offs = tl.arange(0, BLOCK_HALF)
    half_mask = half_offs < half_dim

    cos_base = b * cos_stride_b + s * cos_stride_s
    sin_base = b * sin_stride_b + s * sin_stride_s
    c1 = tl.load(cos_ptr + cos_base + half_offs, mask=half_mask, other=0.0).to(tl.float32)
    c2 = tl.load(cos_ptr + cos_base + half_dim + half_offs, mask=half_mask, other=0.0).to(tl.float32)
    s1 = tl.load(sin_ptr + sin_base + half_offs, mask=half_mask, other=0.0).to(tl.float32)
    s2 = tl.load(sin_ptr + sin_base + half_dim + half_offs, mask=half_mask, other=0.0).to(tl.float32)

    if HAS_PASS:
        pass_offs = tl.arange(0, BLOCK_PASS)
        pass_mask = pass_offs < pass_dim
        rot_dim = 2 * half_dim

    q_term_ty = q_ptr.dtype.element_ty if IS_BACKWARD else oq_ptr.dtype.element_ty
    k_term_ty = k_ptr.dtype.element_ty if IS_BACKWARD else ok_ptr.dtype.element_ty

    if pid_h < q_head_blocks:
        h0 = pid_h.to(tl.int64) * BLOCK_H
        x_bs = b * q_stride_b + s * q_stride_s
        y_bs = b * oq_stride_b + s * oq_stride_s
        for h_off in tl.static_range(BLOCK_H):
            h = h0 + h_off
            if h < n_q_heads:
                x_base = x_bs + h * q_stride_h
                y_base = y_bs + h * oq_stride_h
                x1 = tl.load(q_ptr + x_base + half_offs, mask=half_mask, other=0.0).to(tl.float32)
                x2 = tl.load(q_ptr + x_base + half_dim + half_offs, mask=half_mask, other=0.0).to(tl.float32)
                if IS_BACKWARD:
                    y1 = _add_no_fma(
                        _cast_rtne(x1 * c1, q_term_ty).to(tl.float32), _cast_rtne(x2 * s2, q_term_ty).to(tl.float32)
                    )
                    y2 = _sub_no_fma(
                        _cast_rtne(x2 * c2, q_term_ty).to(tl.float32), _cast_rtne(x1 * s1, q_term_ty).to(tl.float32)
                    )
                else:
                    y1 = _sub_no_fma(
                        _cast_rtne(x1 * c1, q_term_ty).to(tl.float32), _cast_rtne(x2 * s1, q_term_ty).to(tl.float32)
                    )
                    y2 = _add_no_fma(
                        _cast_rtne(x2 * c2, q_term_ty).to(tl.float32), _cast_rtne(x1 * s2, q_term_ty).to(tl.float32)
                    )
                tl.store(oq_ptr + y_base + half_offs, _cast_rtne(y1, oq_ptr.dtype.element_ty), mask=half_mask)
                tl.store(
                    oq_ptr + y_base + half_dim + half_offs, _cast_rtne(y2, oq_ptr.dtype.element_ty), mask=half_mask
                )
                if HAS_PASS:
                    p = tl.load(q_ptr + x_base + rot_dim + pass_offs, mask=pass_mask, other=0.0)
                    tl.store(oq_ptr + y_base + rot_dim + pass_offs, p.to(oq_ptr.dtype.element_ty), mask=pass_mask)
    else:
        h0 = (pid_h - q_head_blocks).to(tl.int64) * BLOCK_H
        x_bs = b * k_stride_b + s * k_stride_s
        y_bs = b * ok_stride_b + s * ok_stride_s
        for h_off in tl.static_range(BLOCK_H):
            h = h0 + h_off
            if h < n_k_heads:
                x_base = x_bs + h * k_stride_h
                y_base = y_bs + h * ok_stride_h
                x1 = tl.load(k_ptr + x_base + half_offs, mask=half_mask, other=0.0).to(tl.float32)
                x2 = tl.load(k_ptr + x_base + half_dim + half_offs, mask=half_mask, other=0.0).to(tl.float32)
                if IS_BACKWARD:
                    y1 = _add_no_fma(
                        _cast_rtne(x1 * c1, k_term_ty).to(tl.float32), _cast_rtne(x2 * s2, k_term_ty).to(tl.float32)
                    )
                    y2 = _sub_no_fma(
                        _cast_rtne(x2 * c2, k_term_ty).to(tl.float32), _cast_rtne(x1 * s1, k_term_ty).to(tl.float32)
                    )
                else:
                    y1 = _sub_no_fma(
                        _cast_rtne(x1 * c1, k_term_ty).to(tl.float32), _cast_rtne(x2 * s1, k_term_ty).to(tl.float32)
                    )
                    y2 = _add_no_fma(
                        _cast_rtne(x2 * c2, k_term_ty).to(tl.float32), _cast_rtne(x1 * s2, k_term_ty).to(tl.float32)
                    )
                tl.store(ok_ptr + y_base + half_offs, _cast_rtne(y1, ok_ptr.dtype.element_ty), mask=half_mask)
                tl.store(
                    ok_ptr + y_base + half_dim + half_offs, _cast_rtne(y2, ok_ptr.dtype.element_ty), mask=half_mask
                )
                if HAS_PASS:
                    p = tl.load(k_ptr + x_base + rot_dim + pass_offs, mask=pass_mask, other=0.0)
                    tl.store(ok_ptr + y_base + rot_dim + pass_offs, p.to(ok_ptr.dtype.element_ty), mask=pass_mask)


def _launch_rope_single(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    out: torch.Tensor,
    *,
    unsqueeze_dim: int,
    is_backward: bool,
) -> None:
    b, s, h, d, x_sb, x_ss, x_sh = _layout_dims_and_strides(x, unsqueeze_dim)
    _, _, _, _, y_sb, y_ss, y_sh = _layout_dims_and_strides(out, unsqueeze_dim)
    if b == 0 or s == 0 or h == 0:
        return
    rot_dim = cos.shape[-1]
    half_dim = rot_dim // 2
    pass_dim = d - rot_dim
    cos_sb = 0 if cos.shape[0] == 1 else cos.stride(0)
    sin_sb = 0 if sin.shape[0] == 1 else sin.stride(0)
    block_half, block_pass, num_warps = _rope_tile_config(half_dim, pass_dim)
    grid = (b * s, triton.cdiv(h, _BLOCK_H))
    _rope_single_kernel[grid](
        x,
        cos,
        sin,
        out,
        s,
        h,
        half_dim,
        pass_dim,
        x_sb,
        x_ss,
        x_sh,
        y_sb,
        y_ss,
        y_sh,
        cos_sb,
        cos.stride(1),
        sin_sb,
        sin.stride(1),
        HAS_PASS=pass_dim > 0,
        IS_BACKWARD=is_backward,
        BLOCK_HALF=block_half,
        BLOCK_PASS=block_pass,
        BLOCK_H=_BLOCK_H,
        num_warps=num_warps,
    )


def _launch_rope_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    oq: torch.Tensor,
    ok: torch.Tensor,
    *,
    unsqueeze_dim: int,
    is_backward: bool,
) -> None:
    b, s, hq, d, q_sb, q_ss, q_sh = _layout_dims_and_strides(q, unsqueeze_dim)
    _, _, hk, _, k_sb, k_ss, k_sh = _layout_dims_and_strides(k, unsqueeze_dim)
    _, _, _, _, oq_sb, oq_ss, oq_sh = _layout_dims_and_strides(oq, unsqueeze_dim)
    _, _, _, _, ok_sb, ok_ss, ok_sh = _layout_dims_and_strides(ok, unsqueeze_dim)
    if b == 0 or s == 0 or (hq == 0 and hk == 0):
        return
    rot_dim = cos.shape[-1]
    half_dim = rot_dim // 2
    pass_dim = d - rot_dim
    cos_sb = 0 if cos.shape[0] == 1 else cos.stride(0)
    sin_sb = 0 if sin.shape[0] == 1 else sin.stride(0)
    block_half, block_pass, num_warps = _rope_tile_config(half_dim, pass_dim)
    q_blocks = triton.cdiv(hq, _BLOCK_H)
    k_blocks = triton.cdiv(hk, _BLOCK_H)
    grid = (b * s, q_blocks + k_blocks)
    _rope_qk_kernel[grid](
        q,
        k,
        cos,
        sin,
        oq,
        ok,
        s,
        hq,
        hk,
        q_blocks,
        half_dim,
        pass_dim,
        q_sb,
        q_ss,
        q_sh,
        k_sb,
        k_ss,
        k_sh,
        oq_sb,
        oq_ss,
        oq_sh,
        ok_sb,
        ok_ss,
        ok_sh,
        cos_sb,
        cos.stride(1),
        sin_sb,
        sin.stride(1),
        HAS_PASS=pass_dim > 0,
        IS_BACKWARD=is_backward,
        BLOCK_HALF=block_half,
        BLOCK_PASS=block_pass,
        BLOCK_H=_BLOCK_H,
        num_warps=num_warps,
    )


class _FusedRoPESingle(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int) -> torch.Tensor:
        x_in = _ensure_unit_last_stride(x)
        cos_in = _ensure_unit_last_stride(cos)
        sin_in = _ensure_unit_last_stride(sin)
        out_dtype = torch.promote_types(torch.promote_types(x_in.dtype, cos_in.dtype), sin_in.dtype)
        out = torch.empty(x_in.shape, device=x_in.device, dtype=out_dtype)
        _launch_rope_single(x_in, cos_in, sin_in, out, unsqueeze_dim=unsqueeze_dim, is_backward=False)
        ctx.save_for_backward(cos_in, sin_in)
        ctx.unsqueeze_dim = unsqueeze_dim
        ctx.x_dtype = x_in.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        if grad_out is None or not ctx.needs_input_grad[0]:
            return None, None, None, None
        cos_in, sin_in = ctx.saved_tensors
        dy = _ensure_unit_last_stride(grad_out)
        dx = torch.empty(dy.shape, device=dy.device, dtype=ctx.x_dtype)
        _launch_rope_single(dy, cos_in, sin_in, dx, unsqueeze_dim=ctx.unsqueeze_dim, is_backward=True)
        return dx, None, None, None


class _FusedRoPEPair(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_in = _ensure_unit_last_stride(q)
        k_in = _ensure_unit_last_stride(k)
        cos_in = _ensure_unit_last_stride(cos)
        sin_in = _ensure_unit_last_stride(sin)
        out_dtype = torch.promote_types(torch.promote_types(q_in.dtype, cos_in.dtype), sin_in.dtype)
        oq = torch.empty(q_in.shape, device=q_in.device, dtype=out_dtype)
        ok = torch.empty(k_in.shape, device=k_in.device, dtype=out_dtype)
        _launch_rope_qk(q_in, k_in, cos_in, sin_in, oq, ok, unsqueeze_dim=unsqueeze_dim, is_backward=False)
        ctx.save_for_backward(cos_in, sin_in)
        ctx.unsqueeze_dim = unsqueeze_dim
        ctx.q_dtype = q_in.dtype
        ctx.k_dtype = k_in.dtype
        return oq, ok

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q: torch.Tensor | None, grad_k: torch.Tensor | None):
        cos_in, sin_in = ctx.saved_tensors
        needs_dq = ctx.needs_input_grad[0] and grad_q is not None
        needs_dk = ctx.needs_input_grad[1] and grad_k is not None
        dq = dk = None
        if needs_dq and needs_dk:
            dy_q = _ensure_unit_last_stride(grad_q)
            dy_k = _ensure_unit_last_stride(grad_k)
            dq = torch.empty(dy_q.shape, device=dy_q.device, dtype=ctx.q_dtype)
            dk = torch.empty(dy_k.shape, device=dy_k.device, dtype=ctx.k_dtype)
            _launch_rope_qk(dy_q, dy_k, cos_in, sin_in, dq, dk, unsqueeze_dim=ctx.unsqueeze_dim, is_backward=True)
        elif needs_dq:
            dy_q = _ensure_unit_last_stride(grad_q)
            dq = torch.empty(dy_q.shape, device=dy_q.device, dtype=ctx.q_dtype)
            _launch_rope_single(dy_q, cos_in, sin_in, dq, unsqueeze_dim=ctx.unsqueeze_dim, is_backward=True)
        elif needs_dk:
            dy_k = _ensure_unit_last_stride(grad_k)
            dk = torch.empty(dy_k.shape, device=dy_k.device, dtype=ctx.k_dtype)
            _launch_rope_single(dy_k, cos_in, sin_in, dk, unsqueeze_dim=ctx.unsqueeze_dim, is_backward=True)
        return dq, dk, None, None, None


def fused_apply_rotary_pos_emb_single(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> torch.Tensor:
    """Single-tensor full/partial ``rotate_half`` RoPE via Triton on CUDA (eager fallback elsewhere)."""
    if _can_use_fused_single(x, cos, sin, unsqueeze_dim):
        return _FusedRoPESingle.apply(x, cos, sin, unsqueeze_dim)
    return eager_apply_rotary_pos_emb_single(x, cos, sin, unsqueeze_dim=unsqueeze_dim)


def fused_apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Query/key full/partial ``rotate_half`` RoPE fused into one Triton launch on CUDA (eager fallback elsewhere)."""
    if _can_use_fused_pair(q, k, cos, sin, unsqueeze_dim):
        return _FusedRoPEPair.apply(q, k, cos, sin, unsqueeze_dim)
    return eager_apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)


def _fused_apply_rotary_pos_emb_with_position_ids(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor | None = None,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    del position_ids
    return fused_apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)


def _probe_tensors() -> tuple[torch.Tensor, ...]:
    """Deterministic CPU fp32 tensors that never touch global RNG and work inside meta-device scopes."""
    angles = torch.arange(1, 13, dtype=torch.float32, device="cpu").view(1, 3, 4) * 0.37
    cos_full = torch.cat((angles.cos(), angles.cos()), dim=-1)
    sin_full = torch.cat((angles.sin(), angles.sin()), dim=-1)
    angles_part = angles[..., :2]
    cos_part = torch.cat((angles_part.cos(), angles_part.cos()), dim=-1)
    sin_part = torch.cat((angles_part.sin(), angles_part.sin()), dim=-1)
    q_bhsd = torch.sin(torch.arange(1, 49, dtype=torch.float32, device="cpu")).view(1, 2, 3, 8)
    k_bhsd = torch.cos(torch.arange(1, 25, dtype=torch.float32, device="cpu")).view(1, 1, 3, 8)
    q_bshd = q_bhsd.transpose(1, 2).contiguous()
    k_bshd = k_bhsd.transpose(1, 2).contiguous()
    return q_bhsd, k_bhsd, q_bshd, k_bshd, cos_full, sin_full, cos_part, sin_part


def _tensors_match(actual: object, expected: torch.Tensor) -> bool:
    return (
        isinstance(actual, torch.Tensor)
        and actual.shape == expected.shape
        and actual.dtype == expected.dtype
        and torch.allclose(actual, expected, atol=_PROBE_ATOL, rtol=_PROBE_RTOL)
    )


def _probe_single_rope(original_fn: Callable) -> bool:
    q_bhsd, _, q_bshd, _, cos_full, sin_full, cos_part, sin_part = _probe_tensors()
    with torch.no_grad():
        for x, ud in ((q_bhsd, 1), (q_bshd, 2)):
            expected = eager_apply_rotary_pos_emb_single(x, cos_full, sin_full, unsqueeze_dim=ud)
            if not _tensors_match(original_fn(x, cos_full, sin_full, unsqueeze_dim=ud), expected):
                return False
        try:
            got_part = original_fn(q_bhsd, cos_part, sin_part, unsqueeze_dim=1)
        except (RuntimeError, ValueError, IndexError):
            return True
        expected_part = eager_apply_rotary_pos_emb_single(q_bhsd, cos_part, sin_part, unsqueeze_dim=1)
        return _tensors_match(got_part, expected_part)


def _probe_pair_rope(original_fn: Callable) -> bool:
    q_bhsd, k_bhsd, q_bshd, k_bshd, cos_full, sin_full, cos_part, sin_part = _probe_tensors()
    with torch.no_grad():
        for q, k, ud in ((q_bhsd, k_bhsd, 1), (q_bshd, k_bshd, 2)):
            exp_q, exp_k = eager_apply_rotary_pos_emb(q, k, cos_full, sin_full, unsqueeze_dim=ud)
            got = original_fn(q, k, cos_full, sin_full, unsqueeze_dim=ud)
            if not (
                isinstance(got, tuple)
                and len(got) == 2
                and _tensors_match(got[0], exp_q)
                and _tensors_match(got[1], exp_k)
            ):
                return False
        try:
            got_part = original_fn(q_bhsd, k_bhsd, cos_part, sin_part, unsqueeze_dim=1)
        except (RuntimeError, ValueError, IndexError):
            return True
        exp_pq, exp_pk = eager_apply_rotary_pos_emb(q_bhsd, k_bhsd, cos_part, sin_part, unsqueeze_dim=1)
        return (
            isinstance(got_part, tuple)
            and len(got_part) == 2
            and _tensors_match(got_part[0], exp_pq)
            and _tensors_match(got_part[1], exp_pk)
        )


def resolve_fused_rope(original_fn: object) -> Callable | None:
    """The fused RoPE callable reproducing ``original_fn`` (single-tensor or query/key full/partial ``rotate_half``),
    or ``None`` if ``original_fn`` computes another rotary (interleaved, half-width full, scaled)."""
    if not callable(original_fn) or original_fn in (
        fused_apply_rotary_pos_emb,
        fused_apply_rotary_pos_emb_single,
        _fused_apply_rotary_pos_emb_with_position_ids,
    ):
        return None
    try:
        params = list(inspect.signature(original_fn).parameters.values())
    except (TypeError, ValueError):
        return None
    pos_params = [
        p for p in params if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    required = [p for p in pos_params if p.default is inspect.Parameter.empty]
    accepts_unsqueeze = any(p.name == "unsqueeze_dim" or p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    if not accepts_unsqueeze:
        return None
    try:
        if len(required) == 3:
            return fused_apply_rotary_pos_emb_single if _probe_single_rope(original_fn) else None
        if len(required) == 4:
            if not _probe_pair_rope(original_fn):
                return None
            if len(pos_params) >= 5 and pos_params[4].name == "position_ids":
                q_bhsd, k_bhsd, _, _, cos_full, sin_full, _, _ = _probe_tensors()
                dummy_pos = torch.zeros((1, 3), dtype=torch.long, device="cpu")
                with torch.no_grad():
                    exp_q, exp_k = eager_apply_rotary_pos_emb(q_bhsd, k_bhsd, cos_full, sin_full, unsqueeze_dim=1)
                    got = original_fn(q_bhsd, k_bhsd, cos_full, sin_full, position_ids=dummy_pos, unsqueeze_dim=1)
                if not (
                    isinstance(got, tuple)
                    and len(got) == 2
                    and _tensors_match(got[0], exp_q)
                    and _tensors_match(got[1], exp_k)
                ):
                    return None
                return _fused_apply_rotary_pos_emb_with_position_ids
            return fused_apply_rotary_pos_emb
    except Exception:
        logger.debug("Rotary function %r failed behavioral probe; keeping eager.", original_fn, exc_info=True)
    return None
