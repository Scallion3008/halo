"""One Triton launch per direction for a weighted query/key RMSNorm over the head dim followed by RoPE, as an autograd
function. Sequence length, batch and layout are runtime arguments, so one binary per dtype and head dim serves every
row; the norm weights' gradient is summed from per-program partials with no atomic, so a run is repeatable."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# Tokens one program normalizes and rotates.
_BLOCK_TOKENS = 8

_FWD_RUNTIME_INTS = ["tokens", "seq_len", "q_heads", "k_heads", "oq_sb", "oq_sh", "oq_ss", "ok_sb", "ok_sh", "ok_ss"]
_BWD_RUNTIME_INTS = ["tokens", "seq_len", "q_heads", "k_heads", "dq_sb", "dq_sh", "dq_ss", "dk_sb", "dk_sh", "dk_ss"]
_TABLE_RUNTIME_INTS = ["cos_sb", "cos_ss", "sin_sb", "sin_ss"]
_FWD_POINTERS = ["q_ptr", "k_ptr", "wq_ptr", "wk_ptr", "cos_ptr", "sin_ptr", "oq_ptr", "ok_ptr", "rstd_ptr"]
_BWD_POINTERS = ["dq_ptr", "dk_ptr", "q_ptr", "k_ptr", "wq_ptr", "wk_ptr", "cos_ptr", "sin_ptr", "rstd_ptr"]
_BWD_OUTPUT_POINTERS = ["dxq_ptr", "dxk_ptr", "dw_ptr"]


@triton.jit
def _program_cells(tokens, seq_len, HALF_D: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_HALF: tl.constexpr):
    t = tl.program_id(0) * BLOCK_S + tl.arange(0, BLOCK_S)
    in_token = t < tokens
    d = tl.arange(0, BLOCK_HALF)
    in_dim = d < HALF_D
    b = t // seq_len
    return t, b, t - b * seq_len, d, in_token, in_dim, in_token[:, None] & in_dim[None, :]


@triton.jit
def _rope_tables(cos_ptr, sin_ptr, b, s, d, in_cell, cos_sb, cos_ss, sin_sb, sin_ss, HALF_D: tl.constexpr):
    cos_cells = (b * cos_sb + s * cos_ss)[:, None] + d[None, :]
    sin_cells = (b * sin_sb + s * sin_ss)[:, None] + d[None, :]
    c1 = tl.load(cos_ptr + cos_cells, mask=in_cell, other=0.0).to(tl.float32)
    c2 = tl.load(cos_ptr + cos_cells + HALF_D, mask=in_cell, other=0.0).to(tl.float32)
    s1 = tl.load(sin_ptr + sin_cells, mask=in_cell, other=0.0).to(tl.float32)
    s2 = tl.load(sin_ptr + sin_cells + HALF_D, mask=in_cell, other=0.0).to(tl.float32)
    return c1, c2, s1, s2


@triton.jit
def _load_halves(ptr, cells, in_cell, HALF_D: tl.constexpr):
    low = tl.load(ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    high = tl.load(ptr + cells + HALF_D, mask=in_cell, other=0.0).to(tl.float32)
    return low, high


@triton.jit
def _store_halves(ptr, cells, low, high, in_cell, HALF_D: tl.constexpr):
    tl.store(ptr + cells, low.to(ptr.dtype.element_ty), mask=in_cell)
    tl.store(ptr + cells + HALF_D, high.to(ptr.dtype.element_ty), mask=in_cell)


@triton.jit
def _head_fwd(
    x_ptr,
    w_ptr,
    out_ptr,
    rstd_ptr,
    x_rows,
    out_rows,
    rstd_rows,
    c1,
    c2,
    s1,
    s2,
    d,
    in_token,
    in_dim,
    in_cell,
    eps: tl.constexpr,
    HALF_D: tl.constexpr,
    FULL_D: tl.constexpr,
):
    x1, x2 = _load_halves(x_ptr, x_rows[:, None] + d[None, :], in_cell, HALF_D)
    w1, w2 = _load_halves(w_ptr, d, in_dim, HALF_D)
    rstd = tl.rsqrt(tl.sum(x1 * x1 + x2 * x2, axis=1) / FULL_D + eps)
    u1 = (x1 * rstd[:, None]) * w1[None, :]
    u2 = (x2 * rstd[:, None]) * w2[None, :]
    # rotate_half(u) = cat(-u2, u1).
    _store_halves(out_ptr, out_rows[:, None] + d[None, :], u1 * c1 - u2 * s1, u2 * c2 + u1 * s2, in_cell, HALF_D)
    tl.store(rstd_ptr + rstd_rows, rstd, mask=in_token)


@triton.jit
def _head_bwd(
    dy_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    dw_ptr,
    dy_rows,
    x_rows,
    rstd_rows,
    dw_row,
    c1,
    c2,
    s1,
    s2,
    d,
    in_token,
    in_dim,
    in_cell,
    HALF_D: tl.constexpr,
    FULL_D: tl.constexpr,
):
    # With xh = x * r, r = rsqrt(mean(x^2) + eps) and u = w * xh: dw = sum(du * xh) and
    # dx = r * (du * w - xh * mean(du * w * xh)).
    x_cells = x_rows[:, None] + d[None, :]
    x1, x2 = _load_halves(x_ptr, x_cells, in_cell, HALF_D)
    dy1, dy2 = _load_halves(dy_ptr, dy_rows[:, None] + d[None, :], in_cell, HALF_D)
    w1, w2 = _load_halves(w_ptr, d, in_dim, HALF_D)
    rstd = tl.load(rstd_ptr + rstd_rows, mask=in_token, other=0.0)[:, None]
    du1 = dy1 * c1 + dy2 * s2
    du2 = dy2 * c2 - dy1 * s1
    xh1 = x1 * rstd
    xh2 = x2 * rstd
    tl.store(dw_ptr + dw_row + d, tl.sum(du1 * xh1, axis=0), mask=in_dim)
    tl.store(dw_ptr + dw_row + d + HALF_D, tl.sum(du2 * xh2, axis=0), mask=in_dim)
    m1 = du1 * w1[None, :]
    m2 = du2 * w2[None, :]
    dot = tl.sum(m1 * xh1 + m2 * xh2, axis=1, keep_dims=True) / FULL_D
    _store_halves(dx_ptr, x_cells, rstd * (m1 - xh1 * dot), rstd * (m2 - xh2 * dot), in_cell, HALF_D)


@triton.jit(
    do_not_specialize=_FWD_RUNTIME_INTS + _TABLE_RUNTIME_INTS,
    do_not_specialize_on_alignment=_FWD_POINTERS,
)
def _qk_norm_rope_fwd_kernel(
    q_ptr,
    k_ptr,
    wq_ptr,
    wk_ptr,
    cos_ptr,
    sin_ptr,
    oq_ptr,
    ok_ptr,
    rstd_ptr,
    tokens,
    seq_len,
    q_heads,
    k_heads,
    oq_sb,
    oq_sh,
    oq_ss,
    ok_sb,
    ok_sh,
    ok_ss,
    cos_sb,
    cos_ss,
    sin_sb,
    sin_ss,
    eps: tl.constexpr,
    HALF_D: tl.constexpr,
    FULL_D: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    head = tl.program_id(1)
    t, b, s, d, in_token, in_dim, in_cell = _program_cells(tokens, seq_len, HALF_D, BLOCK_S, BLOCK_HALF)
    c1, c2, s1, s2 = _rope_tables(cos_ptr, sin_ptr, b, s, d, in_cell, cos_sb, cos_ss, sin_sb, sin_ss, HALF_D)
    rstd_rows = t * (q_heads + k_heads) + head
    if head < q_heads:
        x_rows = (t * q_heads + head) * FULL_D
        out_rows = b * oq_sb + head * oq_sh + s * oq_ss
        _head_fwd(
            q_ptr, wq_ptr, oq_ptr, rstd_ptr, x_rows, out_rows, rstd_rows, c1, c2, s1, s2, d, in_token, in_dim, in_cell,
            eps, HALF_D, FULL_D,
        )  # fmt: skip
    else:
        k_head = head - q_heads
        x_rows = (t * k_heads + k_head) * FULL_D
        out_rows = b * ok_sb + k_head * ok_sh + s * ok_ss
        _head_fwd(
            k_ptr, wk_ptr, ok_ptr, rstd_ptr, x_rows, out_rows, rstd_rows, c1, c2, s1, s2, d, in_token, in_dim, in_cell,
            eps, HALF_D, FULL_D,
        )  # fmt: skip


@triton.jit(
    do_not_specialize=_BWD_RUNTIME_INTS + _TABLE_RUNTIME_INTS,
    do_not_specialize_on_alignment=_BWD_POINTERS + _BWD_OUTPUT_POINTERS,
)
def _qk_norm_rope_bwd_kernel(
    dq_ptr,
    dk_ptr,
    q_ptr,
    k_ptr,
    wq_ptr,
    wk_ptr,
    cos_ptr,
    sin_ptr,
    rstd_ptr,
    dxq_ptr,
    dxk_ptr,
    dw_ptr,
    tokens,
    seq_len,
    q_heads,
    k_heads,
    dq_sb,
    dq_sh,
    dq_ss,
    dk_sb,
    dk_sh,
    dk_ss,
    cos_sb,
    cos_ss,
    sin_sb,
    sin_ss,
    HALF_D: tl.constexpr,
    FULL_D: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    head = tl.program_id(1)
    t, b, s, d, in_token, in_dim, in_cell = _program_cells(tokens, seq_len, HALF_D, BLOCK_S, BLOCK_HALF)
    c1, c2, s1, s2 = _rope_tables(cos_ptr, sin_ptr, b, s, d, in_cell, cos_sb, cos_ss, sin_sb, sin_ss, HALF_D)
    rstd_rows = t * (q_heads + k_heads) + head
    dw_row = (tl.program_id(0) * (q_heads + k_heads) + head) * FULL_D
    if head < q_heads:
        x_rows = (t * q_heads + head) * FULL_D
        dy_rows = b * dq_sb + head * dq_sh + s * dq_ss
        _head_bwd(
            dq_ptr, q_ptr, wq_ptr, rstd_ptr, dxq_ptr, dw_ptr, dy_rows, x_rows, rstd_rows, dw_row, c1, c2, s1, s2, d,
            in_token, in_dim, in_cell, HALF_D, FULL_D,
        )  # fmt: skip
    else:
        k_head = head - q_heads
        x_rows = (t * k_heads + k_head) * FULL_D
        dy_rows = b * dk_sb + k_head * dk_sh + s * dk_ss
        _head_bwd(
            dk_ptr, k_ptr, wk_ptr, rstd_ptr, dxk_ptr, dw_ptr, dy_rows, x_rows, rstd_rows, dw_row, c1, c2, s1, s2, d,
            in_token, in_dim, in_cell, HALF_D, FULL_D,
        )  # fmt: skip


def _require_layout(q: torch.Tensor, k: torch.Tensor, w_q: torch.Tensor, w_k: torch.Tensor, cos, sin) -> None:
    batch, seq_len, _, head_dim = q.shape
    if q.dim() != 4 or k.dim() != 4 or k.shape[:2] != q.shape[:2] or k.shape[-1] != head_dim or head_dim % 2:
        raise ValueError(f"qk_norm_rope takes [B, S, heads, even D] queries and keys, got {q.shape} and {k.shape}")
    if w_q.shape != (head_dim,) or w_k.shape != (head_dim,):
        raise ValueError(f"qk_norm_rope takes [{head_dim}] norm weights, got {w_q.shape} and {w_k.shape}")
    for name, table in (("cos", cos), ("sin", sin)):
        if table.dim() != 3 or table.shape[0] not in (1, batch) or table.shape[1:] != (seq_len, head_dim):
            raise ValueError(
                f"qk_norm_rope takes a [1 or {batch}, {seq_len}, {head_dim}] {name} table, got {table.shape}"
            )
    # The kernels index with 32-bit offsets.
    if max(q.numel(), k.numel()) >= 2**31:
        raise ValueError(f"qk_norm_rope indexes at most 2**31 elements per tensor, got {q.shape} queries")


def _table_strides(table: torch.Tensor) -> tuple[int, int]:
    return (0 if table.shape[0] == 1 else table.stride(0)), table.stride(1)


def _launch(q: torch.Tensor, k: torch.Tensor) -> tuple[tuple[int, int], dict]:
    batch, seq_len, q_heads, head_dim = q.shape
    grid = (triton.cdiv(batch * seq_len, _BLOCK_TOKENS), q_heads + k.shape[2])
    half = head_dim // 2
    constexprs = {
        "HALF_D": half,
        "FULL_D": head_dim,
        "BLOCK_S": _BLOCK_TOKENS,
        "BLOCK_HALF": triton.next_power_of_2(half),
        "num_warps": 4,
    }
    return grid, constexprs


class _QKNormRope(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, w_q, w_k, cos, sin, eps: float, heads_first: bool):
        _require_layout(q, k, w_q, w_k, cos, sin)
        q, k, cos, sin = q.contiguous(), k.contiguous(), cos.contiguous(), sin.contiguous()
        batch, seq_len, q_heads, head_dim = q.shape
        k_heads = k.shape[2]
        if heads_first:
            out_q = q.new_empty((batch, q_heads, seq_len, head_dim))
            out_k = k.new_empty((batch, k_heads, seq_len, head_dim))
        else:
            out_q = torch.empty_like(q).transpose(1, 2)
            out_k = torch.empty_like(k).transpose(1, 2)
        rstd = torch.empty((batch * seq_len, q_heads + k_heads), device=q.device, dtype=torch.float32)
        grid, constexprs = _launch(q, k)
        _qk_norm_rope_fwd_kernel[grid](
            q, k, w_q, w_k, cos, sin, out_q, out_k, rstd,
            batch * seq_len, seq_len, q_heads, k_heads,
            out_q.stride(0), out_q.stride(1), out_q.stride(2),
            out_k.stride(0), out_k.stride(1), out_k.stride(2),
            *_table_strides(cos), *_table_strides(sin),
            eps=float(eps), **constexprs,
        )  # fmt: skip
        ctx.save_for_backward(q, k, w_q, w_k, cos, sin, rstd)
        return out_q, out_k

    @staticmethod
    @once_differentiable
    def backward(ctx, dq, dk):
        q, k, w_q, w_k, cos, sin, rstd = ctx.saved_tensors
        batch, seq_len, q_heads, _ = q.shape
        k_heads = k.shape[2]
        # A head-dim stride of 1 is all the kernel assumes of an incoming gradient's layout.
        if dq.stride(-1) != 1:
            dq = dq.contiguous()
        if dk.stride(-1) != 1:
            dk = dk.contiguous()
        dx_q = torch.empty_like(q)
        dx_k = torch.empty_like(k)
        grid, constexprs = _launch(q, k)
        dw_partials = torch.empty((*grid, q.shape[-1]), device=q.device, dtype=torch.float32)
        _qk_norm_rope_bwd_kernel[grid](
            dq, dk, q, k, w_q, w_k, cos, sin, rstd, dx_q, dx_k, dw_partials,
            batch * seq_len, seq_len, q_heads, k_heads,
            dq.stride(0), dq.stride(1), dq.stride(2),
            dk.stride(0), dk.stride(1), dk.stride(2),
            *_table_strides(cos), *_table_strides(sin),
            **constexprs,
        )  # fmt: skip
        dw_q = dw_k = None
        if ctx.needs_input_grad[2] or ctx.needs_input_grad[3]:
            dw = dw_partials.sum(0)
            dw_q = dw[:q_heads].sum(0).to(w_q.dtype) if ctx.needs_input_grad[2] else None
            dw_k = dw[q_heads:].sum(0).to(w_k.dtype) if ctx.needs_input_grad[3] else None
        return dx_q, dx_k, dw_q, dw_k, None, None, None, None


def qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    *,
    heads_first: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``u * cos + rotate_half(u) * sin`` for ``u = F.rms_norm(x, (D,), w, eps)``, over ``[B, S, heads, D]`` queries
    and keys and ``[1 or B, S, D]`` tables, returned as ``[B, heads, S, D]``. Computed in fp32 and rounded once to the
    input dtype, where the eager form rounds after the norm and after each RoPE product. ``heads_first`` stores the
    results contiguous in that shape; otherwise they are transposed views of contiguous ``[B, S, heads, D]`` storage.
    Raises on any other layout."""
    return _QKNormRope.apply(q, k, w_q, w_k, cos, sin, eps, heads_first)


def warm_qk_norm_rope_kernels(
    device: torch.device,
    dtype: torch.dtype,
    weight_dtype: torch.dtype,
    q_heads: int,
    k_heads: int,
    head_dim: int,
    eps: float,
) -> None:
    """Compile both kernels for one activation dtype, weight dtype, head dim and ``eps`` by running them forward and
    backward in both output layouts. Rank-local; call with autograd on."""
    options = {"device": device, "requires_grad": True}
    batch, seq_len = 2, _BLOCK_TOKENS + 1
    q = torch.ones(batch, seq_len, q_heads, head_dim, dtype=dtype, **options)
    k = torch.ones(batch, seq_len, k_heads, head_dim, dtype=dtype, **options)
    w_q = torch.ones(head_dim, dtype=weight_dtype, **options)
    w_k = torch.ones(head_dim, dtype=weight_dtype, **options)
    cos = torch.ones(1, seq_len, head_dim, dtype=dtype, device=device)
    sin = torch.zeros(1, seq_len, head_dim, dtype=dtype, device=device)
    for heads_first in (True, False):
        out_q, out_k = qk_norm_rope(q, k, w_q, w_k, cos, sin, eps, heads_first=heads_first)
        torch.autograd.grad((out_q, out_k), (q, k, w_q, w_k), (torch.ones_like(out_q), torch.ones_like(out_k)))
