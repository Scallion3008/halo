"""Single-pass Triton fused QK-RMSNorm + Q-scale + optional NeoX RoPE in [B, S, H, D] layout."""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl


@triton.jit(
    do_not_specialize=[
        "bs",
        "seq_len",
        "hq",
        "hk",
        "cos_sb",
        "cos_ss",
        "sin_sb",
        "sin_ss",
        "q_scale",
    ]
)
def _fused_qk_norm_rope_fwd_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    oq_ptr,
    ok_ptr,
    rstd_ptr,
    bs,
    seq_len,
    hq,
    hk,
    cos_sb,
    cos_ss,
    sin_sb,
    sin_ss,
    q_scale,
    eps: tl.constexpr,
    HALF_D: tl.constexpr,
    FULL_D: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    HAS_ROPE: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)

    t = pid_t * BLOCK_S + tl.arange(0, BLOCK_S)
    t_mask = t < bs
    d = tl.arange(0, BLOCK_HALF)
    d_mask = d < HALF_D
    mask = t_mask[:, None] & d_mask[None, :]

    if HAS_ROPE:
        b = t // seq_len
        s = t - b * seq_len
        cos_base = (b * cos_sb + s * cos_ss)[:, None] + d[None, :]
        sin_base = (b * sin_sb + s * sin_ss)[:, None] + d[None, :]
        c1 = tl.load(cos_ptr + cos_base, mask=mask, other=0.0).to(tl.float32)
        c2 = tl.load(cos_ptr + cos_base + HALF_D, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(sin_ptr + sin_base, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(sin_ptr + sin_base + HALF_D, mask=mask, other=0.0).to(tl.float32)

    if pid_h < hq:
        base = (t * hq + pid_h)[:, None] * FULL_D + d[None, :]
        x1 = tl.load(q_ptr + base, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(q_ptr + base + HALF_D, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x1 * x1 + x2 * x2, axis=1) / FULL_D
        rstd = tl.rsqrt(mean_sq + eps)
        factor = (rstd * q_scale)[:, None]
        u1 = x1 * factor
        u2 = x2 * factor
        if HAS_ROPE:
            y1 = u1 * c1 - u2 * s1
            y2 = u2 * c2 + u1 * s2
        else:
            y1 = u1
            y2 = u2
        tl.store(oq_ptr + base, y1.to(oq_ptr.dtype.element_ty), mask=mask)
        tl.store(oq_ptr + base + HALF_D, y2.to(oq_ptr.dtype.element_ty), mask=mask)
        tl.store(rstd_ptr + t * (hq + hk) + pid_h, rstd, mask=t_mask)
    else:
        kh = pid_h - hq
        base = (t * hk + kh)[:, None] * FULL_D + d[None, :]
        x1 = tl.load(k_ptr + base, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(k_ptr + base + HALF_D, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x1 * x1 + x2 * x2, axis=1) / FULL_D
        rstd = tl.rsqrt(mean_sq + eps)
        u1 = x1 * rstd[:, None]
        u2 = x2 * rstd[:, None]
        if HAS_ROPE:
            y1 = u1 * c1 - u2 * s1
            y2 = u2 * c2 + u1 * s2
        else:
            y1 = u1
            y2 = u2
        tl.store(ok_ptr + base, y1.to(ok_ptr.dtype.element_ty), mask=mask)
        tl.store(ok_ptr + base + HALF_D, y2.to(ok_ptr.dtype.element_ty), mask=mask)
        tl.store(rstd_ptr + t * (hq + hk) + pid_h, rstd, mask=t_mask)


@triton.jit(
    do_not_specialize=[
        "bs",
        "seq_len",
        "hq",
        "hk",
        "dq_s0",
        "dq_s1",
        "dq_s2",
        "dk_s0",
        "dk_s1",
        "dk_s2",
        "cos_sb",
        "cos_ss",
        "sin_sb",
        "sin_ss",
        "q_scale",
    ]
)
def _fused_qk_norm_rope_bwd_kernel(
    dq_ptr,
    dk_ptr,
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    rstd_ptr,
    dxq_ptr,
    dxk_ptr,
    bs,
    seq_len,
    hq,
    hk,
    dq_s0,
    dq_s1,
    dq_s2,
    dk_s0,
    dk_s1,
    dk_s2,
    cos_sb,
    cos_ss,
    sin_sb,
    sin_ss,
    q_scale,
    HALF_D: tl.constexpr,
    FULL_D: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    HAS_ROPE: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)

    t = pid_t * BLOCK_S + tl.arange(0, BLOCK_S)
    t_mask = t < bs
    b = t // seq_len
    s = t - b * seq_len
    d = tl.arange(0, BLOCK_HALF)
    d_mask = d < HALF_D
    mask = t_mask[:, None] & d_mask[None, :]

    if HAS_ROPE:
        cos_base = (b * cos_sb + s * cos_ss)[:, None] + d[None, :]
        sin_base = (b * sin_sb + s * sin_ss)[:, None] + d[None, :]
        c1 = tl.load(cos_ptr + cos_base, mask=mask, other=0.0).to(tl.float32)
        c2 = tl.load(cos_ptr + cos_base + HALF_D, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(sin_ptr + sin_base, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(sin_ptr + sin_base + HALF_D, mask=mask, other=0.0).to(tl.float32)

    rstd = tl.load(rstd_ptr + t * (hq + hk) + pid_h, mask=t_mask, other=0.0)[:, None]

    if pid_h < hq:
        x_base = (t * hq + pid_h)[:, None] * FULL_D + d[None, :]
        dy_base = (b * dq_s0 + pid_h * dq_s1 + s * dq_s2)[:, None] + d[None, :]
        x1 = tl.load(q_ptr + x_base, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(q_ptr + x_base + HALF_D, mask=mask, other=0.0).to(tl.float32)
        dy1 = tl.load(dq_ptr + dy_base, mask=mask, other=0.0).to(tl.float32)
        dy2 = tl.load(dq_ptr + dy_base + HALF_D, mask=mask, other=0.0).to(tl.float32)
        if HAS_ROPE:
            du1 = dy1 * c1 + dy2 * s2
            du2 = dy2 * c2 - dy1 * s1
        else:
            du1 = dy1
            du2 = dy2
        m1 = du1 * q_scale
        m2 = du2 * q_scale
        xh1 = x1 * rstd
        xh2 = x2 * rstd
        dot = tl.sum(m1 * xh1 + m2 * xh2, axis=1, keep_dims=True) / FULL_D
        dx1 = rstd * (m1 - xh1 * dot)
        dx2 = rstd * (m2 - xh2 * dot)
        tl.store(dxq_ptr + x_base, dx1.to(dxq_ptr.dtype.element_ty), mask=mask)
        tl.store(dxq_ptr + x_base + HALF_D, dx2.to(dxq_ptr.dtype.element_ty), mask=mask)
    else:
        kh = pid_h - hq
        x_base = (t * hk + kh)[:, None] * FULL_D + d[None, :]
        dy_base = (b * dk_s0 + kh * dk_s1 + s * dk_s2)[:, None] + d[None, :]
        x1 = tl.load(k_ptr + x_base, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(k_ptr + x_base + HALF_D, mask=mask, other=0.0).to(tl.float32)
        dy1 = tl.load(dk_ptr + dy_base, mask=mask, other=0.0).to(tl.float32)
        dy2 = tl.load(dk_ptr + dy_base + HALF_D, mask=mask, other=0.0).to(tl.float32)
        if HAS_ROPE:
            du1 = dy1 * c1 + dy2 * s2
            du2 = dy2 * c2 - dy1 * s1
        else:
            du1 = dy1
            du2 = dy2
        xh1 = x1 * rstd
        xh2 = x2 * rstd
        dot = tl.sum(du1 * xh1 + du2 * xh2, axis=1, keep_dims=True) / FULL_D
        dx1 = rstd * (du1 - xh1 * dot)
        dx2 = rstd * (du2 - xh2 * dot)
        tl.store(dxk_ptr + x_base, dx1.to(dxk_ptr.dtype.element_ty), mask=mask)
        tl.store(dxk_ptr + x_base + HALF_D, dx2.to(dxk_ptr.dtype.element_ty), mask=mask)


class _FusedQKNormRopeFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q_bsh: torch.Tensor,
        k_bsh: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        eps: float,
        q_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_c = q_bsh.contiguous()
        k_c = k_bsh.contiguous()
        b, s, hq, d = q_c.shape
        hk = k_c.shape[2]
        half_d = d // 2
        block_half = triton.next_power_of_2(half_d)
        block_s = 8 if block_half <= 128 else 4

        has_rope = cos is not None and sin is not None
        if has_rope:
            cos_c = cos.contiguous()
            sin_c = sin.contiguous()
            cos_sb = 0 if cos_c.shape[0] == 1 else cos_c.stride(0)
            sin_sb = 0 if sin_c.shape[0] == 1 else sin_c.stride(0)
            cos_ss = cos_c.stride(1)
            sin_ss = sin_c.stride(1)
        else:
            cos_c = q_c
            sin_c = q_c
            cos_sb = cos_ss = sin_sb = sin_ss = 0

        oq_bsh = torch.empty_like(q_c)
        ok_bsh = torch.empty_like(k_c)
        bs = b * s
        rstd = torch.empty((bs, hq + hk), device=q_c.device, dtype=torch.float32)

        grid = (triton.cdiv(bs, block_s), hq + hk)
        _fused_qk_norm_rope_fwd_kernel[grid](
            q_c,
            k_c,
            cos_c,
            sin_c,
            oq_bsh,
            ok_bsh,
            rstd,
            bs,
            s,
            hq,
            hk,
            cos_sb,
            cos_ss,
            sin_sb,
            sin_ss,
            float(q_scale),
            eps=float(eps),
            HALF_D=half_d,
            FULL_D=d,
            BLOCK_S=block_s,
            BLOCK_HALF=block_half,
            HAS_ROPE=has_rope,
            num_warps=4,
        )
        if has_rope:
            ctx.save_for_backward(q_c, k_c, rstd, cos_c, sin_c)
        else:
            ctx.save_for_backward(q_c, k_c, rstd)
        ctx.has_rope = has_rope
        ctx.q_scale = float(q_scale)
        ctx.block_s = block_s
        ctx.block_half = block_half
        return oq_bsh.transpose(1, 2), ok_bsh.transpose(1, 2)

    @staticmethod
    def backward(
        ctx: Any,
        dq: torch.Tensor | None,
        dk: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None, None]:
        if dq is None or dk is None:
            raise RuntimeError("FusedQKNormRopeFn backward expects non-None dq and dk")
        if ctx.has_rope:
            q_c, k_c, rstd, cos_c, sin_c = ctx.saved_tensors
            cos_sb = 0 if cos_c.shape[0] == 1 else cos_c.stride(0)
            sin_sb = 0 if sin_c.shape[0] == 1 else sin_c.stride(0)
            cos_ss = cos_c.stride(1)
            sin_ss = sin_c.stride(1)
        else:
            q_c, k_c, rstd = ctx.saved_tensors
            cos_c = q_c
            sin_c = q_c
            cos_sb = cos_ss = sin_sb = sin_ss = 0

        if dq.stride(-1) != 1:
            dq = dq.contiguous()
        if dk.stride(-1) != 1:
            dk = dk.contiguous()

        b, s, hq, d = q_c.shape
        hk = k_c.shape[2]
        bs = b * s
        dxq_bsh = torch.empty_like(q_c)
        dxk_bsh = torch.empty_like(k_c)
        grid = (triton.cdiv(bs, ctx.block_s), hq + hk)
        _fused_qk_norm_rope_bwd_kernel[grid](
            dq,
            dk,
            q_c,
            k_c,
            cos_c,
            sin_c,
            rstd,
            dxq_bsh,
            dxk_bsh,
            bs,
            s,
            hq,
            hk,
            dq.stride(0),
            dq.stride(1),
            dq.stride(2),
            dk.stride(0),
            dk.stride(1),
            dk.stride(2),
            cos_sb,
            cos_ss,
            sin_sb,
            sin_ss,
            ctx.q_scale,
            HALF_D=d // 2,
            FULL_D=d,
            BLOCK_S=ctx.block_s,
            BLOCK_HALF=ctx.block_half,
            HAS_ROPE=ctx.has_rope,
            num_warps=4,
        )
        return dxq_bsh, dxk_bsh, None, None, None, None


def fused_qk_norm_rope(
    q_bsh: torch.Tensor,
    k_bsh: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    eps: float,
    q_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse QK RMSNorm, Q scaling and optional RoPE in ``[B, S, H, D]`` layout, returning ``(B, H, S, D)`` views."""
    return _FusedQKNormRopeFn.apply(q_bsh, k_bsh, cos, sin, eps, q_scale)
