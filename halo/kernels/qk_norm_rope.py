"""Fused Triton QKV RMSNorm + full-width ``rotate_half`` RoPE + BSHD->BHSD transpose for Gemma 4 attention,
with atomic-free deterministic persistent backward and shared-KV (``k_eq_v``) fusion."""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.rotary import eager_apply_rotary_pos_emb_single, fused_rope_enabled

_SUPPORTED_DTYPES = frozenset({torch.bfloat16, torch.float16, torch.float32})
_MIN_HEAD_DIM = 32
_MAX_HEAD_DIM = 1024
_VEC_ALIGN = 8
# 1 warp/CTA -> 64 CTAs/SM saturates Blackwell's 64-warp/SM scheduler while keeping dw_partial L2-resident.
_BWD_CTAS_PER_SM = 64
_BWD_MIN_TOKENS_PER_CTA = 8
# Tiled 2D forward (BLOCK_T=16, 4 warps -> 4 rows/warp pure warp-shuffle reduction, contiguous BHSD writes) for D<=256.
_FWD_TILED_MAX_HEAD_DIM = 256
_FWD_TILED_BLOCK_T = 16
_FWD_TILED_NUM_WARPS = 4
# 1D chunked forward (hoisted weights, zero 2D register pressure) for D>256 (e.g. D=512 k_eq_v global layers).
_FWD_1D_CTAS_PER_SM = 16
_FWD_1D_MAX_CHUNK_T = 32


def fused_qk_norm_rope_enabled() -> bool:
    """Whether the fused Triton QKV norm+RoPE+transpose runs on CUDA (``HALO_FUSED_QK_NORM_ROPE``, default on)."""
    return fused_rope_enabled() and env_flag("HALO_FUSED_QK_NORM_ROPE", True)


@functools.lru_cache(maxsize=16)
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _ensure_unit_last_stride(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _is_vec_aligned(*tensors: torch.Tensor) -> bool:
    for t in tensors:
        if t.data_ptr() % (_VEC_ALIGN * t.element_size()) != 0:
            return False
        for dim in range(t.ndim - 1):
            if t.shape[dim] > 1 and (t.stride(dim) % _VEC_ALIGN) != 0:
                return False
    return True


def _rms_norm_eager(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    shape = (x.shape[-1],)
    if weight is not None and weight.dtype != x.dtype:
        return F.rms_norm(x.float(), shape, weight.float(), eps).type_as(x)
    return F.rms_norm(x, shape, weight, eps)


def eager_norm_rope(
    q: torch.Tensor,
    q_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Reference PyTorch ``(B, S, H, D) -> RMSNorm -> RoPE -> (B, H, S, D)``."""
    normed = _rms_norm_eager(q, q_weight, eps)
    return eager_apply_rotary_pos_emb_single(normed, cos, sin, unsqueeze_dim=2).transpose(1, 2)


def eager_qkv_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor | None,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference PyTorch QKV RMSNorm + RoPE + BSHD->BHSD transpose (``v=None`` reuses ``k`` as ``v``)."""
    q_out = eager_norm_rope(q, q_weight, cos, sin, eps=eps)
    k_out = eager_norm_rope(k, k_weight, cos, sin, eps=eps)
    v_src = k if v is None else v
    v_out = _rms_norm_eager(v_src, None, eps).transpose(1, 2)
    return q_out, k_out, v_out


def can_use_fused_norm_rope(
    q: torch.Tensor,
    q_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> bool:
    """Whether ``(q, q_weight, cos, sin)`` satisfies the fused single-tensor Triton kernel's preconditions."""
    if not (fused_qk_norm_rope_enabled() and q.is_cuda and q_weight.is_cuda and cos.is_cuda and sin.is_cuda):
        return False
    if cos.requires_grad or sin.requires_grad:
        return False
    if q.ndim != 4 or q_weight.ndim != 1 or cos.ndim != 3 or sin.ndim != 3:
        return False
    if cos.shape != sin.shape:
        return False
    if (
        q.dtype not in _SUPPORTED_DTYPES
        or q_weight.dtype not in _SUPPORTED_DTYPES
        or cos.dtype not in _SUPPORTED_DTYPES
        or sin.dtype not in _SUPPORTED_DTYPES
    ):
        return False
    b, s, _, d = q.shape
    if q_weight.shape[0] != d or cos.shape[0] not in (1, b) or cos.shape[1] != s or cos.shape[2] != d:
        return False
    return _MIN_HEAD_DIM <= d <= _MAX_HEAD_DIM and _is_power_of_two(d)


def can_use_fused_qkv_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor | None,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> bool:
    """Whether ``(q, k, v, q_weight, k_weight, cos, sin)`` satisfies the fused QKV Triton kernel's preconditions."""
    if not (can_use_fused_norm_rope(q, q_weight, cos, sin) and can_use_fused_norm_rope(k, k_weight, cos, sin)):
        return False
    if q.shape[0] != k.shape[0] or q.shape[1] != k.shape[1] or q.shape[3] != k.shape[3]:
        return False
    if q.dtype != k.dtype:
        return False
    return v is None or (v.is_cuda and v.ndim == 4 and v.shape == k.shape and v.dtype == k.dtype)


def _fwd_1d_chunk_and_grid(n_tokens: int, total_h: int, device_index: int) -> tuple[int, int]:
    num_sms = _sm_count(device_index)
    target_p_tok = max(1, (num_sms * _FWD_1D_CTAS_PER_SM) // total_h)
    chunk_t = min(_FWD_1D_MAX_CHUNK_T, max(1, triton.cdiv(n_tokens, target_p_tok)))
    return chunk_t, triton.cdiv(n_tokens, chunk_t)


def _bwd_p_tok(n_tokens: int, total_h: int, device_index: int) -> int:
    num_sms = _sm_count(device_index)
    max_ctas_t = max(1, (num_sms * _BWD_CTAS_PER_SM) // total_h)
    return min(triton.cdiv(n_tokens, _BWD_MIN_TOKENS_PER_CTA), max_ctas_t)


def _num_warps_for_head_dim(head_dim: int) -> int:
    # 1 warp for D <= 512 keeps reductions pure warp-shuffle (no shared-memory barriers) with 64-128b vector loads.
    return 1 if head_dim <= 512 else 2


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "n_tokens",
        "n_q_heads",
        "n_kv_heads",
        "eps",
    ]
)
def _qkv_norm_rope_fwd_tiled_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    qw_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    oq_ptr,
    ok_ptr,
    ov_ptr,
    rq_ptr,
    rk_ptr,
    rv_ptr,
    seq_len,
    n_tokens,
    n_q_heads,
    n_kv_heads,
    eps,
    q_sb,
    q_ss,
    q_sh,
    k_sb,
    k_ss,
    k_sh,
    v_sb,
    v_ss,
    v_sh,
    oq_sb,
    oq_sh,
    oq_ss,
    ok_sb,
    ok_sh,
    ok_ss,
    ov_sb,
    ov_sh,
    ov_ss,
    cos_sb,
    cos_ss,
    sin_sb,
    sin_ss,
    HAS_KV: tl.constexpr,
    K_EQ_V: tl.constexpr,
    STORE_RSTD: tl.constexpr,
    HALF_DIM: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    t_mask = t_offs < n_tokens
    b = t_offs // seq_len
    s = t_offs - b * seq_len
    d_offs = tl.max_contiguous(tl.arange(0, HALF_DIM), HALF_DIM)
    mask2d = t_mask[:, None]
    inv_d = 1.0 / HEAD_DIM

    if pid_h < n_q_heads:
        h = pid_h
        w1 = tl.load(qw_ptr + d_offs).to(tl.float32)[None, :]
        w2 = tl.load(qw_ptr + HALF_DIM + d_offs).to(tl.float32)[None, :]
        cos_base = (b * cos_sb + s * cos_ss)[:, None]
        sin_base = (b * sin_sb + s * sin_ss)[:, None]
        x_base = (b * q_sb + s * q_ss + h * q_sh)[:, None]
        y_base = (b * oq_sb + s * oq_ss + h * oq_sh)[:, None]
        c1 = tl.load(cos_ptr + cos_base + d_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)
        c2 = tl.load(cos_ptr + cos_base + HALF_DIM + d_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)
        s1 = tl.load(sin_ptr + sin_base + d_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)
        s2 = tl.load(sin_ptr + sin_base + HALF_DIM + d_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)
        x1 = tl.load(q_ptr + x_base + d_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)
        x2 = tl.load(q_ptr + x_base + HALF_DIM + d_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)
        mean_sq = (tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) * inv_d
        rstd = tl.rsqrt(mean_sq + eps)
        if STORE_RSTD:
            tl.store(rq_ptr + t_offs * n_q_heads + h, rstd, mask=t_mask)
        rstd2d = rstd[:, None]
        z1 = x1 * rstd2d * w1
        z2 = x2 * rstd2d * w2
        y1 = z1 * c1 - z2 * s1
        y2 = z2 * c2 + z1 * s2
        tl.store(oq_ptr + y_base + d_offs[None, :], y1.to(oq_ptr.dtype.element_ty), mask=mask2d)
        tl.store(oq_ptr + y_base + HALF_DIM + d_offs[None, :], y2.to(oq_ptr.dtype.element_ty), mask=mask2d)
    elif HAS_KV:
        rem = pid_h - n_q_heads
        if rem < n_kv_heads:
            h = rem
            w1 = tl.load(kw_ptr + d_offs).to(tl.float32)[None, :]
            w2 = tl.load(kw_ptr + HALF_DIM + d_offs).to(tl.float32)[None, :]
            cos_base = (b * cos_sb + s * cos_ss)[:, None]
            sin_base = (b * sin_sb + s * sin_ss)[:, None]
            x_base = (b * k_sb + s * k_ss + h * k_sh)[:, None]
            y_base = (b * ok_sb + s * ok_ss + h * ok_sh)[:, None]
            c1 = tl.load(cos_ptr + cos_base + d_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)
            c2 = tl.load(cos_ptr + cos_base + HALF_DIM + d_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)
            s1 = tl.load(sin_ptr + sin_base + d_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)
            s2 = tl.load(sin_ptr + sin_base + HALF_DIM + d_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)
            x1 = tl.load(k_ptr + x_base + d_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)
            x2 = tl.load(k_ptr + x_base + HALF_DIM + d_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)
            mean_sq = (tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) * inv_d
            rstd = tl.rsqrt(mean_sq + eps)
            if STORE_RSTD:
                tl.store(rk_ptr + t_offs * n_kv_heads + h, rstd, mask=t_mask)
            rstd2d = rstd[:, None]
            xh1 = x1 * rstd2d
            xh2 = x2 * rstd2d
            z1 = xh1 * w1
            z2 = xh2 * w2
            y1 = z1 * c1 - z2 * s1
            y2 = z2 * c2 + z1 * s2
            tl.store(ok_ptr + y_base + d_offs[None, :], y1.to(ok_ptr.dtype.element_ty), mask=mask2d)
            tl.store(ok_ptr + y_base + HALF_DIM + d_offs[None, :], y2.to(ok_ptr.dtype.element_ty), mask=mask2d)
            if K_EQ_V:
                ov_base = (b * ov_sb + s * ov_ss + h * ov_sh)[:, None]
                tl.store(ov_ptr + ov_base + d_offs[None, :], xh1.to(ov_ptr.dtype.element_ty), mask=mask2d)
                tl.store(ov_ptr + ov_base + HALF_DIM + d_offs[None, :], xh2.to(ov_ptr.dtype.element_ty), mask=mask2d)
        elif not K_EQ_V:
            h = rem - n_kv_heads
            x_base = (b * v_sb + s * v_ss + h * v_sh)[:, None]
            y_base = (b * ov_sb + s * ov_ss + h * ov_sh)[:, None]
            x1 = tl.load(v_ptr + x_base + d_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)
            x2 = tl.load(v_ptr + x_base + HALF_DIM + d_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)
            mean_sq = (tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) * inv_d
            rstd = tl.rsqrt(mean_sq + eps)
            if STORE_RSTD:
                tl.store(rv_ptr + t_offs * n_kv_heads + h, rstd, mask=t_mask)
            rstd2d = rstd[:, None]
            tl.store(ov_ptr + y_base + d_offs[None, :], (x1 * rstd2d).to(ov_ptr.dtype.element_ty), mask=mask2d)
            tl.store(ov_ptr + y_base + HALF_DIM + d_offs[None, :], (x2 * rstd2d).to(ov_ptr.dtype.element_ty), mask=mask2d)


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "n_tokens",
        "chunk_t",
        "n_q_heads",
        "n_kv_heads",
        "eps",
        "q_sb",
        "q_ss",
        "q_sh",
        "k_sb",
        "k_ss",
        "k_sh",
        "v_sb",
        "v_ss",
        "v_sh",
        "oq_sb",
        "oq_sh",
        "oq_ss",
        "ok_sb",
        "ok_sh",
        "ok_ss",
        "ov_sb",
        "ov_sh",
        "ov_ss",
        "cos_sb",
        "cos_ss",
        "sin_sb",
        "sin_ss",
    ]
)
def _qkv_norm_rope_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    qw_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    oq_ptr,
    ok_ptr,
    ov_ptr,
    rq_ptr,
    rk_ptr,
    rv_ptr,
    seq_len,
    n_tokens,
    chunk_t,
    n_q_heads,
    n_kv_heads,
    eps,
    q_sb,
    q_ss,
    q_sh,
    k_sb,
    k_ss,
    k_sh,
    v_sb,
    v_ss,
    v_sh,
    oq_sb,
    oq_sh,
    oq_ss,
    ok_sb,
    ok_sh,
    ok_ss,
    ov_sb,
    ov_sh,
    ov_ss,
    cos_sb,
    cos_ss,
    sin_sb,
    sin_ss,
    HAS_KV: tl.constexpr,
    K_EQ_V: tl.constexpr,
    STORE_RSTD: tl.constexpr,
    HALF_DIM: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ALIGNED: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    t_start = pid_t * chunk_t
    t_end = tl.minimum(t_start + chunk_t, n_tokens)

    offs = tl.max_contiguous(tl.arange(0, HALF_DIM), HALF_DIM)
    inv_d = 1.0 / HEAD_DIM

    if pid_h < n_q_heads:
        h = pid_h
        w1 = tl.load(qw_ptr + offs).to(tl.float32)
        w2 = tl.load(qw_ptr + HALF_DIM + offs).to(tl.float32)
        for bs in range(t_start, t_end):
            b = bs // seq_len
            s = bs - b * seq_len
            cos_base = b * cos_sb + s * cos_ss
            sin_base = b * sin_sb + s * sin_ss
            x_base = b * q_sb + s * q_ss + h * q_sh
            y_base = b * oq_sb + s * oq_ss + h * oq_sh
            if ALIGNED:
                cos_base = tl.multiple_of(cos_base, 8)
                sin_base = tl.multiple_of(sin_base, 8)
                x_base = tl.multiple_of(x_base, 8)
                y_base = tl.multiple_of(y_base, 8)
            c1 = tl.load(cos_ptr + cos_base + offs).to(tl.float32)
            c2 = tl.load(cos_ptr + cos_base + HALF_DIM + offs).to(tl.float32)
            s1 = tl.load(sin_ptr + sin_base + offs).to(tl.float32)
            s2 = tl.load(sin_ptr + sin_base + HALF_DIM + offs).to(tl.float32)
            x1 = tl.load(q_ptr + x_base + offs).to(tl.float32)
            x2 = tl.load(q_ptr + x_base + HALF_DIM + offs).to(tl.float32)
            mean_sq = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) * inv_d
            rstd = tl.rsqrt(mean_sq + eps)
            if STORE_RSTD:
                tl.store(rq_ptr + bs * n_q_heads + h, rstd)
            z1 = x1 * rstd * w1
            z2 = x2 * rstd * w2
            y1 = z1 * c1 - z2 * s1
            y2 = z2 * c2 + z1 * s2
            tl.store(oq_ptr + y_base + offs, y1.to(oq_ptr.dtype.element_ty))
            tl.store(oq_ptr + y_base + HALF_DIM + offs, y2.to(oq_ptr.dtype.element_ty))
    elif HAS_KV:
        rem = pid_h - n_q_heads
        if rem < n_kv_heads:
            h = rem
            w1 = tl.load(kw_ptr + offs).to(tl.float32)
            w2 = tl.load(kw_ptr + HALF_DIM + offs).to(tl.float32)
            for bs in range(t_start, t_end):
                b = bs // seq_len
                s = bs - b * seq_len
                cos_base = b * cos_sb + s * cos_ss
                sin_base = b * sin_sb + s * sin_ss
                x_base = b * k_sb + s * k_ss + h * k_sh
                y_base = b * ok_sb + s * ok_ss + h * ok_sh
                if ALIGNED:
                    cos_base = tl.multiple_of(cos_base, 8)
                    sin_base = tl.multiple_of(sin_base, 8)
                    x_base = tl.multiple_of(x_base, 8)
                    y_base = tl.multiple_of(y_base, 8)
                c1 = tl.load(cos_ptr + cos_base + offs).to(tl.float32)
                c2 = tl.load(cos_ptr + cos_base + HALF_DIM + offs).to(tl.float32)
                s1 = tl.load(sin_ptr + sin_base + offs).to(tl.float32)
                s2 = tl.load(sin_ptr + sin_base + HALF_DIM + offs).to(tl.float32)
                x1 = tl.load(k_ptr + x_base + offs).to(tl.float32)
                x2 = tl.load(k_ptr + x_base + HALF_DIM + offs).to(tl.float32)
                mean_sq = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) * inv_d
                rstd = tl.rsqrt(mean_sq + eps)
                if STORE_RSTD:
                    tl.store(rk_ptr + bs * n_kv_heads + h, rstd)
                xh1 = x1 * rstd
                xh2 = x2 * rstd
                z1 = xh1 * w1
                z2 = xh2 * w2
                y1 = z1 * c1 - z2 * s1
                y2 = z2 * c2 + z1 * s2
                tl.store(ok_ptr + y_base + offs, y1.to(ok_ptr.dtype.element_ty))
                tl.store(ok_ptr + y_base + HALF_DIM + offs, y2.to(ok_ptr.dtype.element_ty))
                if K_EQ_V:
                    ov_base = b * ov_sb + s * ov_ss + h * ov_sh
                    if ALIGNED:
                        ov_base = tl.multiple_of(ov_base, 8)
                    tl.store(ov_ptr + ov_base + offs, xh1.to(ov_ptr.dtype.element_ty))
                    tl.store(ov_ptr + ov_base + HALF_DIM + offs, xh2.to(ov_ptr.dtype.element_ty))
        elif not K_EQ_V:
            h = rem - n_kv_heads
            for bs in range(t_start, t_end):
                b = bs // seq_len
                s = bs - b * seq_len
                x_base = b * v_sb + s * v_ss + h * v_sh
                y_base = b * ov_sb + s * ov_ss + h * ov_sh
                if ALIGNED:
                    x_base = tl.multiple_of(x_base, 8)
                    y_base = tl.multiple_of(y_base, 8)
                x1 = tl.load(v_ptr + x_base + offs).to(tl.float32)
                x2 = tl.load(v_ptr + x_base + HALF_DIM + offs).to(tl.float32)
                mean_sq = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) * inv_d
                rstd = tl.rsqrt(mean_sq + eps)
                if STORE_RSTD:
                    tl.store(rv_ptr + bs * n_kv_heads + h, rstd)
                tl.store(ov_ptr + y_base + offs, (x1 * rstd).to(ov_ptr.dtype.element_ty))
                tl.store(ov_ptr + y_base + HALF_DIM + offs, (x2 * rstd).to(ov_ptr.dtype.element_ty))


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "n_tokens",
        "n_q_heads",
        "n_kv_heads",
        "q_sb",
        "q_ss",
        "q_sh",
        "k_sb",
        "k_ss",
        "k_sh",
        "v_sb",
        "v_ss",
        "v_sh",
        "dq_sb",
        "dq_sh",
        "dq_ss",
        "dk_sb",
        "dk_sh",
        "dk_ss",
        "dv_sb",
        "dv_sh",
        "dv_ss",
        "dxq_sb",
        "dxq_ss",
        "dxq_sh",
        "dxk_sb",
        "dxk_ss",
        "dxk_sh",
        "dxv_sb",
        "dxv_ss",
        "dxv_sh",
        "cos_sb",
        "cos_ss",
        "sin_sb",
        "sin_ss",
    ]
)
def _qkv_norm_rope_bwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    qw_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    rq_ptr,
    rk_ptr,
    rv_ptr,
    dq_ptr,
    dk_ptr,
    dv_ptr,
    dxq_ptr,
    dxk_ptr,
    dxv_ptr,
    dw_q_part_ptr,
    dw_k_part_ptr,
    seq_len,
    n_tokens,
    n_q_heads,
    n_kv_heads,
    q_sb,
    q_ss,
    q_sh,
    k_sb,
    k_ss,
    k_sh,
    v_sb,
    v_ss,
    v_sh,
    dq_sb,
    dq_sh,
    dq_ss,
    dk_sb,
    dk_sh,
    dk_ss,
    dv_sb,
    dv_sh,
    dv_ss,
    dxq_sb,
    dxq_ss,
    dxq_sh,
    dxk_sb,
    dxk_ss,
    dxk_sh,
    dxv_sb,
    dxv_ss,
    dxv_sh,
    cos_sb,
    cos_ss,
    sin_sb,
    sin_ss,
    HAS_KV: tl.constexpr,
    K_EQ_V: tl.constexpr,
    NEEDS_DXQ: tl.constexpr,
    NEEDS_DXK: tl.constexpr,
    NEEDS_DXV: tl.constexpr,
    NEEDS_DWQ: tl.constexpr,
    NEEDS_DWK: tl.constexpr,
    HALF_DIM: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ALIGNED: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    grid_t = tl.num_programs(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)

    offs = tl.max_contiguous(tl.arange(0, HALF_DIM), HALF_DIM)
    inv_d = 1.0 / HEAD_DIM

    if pid_h < n_q_heads:
        if not (NEEDS_DXQ or NEEDS_DWQ):
            return
        h = pid_h
        if NEEDS_DXQ:
            w1 = tl.load(qw_ptr + offs).to(tl.float32)
            w2 = tl.load(qw_ptr + HALF_DIM + offs).to(tl.float32)
        if NEEDS_DWQ:
            acc_dw1 = tl.zeros((HALF_DIM,), dtype=tl.float32)
            acc_dw2 = tl.zeros((HALF_DIM,), dtype=tl.float32)
        for bs in range(pid_t, n_tokens, grid_t):
            b = bs // seq_len
            s = bs - b * seq_len
            cos_base = b * cos_sb + s * cos_ss
            sin_base = b * sin_sb + s * sin_ss
            x_base = b * q_sb + s * q_ss + h * q_sh
            dy_base = b * dq_sb + s * dq_ss + h * dq_sh
            if ALIGNED:
                cos_base = tl.multiple_of(cos_base, 8)
                sin_base = tl.multiple_of(sin_base, 8)
                x_base = tl.multiple_of(x_base, 8)
                dy_base = tl.multiple_of(dy_base, 8)
            c1 = tl.load(cos_ptr + cos_base + offs).to(tl.float32)
            c2 = tl.load(cos_ptr + cos_base + HALF_DIM + offs).to(tl.float32)
            s1 = tl.load(sin_ptr + sin_base + offs).to(tl.float32)
            s2 = tl.load(sin_ptr + sin_base + HALF_DIM + offs).to(tl.float32)
            x1 = tl.load(q_ptr + x_base + offs).to(tl.float32)
            x2 = tl.load(q_ptr + x_base + HALF_DIM + offs).to(tl.float32)
            rstd = tl.load(rq_ptr + bs * n_q_heads + h)
            xh1 = x1 * rstd
            xh2 = x2 * rstd
            dy1 = tl.load(dq_ptr + dy_base + offs).to(tl.float32)
            dy2 = tl.load(dq_ptr + dy_base + HALF_DIM + offs).to(tl.float32)
            dz1 = dy1 * c1 + dy2 * s2
            dz2 = dy2 * c2 - dy1 * s1
            if NEEDS_DWQ:
                acc_dw1 += dz1 * xh1
                acc_dw2 += dz2 * xh2
            if NEEDS_DXQ:
                u1 = dz1 * w1
                u2 = dz2 * w2
                dot = (tl.sum(u1 * xh1, axis=0) + tl.sum(u2 * xh2, axis=0)) * inv_d
                dx1 = (u1 - xh1 * dot) * rstd
                dx2 = (u2 - xh2 * dot) * rstd
                dx_base = b * dxq_sb + s * dxq_ss + h * dxq_sh
                if ALIGNED:
                    dx_base = tl.multiple_of(dx_base, 8)
                tl.store(dxq_ptr + dx_base + offs, dx1.to(dxq_ptr.dtype.element_ty))
                tl.store(dxq_ptr + dx_base + HALF_DIM + offs, dx2.to(dxq_ptr.dtype.element_ty))
        if NEEDS_DWQ:
            row_idx = h * grid_t + pid_t
            tl.store(dw_q_part_ptr + row_idx * HEAD_DIM + offs, acc_dw1)
            tl.store(dw_q_part_ptr + row_idx * HEAD_DIM + HALF_DIM + offs, acc_dw2)
    elif HAS_KV:
        rem = pid_h - n_q_heads
        if rem < n_kv_heads:
            if not (NEEDS_DXK or NEEDS_DWK):
                return
            h = rem
            if NEEDS_DXK:
                w1 = tl.load(kw_ptr + offs).to(tl.float32)
                w2 = tl.load(kw_ptr + HALF_DIM + offs).to(tl.float32)
            if NEEDS_DWK:
                acc_dw1 = tl.zeros((HALF_DIM,), dtype=tl.float32)
                acc_dw2 = tl.zeros((HALF_DIM,), dtype=tl.float32)
            for bs in range(pid_t, n_tokens, grid_t):
                b = bs // seq_len
                s = bs - b * seq_len
                cos_base = b * cos_sb + s * cos_ss
                sin_base = b * sin_sb + s * sin_ss
                x_base = b * k_sb + s * k_ss + h * k_sh
                dyk_base = b * dk_sb + s * dk_ss + h * dk_sh
                if ALIGNED:
                    cos_base = tl.multiple_of(cos_base, 8)
                    sin_base = tl.multiple_of(sin_base, 8)
                    x_base = tl.multiple_of(x_base, 8)
                    dyk_base = tl.multiple_of(dyk_base, 8)
                c1 = tl.load(cos_ptr + cos_base + offs).to(tl.float32)
                c2 = tl.load(cos_ptr + cos_base + HALF_DIM + offs).to(tl.float32)
                s1 = tl.load(sin_ptr + sin_base + offs).to(tl.float32)
                s2 = tl.load(sin_ptr + sin_base + HALF_DIM + offs).to(tl.float32)
                x1 = tl.load(k_ptr + x_base + offs).to(tl.float32)
                x2 = tl.load(k_ptr + x_base + HALF_DIM + offs).to(tl.float32)
                rstd = tl.load(rk_ptr + bs * n_kv_heads + h)
                xh1 = x1 * rstd
                xh2 = x2 * rstd
                dyk1 = tl.load(dk_ptr + dyk_base + offs).to(tl.float32)
                dyk2 = tl.load(dk_ptr + dyk_base + HALF_DIM + offs).to(tl.float32)
                dzk1 = dyk1 * c1 + dyk2 * s2
                dzk2 = dyk2 * c2 - dyk1 * s1
                if NEEDS_DWK:
                    acc_dw1 += dzk1 * xh1
                    acc_dw2 += dzk2 * xh2
                if NEEDS_DXK:
                    if K_EQ_V:
                        dyv_base = b * dv_sb + s * dv_ss + h * dv_sh
                        if ALIGNED:
                            dyv_base = tl.multiple_of(dyv_base, 8)
                        dyv1 = tl.load(dv_ptr + dyv_base + offs).to(tl.float32)
                        dyv2 = tl.load(dv_ptr + dyv_base + HALF_DIM + offs).to(tl.float32)
                        u1 = dzk1 * w1 + dyv1
                        u2 = dzk2 * w2 + dyv2
                    else:
                        u1 = dzk1 * w1
                        u2 = dzk2 * w2
                    dot = (tl.sum(u1 * xh1, axis=0) + tl.sum(u2 * xh2, axis=0)) * inv_d
                    dx1 = (u1 - xh1 * dot) * rstd
                    dx2 = (u2 - xh2 * dot) * rstd
                    dxk_base = b * dxk_sb + s * dxk_ss + h * dxk_sh
                    if ALIGNED:
                        dxk_base = tl.multiple_of(dxk_base, 8)
                    tl.store(dxk_ptr + dxk_base + offs, dx1.to(dxk_ptr.dtype.element_ty))
                    tl.store(dxk_ptr + dxk_base + HALF_DIM + offs, dx2.to(dxk_ptr.dtype.element_ty))
            if NEEDS_DWK:
                row_idx = h * grid_t + pid_t
                tl.store(dw_k_part_ptr + row_idx * HEAD_DIM + offs, acc_dw1)
                tl.store(dw_k_part_ptr + row_idx * HEAD_DIM + HALF_DIM + offs, acc_dw2)
        elif not K_EQ_V:
            if not NEEDS_DXV:
                return
            h = rem - n_kv_heads
            for bs in range(pid_t, n_tokens, grid_t):
                b = bs // seq_len
                s = bs - b * seq_len
                x_base = b * v_sb + s * v_ss + h * v_sh
                dyv_base = b * dv_sb + s * dv_ss + h * dv_sh
                dxv_base = b * dxv_sb + s * dxv_ss + h * dxv_sh
                if ALIGNED:
                    x_base = tl.multiple_of(x_base, 8)
                    dyv_base = tl.multiple_of(dyv_base, 8)
                    dxv_base = tl.multiple_of(dxv_base, 8)
                vx1 = tl.load(v_ptr + x_base + offs).to(tl.float32)
                vx2 = tl.load(v_ptr + x_base + HALF_DIM + offs).to(tl.float32)
                vrstd = tl.load(rv_ptr + bs * n_kv_heads + h)
                vxh1 = vx1 * vrstd
                vxh2 = vx2 * vrstd
                dyv1 = tl.load(dv_ptr + dyv_base + offs).to(tl.float32)
                dyv2 = tl.load(dv_ptr + dyv_base + HALF_DIM + offs).to(tl.float32)
                vdot = (tl.sum(dyv1 * vxh1, axis=0) + tl.sum(dyv2 * vxh2, axis=0)) * inv_d
                dvx1 = (dyv1 - vxh1 * vdot) * vrstd
                dvx2 = (dyv2 - vxh2 * vdot) * vrstd
                tl.store(dxv_ptr + dxv_base + offs, dvx1.to(dxv_ptr.dtype.element_ty))
                tl.store(dxv_ptr + dxv_base + HALF_DIM + offs, dvx2.to(dxv_ptr.dtype.element_ty))


class _FusedNormRoPE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        q_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        q_in = _ensure_unit_last_stride(q)
        qw_in = q_weight.contiguous()
        cos_in = _ensure_unit_last_stride(cos)
        sin_in = _ensure_unit_last_stride(sin)
        b, s, hq, d = q_in.shape
        out_dtype = torch.promote_types(torch.promote_types(q_in.dtype, cos_in.dtype), sin_in.dtype)
        oq = torch.empty((b, hq, s, d), device=q_in.device, dtype=out_dtype)
        n_tokens = b * s
        need_grad = any(ctx.needs_input_grad[:2])
        rq = torch.empty((n_tokens, hq), device=q_in.device, dtype=torch.float32) if need_grad else oq
        if n_tokens > 0 and hq > 0:
            cos_sb = 0 if cos_in.shape[0] == 1 else cos_in.stride(0)
            sin_sb = 0 if sin_in.shape[0] == 1 else sin_in.stride(0)
            if d <= _FWD_TILED_MAX_HEAD_DIM:
                _qkv_norm_rope_fwd_tiled_kernel[(triton.cdiv(n_tokens, _FWD_TILED_BLOCK_T), hq)](
                    q_in, q_in, q_in, qw_in, qw_in, cos_in, sin_in,
                    oq, oq, oq, rq, rq, rq,
                    s, n_tokens, hq, 0, eps,
                    q_in.stride(0), q_in.stride(1), q_in.stride(2),
                    0, 0, 0,
                    0, 0, 0,
                    oq.stride(0), oq.stride(1), oq.stride(2),
                    0, 0, 0,
                    0, 0, 0,
                    cos_sb, cos_in.stride(1), sin_sb, sin_in.stride(1),
                    HAS_KV=False, K_EQ_V=False, STORE_RSTD=need_grad,
                    HALF_DIM=d // 2, HEAD_DIM=d, BLOCK_T=_FWD_TILED_BLOCK_T,
                    num_warps=_FWD_TILED_NUM_WARPS,
                )  # fmt: skip
            else:
                aligned = _is_vec_aligned(q_in, oq, cos_in, sin_in)
                dev_idx = q_in.device.index if q_in.device.index is not None else torch.cuda.current_device()
                chunk_t, grid_t = _fwd_1d_chunk_and_grid(n_tokens, hq, dev_idx)
                _qkv_norm_rope_fwd_kernel[(grid_t, hq)](
                    q_in, q_in, q_in, qw_in, qw_in, cos_in, sin_in,
                    oq, oq, oq, rq, rq, rq,
                    s, n_tokens, chunk_t, hq, 0, eps,
                    q_in.stride(0), q_in.stride(1), q_in.stride(2),
                    0, 0, 0,
                    0, 0, 0,
                    oq.stride(0), oq.stride(1), oq.stride(2),
                    0, 0, 0,
                    0, 0, 0,
                    cos_sb, cos_in.stride(1), sin_sb, sin_in.stride(1),
                    HAS_KV=False, K_EQ_V=False, STORE_RSTD=need_grad,
                    HALF_DIM=d // 2, HEAD_DIM=d, ALIGNED=aligned,
                    num_warps=_num_warps_for_head_dim(d),
                )  # fmt: skip
        if need_grad:
            ctx.set_materialize_grads(False)
            ctx.save_for_backward(q_in, qw_in, cos_in, sin_in, rq)
        return oq

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q: torch.Tensor | None):
        needs_dxq, needs_dwq = ctx.needs_input_grad[:2]
        if grad_q is None or not (needs_dxq or needs_dwq):
            return None, None, None, None, None
        q_in, qw_in, cos_in, sin_in, rq = ctx.saved_tensors
        b, s, hq, d = q_in.shape
        n_tokens = b * s
        if n_tokens == 0 or hq == 0:
            dxq = torch.zeros_like(q_in) if needs_dxq else None
            dwq = torch.zeros_like(qw_in) if needs_dwq else None
            return dxq, dwq, None, None, None
        dq_in = _ensure_unit_last_stride(grad_q)
        dxq = torch.empty(q_in.shape, device=q_in.device, dtype=q_in.dtype) if needs_dxq else q_in
        dev_idx = q_in.device.index if q_in.device.index is not None else torch.cuda.current_device()
        p_tok = _bwd_p_tok(n_tokens, hq, dev_idx)
        dwq_p = torch.empty((hq * p_tok, d), device=q_in.device, dtype=torch.float32) if needs_dwq else dxq
        cos_sb = 0 if cos_in.shape[0] == 1 else cos_in.stride(0)
        sin_sb = 0 if sin_in.shape[0] == 1 else sin_in.stride(0)
        aligned = _is_vec_aligned(q_in, dq_in, dxq, cos_in, sin_in)
        _qkv_norm_rope_bwd_kernel[(p_tok, hq)](
            q_in, q_in, q_in, qw_in, qw_in, cos_in, sin_in,
            rq, rq, rq,
            dq_in, dq_in, dq_in,
            dxq, dxq, dxq,
            dwq_p, dwq_p,
            s, n_tokens, hq, 0,
            q_in.stride(0), q_in.stride(1), q_in.stride(2),
            0, 0, 0,
            0, 0, 0,
            dq_in.stride(0), dq_in.stride(1), dq_in.stride(2),
            0, 0, 0,
            0, 0, 0,
            dxq.stride(0), dxq.stride(1), dxq.stride(2),
            0, 0, 0,
            0, 0, 0,
            cos_sb, cos_in.stride(1), sin_sb, sin_in.stride(1),
            HAS_KV=False, K_EQ_V=False,
            NEEDS_DXQ=needs_dxq, NEEDS_DXK=False, NEEDS_DXV=False,
            NEEDS_DWQ=needs_dwq, NEEDS_DWK=False,
            HALF_DIM=d // 2, HEAD_DIM=d, ALIGNED=aligned,
            num_warps=_num_warps_for_head_dim(d),
        )  # fmt: skip
        dwq = dwq_p.sum(dim=0).to(qw_in.dtype) if needs_dwq else None
        return (dxq if needs_dxq else None), dwq, None, None, None


class _FusedQKVNormRoPE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor | None,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_in = _ensure_unit_last_stride(q)
        k_in = _ensure_unit_last_stride(k)
        k_eq_v = v is None
        v_in = k_in if k_eq_v else _ensure_unit_last_stride(v)
        qw_in = q_weight.contiguous()
        kw_in = k_weight.contiguous()
        cos_in = _ensure_unit_last_stride(cos)
        sin_in = _ensure_unit_last_stride(sin)

        b, s, hq, d = q_in.shape
        hkv = k_in.shape[2]
        n_tokens = b * s
        out_dtype = torch.promote_types(torch.promote_types(q_in.dtype, cos_in.dtype), sin_in.dtype)
        oq = torch.empty((b, hq, s, d), device=q_in.device, dtype=out_dtype)
        ok = torch.empty((b, hkv, s, d), device=k_in.device, dtype=out_dtype)
        ov = torch.empty((b, hkv, s, d), device=k_in.device, dtype=k_in.dtype)

        need_grad = any(ctx.needs_input_grad[:5])
        rq = torch.empty((n_tokens, hq), device=q_in.device, dtype=torch.float32) if need_grad else oq
        rk = torch.empty((n_tokens, hkv), device=k_in.device, dtype=torch.float32) if need_grad else ok
        rv = (
            torch.empty((n_tokens, hkv), device=k_in.device, dtype=torch.float32) if (need_grad and not k_eq_v) else ov
        )

        total_h = hq + hkv + (0 if k_eq_v else hkv)
        if n_tokens > 0 and total_h > 0:
            cos_sb = 0 if cos_in.shape[0] == 1 else cos_in.stride(0)
            sin_sb = 0 if sin_in.shape[0] == 1 else sin_in.stride(0)
            if d <= _FWD_TILED_MAX_HEAD_DIM:
                _qkv_norm_rope_fwd_tiled_kernel[(triton.cdiv(n_tokens, _FWD_TILED_BLOCK_T), total_h)](
                    q_in, k_in, v_in, qw_in, kw_in, cos_in, sin_in,
                    oq, ok, ov, rq, rk, rv,
                    s, n_tokens, hq, hkv, eps,
                    q_in.stride(0), q_in.stride(1), q_in.stride(2),
                    k_in.stride(0), k_in.stride(1), k_in.stride(2),
                    v_in.stride(0), v_in.stride(1), v_in.stride(2),
                    oq.stride(0), oq.stride(1), oq.stride(2),
                    ok.stride(0), ok.stride(1), ok.stride(2),
                    ov.stride(0), ov.stride(1), ov.stride(2),
                    cos_sb, cos_in.stride(1), sin_sb, sin_in.stride(1),
                    HAS_KV=True, K_EQ_V=k_eq_v, STORE_RSTD=need_grad,
                    HALF_DIM=d // 2, HEAD_DIM=d, BLOCK_T=_FWD_TILED_BLOCK_T,
                    num_warps=_FWD_TILED_NUM_WARPS,
                )  # fmt: skip
            else:
                aligned = _is_vec_aligned(q_in, k_in, v_in, oq, ok, ov, cos_in, sin_in)
                dev_idx = q_in.device.index if q_in.device.index is not None else torch.cuda.current_device()
                chunk_t, grid_t = _fwd_1d_chunk_and_grid(n_tokens, total_h, dev_idx)
                _qkv_norm_rope_fwd_kernel[(grid_t, total_h)](
                    q_in, k_in, v_in, qw_in, kw_in, cos_in, sin_in,
                    oq, ok, ov, rq, rk, rv,
                    s, n_tokens, chunk_t, hq, hkv, eps,
                    q_in.stride(0), q_in.stride(1), q_in.stride(2),
                    k_in.stride(0), k_in.stride(1), k_in.stride(2),
                    v_in.stride(0), v_in.stride(1), v_in.stride(2),
                    oq.stride(0), oq.stride(1), oq.stride(2),
                    ok.stride(0), ok.stride(1), ok.stride(2),
                    ov.stride(0), ov.stride(1), ov.stride(2),
                    cos_sb, cos_in.stride(1), sin_sb, sin_in.stride(1),
                    HAS_KV=True, K_EQ_V=k_eq_v, STORE_RSTD=need_grad,
                    HALF_DIM=d // 2, HEAD_DIM=d, ALIGNED=aligned,
                    num_warps=_num_warps_for_head_dim(d),
                )  # fmt: skip
        if need_grad:
            ctx.set_materialize_grads(False)
            ctx.save_for_backward(
                q_in,
                k_in,
                None if k_eq_v else v_in,
                qw_in,
                kw_in,
                cos_in,
                sin_in,
                rq,
                rk,
                None if k_eq_v else rv,
            )
            ctx.k_eq_v = k_eq_v
            ctx.out_dtype = out_dtype
        return oq, ok, ov

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q: torch.Tensor | None, grad_k: torch.Tensor | None, grad_v: torch.Tensor | None):
        q_in, k_in, v_in, qw_in, kw_in, cos_in, sin_in, rq, rk, rv = ctx.saved_tensors
        k_eq_v = ctx.k_eq_v
        needs_dxq = ctx.needs_input_grad[0] and grad_q is not None
        needs_dwq = ctx.needs_input_grad[3] and grad_q is not None
        needs_dxk = ctx.needs_input_grad[1] and (grad_k is not None or (k_eq_v and grad_v is not None))
        needs_dwk = ctx.needs_input_grad[4] and grad_k is not None
        needs_dxv = (not k_eq_v) and ctx.needs_input_grad[2] and grad_v is not None

        if not (needs_dxq or needs_dwq or needs_dxk or needs_dwk or needs_dxv):
            return None, None, None, None, None, None, None, None

        b, s, hq, d = q_in.shape
        hkv = k_in.shape[2]
        n_tokens = b * s
        if n_tokens == 0 or (hq == 0 and hkv == 0):
            return (
                torch.zeros_like(q_in) if needs_dxq else None,
                torch.zeros_like(k_in) if needs_dxk else None,
                torch.zeros_like(v_in) if needs_dxv else None,
                torch.zeros_like(qw_in) if needs_dwq else None,
                torch.zeros_like(kw_in) if needs_dwk else None,
                None,
                None,
                None,
            )

        # In real attention backward all three gradients are present; materialize zeros only for partial synthetic calls.
        dq_in = (
            _ensure_unit_last_stride(grad_q)
            if grad_q is not None
            else torch.zeros((b, hq, s, d), device=q_in.device, dtype=ctx.out_dtype)
        )
        dk_in = (
            _ensure_unit_last_stride(grad_k)
            if grad_k is not None
            else torch.zeros((b, hkv, s, d), device=k_in.device, dtype=ctx.out_dtype)
        )
        dv_in = (
            _ensure_unit_last_stride(grad_v)
            if grad_v is not None
            else torch.zeros((b, hkv, s, d), device=k_in.device, dtype=k_in.dtype)
        )

        total_h = hq + hkv + (0 if k_eq_v else hkv)
        dev_idx = q_in.device.index if q_in.device.index is not None else torch.cuda.current_device()
        p_tok = _bwd_p_tok(n_tokens, total_h, dev_idx)

        dxq = torch.empty(q_in.shape, device=q_in.device, dtype=q_in.dtype) if needs_dxq else q_in
        dxk = torch.empty(k_in.shape, device=k_in.device, dtype=k_in.dtype) if needs_dxk else k_in
        v_arg = k_in if k_eq_v else v_in
        rv_arg = rk if k_eq_v else rv
        dxv = dxk if k_eq_v else (torch.empty(v_in.shape, device=v_in.device, dtype=v_in.dtype) if needs_dxv else v_in)

        dwq_p = torch.empty((hq * p_tok, d), device=q_in.device, dtype=torch.float32) if needs_dwq else dxq
        dwk_p = torch.empty((hkv * p_tok, d), device=k_in.device, dtype=torch.float32) if needs_dwk else dxk
        cos_sb = 0 if cos_in.shape[0] == 1 else cos_in.stride(0)
        sin_sb = 0 if sin_in.shape[0] == 1 else sin_in.stride(0)
        aligned = _is_vec_aligned(q_in, k_in, v_arg, dq_in, dk_in, dv_in, dxq, dxk, dxv, cos_in, sin_in)

        _qkv_norm_rope_bwd_kernel[(p_tok, total_h)](
            q_in, k_in, v_arg, qw_in, kw_in, cos_in, sin_in,
            rq, rk, rv_arg,
            dq_in, dk_in, dv_in,
            dxq, dxk, dxv,
            dwq_p, dwk_p,
            s, n_tokens, hq, hkv,
            q_in.stride(0), q_in.stride(1), q_in.stride(2),
            k_in.stride(0), k_in.stride(1), k_in.stride(2),
            v_arg.stride(0), v_arg.stride(1), v_arg.stride(2),
            dq_in.stride(0), dq_in.stride(1), dq_in.stride(2),
            dk_in.stride(0), dk_in.stride(1), dk_in.stride(2),
            dv_in.stride(0), dv_in.stride(1), dv_in.stride(2),
            dxq.stride(0), dxq.stride(1), dxq.stride(2),
            dxk.stride(0), dxk.stride(1), dxk.stride(2),
            dxv.stride(0), dxv.stride(1), dxv.stride(2),
            cos_sb, cos_in.stride(1), sin_sb, sin_in.stride(1),
            HAS_KV=True, K_EQ_V=k_eq_v,
            NEEDS_DXQ=needs_dxq, NEEDS_DXK=needs_dxk, NEEDS_DXV=needs_dxv,
            NEEDS_DWQ=needs_dwq, NEEDS_DWK=needs_dwk,
            HALF_DIM=d // 2, HEAD_DIM=d, ALIGNED=aligned,
            num_warps=_num_warps_for_head_dim(d),
        )  # fmt: skip

        dwq = dwq_p.sum(dim=0).to(qw_in.dtype) if needs_dwq else None
        dwk = dwk_p.sum(dim=0).to(kw_in.dtype) if needs_dwk else None
        return (
            dxq if needs_dxq else None,
            dxk if needs_dxk else None,
            dxv if needs_dxv else None,
            dwq,
            dwk,
            None,
            None,
            None,
        )


def fused_norm_rope(
    q: torch.Tensor,
    q_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Single-tensor ``(B, S, H, D) -> RMSNorm + RoPE + transpose -> (B, H, S, D)`` via Triton on CUDA."""
    if can_use_fused_norm_rope(q, q_weight, cos, sin):
        return _FusedNormRoPE.apply(q, q_weight, cos, sin, eps)
    return eager_norm_rope(q, q_weight, cos, sin, eps=eps)


def fused_qkv_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor | None,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused QKV RMSNorm + RoPE + BSHD->BHSD transpose in one Triton launch per direction on CUDA.

    When ``v`` is ``None`` (``attention_k_eq_v``), K and weightless V share ``k`` and its ``rstd`` in both directions.
    """
    if can_use_fused_qkv_norm_rope(q, k, v, q_weight, k_weight, cos, sin):
        return _FusedQKVNormRoPE.apply(q, k, v, q_weight, k_weight, cos, sin, eps)
    return eager_qkv_norm_rope(q, k, v, q_weight, k_weight, cos, sin, eps=eps)
