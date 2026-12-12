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
_INT32_MAX = 0x7FFFFFFF

_get_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_fwd_tiled_cache: dict[tuple, tuple] = {}
_fwd_1d_cache: dict[tuple, tuple] = {}
_bwd_cache: dict[tuple, tuple] = {}
# Stream-local fp32 partials scratchpads keyed by ``(device_idx, stream_ptr, slot)`` (slot 0 = dwq, slot 1 = dwk).
_bwd_dw_scratch: dict[tuple[int, int, int], torch.Tensor] = {}


def _cuda_stream_ptr(device: torch.device, dev_idx: int) -> int:
    if _get_raw_stream is not None:
        return _get_raw_stream(dev_idx)
    return torch.cuda.current_stream(device).cuda_stream


def _lookup_compiled(kernel, dev_idx: int, cache: dict[tuple, tuple], key: tuple) -> tuple | None:
    entry = cache.get(key)
    if entry is not None:
        dev_caches = getattr(kernel, "device_caches", None)
        if dev_caches is not None:
            dev_entry = dev_caches.get(dev_idx)
            if dev_entry is not None and dev_entry[0] is entry[0] and dev_entry[0]:
                return entry
    return None


def _store_compiled(kernel, dev_idx: int, cache: dict[tuple, tuple], key: tuple, ck) -> None:
    if hasattr(ck, "run") and hasattr(ck, "function") and hasattr(ck, "packed_metadata"):
        dev_caches = getattr(kernel, "device_caches", None)
        if dev_caches is not None:
            dev_entry = dev_caches.get(dev_idx)
            if dev_entry is not None:
                cache[key] = (dev_entry[0], ck.run, ck.function, ck.packed_metadata)


def _stream_dw_scratch(
    device: torch.device, dev_idx: int, stream_ptr: int, slot: int, rows: int, head_dim: int
) -> torch.Tensor:
    needed = rows * head_dim
    if torch.cuda.is_current_stream_capturing():
        return torch.empty((rows, head_dim), device=device, dtype=torch.float32)
    key = (dev_idx, stream_ptr, slot)
    buf = _bwd_dw_scratch.get(key)
    if buf is None or buf.numel() < needed:
        buf = torch.empty(needed, device=device, dtype=torch.float32)
        _bwd_dw_scratch[key] = buf
    return buf[:needed].view(rows, head_dim)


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
        if t.data_ptr() & (_VEC_ALIGN * t.element_size() - 1):
            return False
        shape = t.shape
        strides = t.stride()
        for dim in range(len(shape) - 1):
            if shape[dim] > 1 and (strides[dim] & (_VEC_ALIGN - 1)):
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


def eager_qkv_norm_rope_packed(
    qkv: torch.Tensor,
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    k_eq_v: bool = False,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference PyTorch packed-QKV RMSNorm + RoPE + BSHD->BHSD transpose."""
    b, s = qkv.shape[0], qkv.shape[1]
    total_h = n_q_heads + n_kv_heads + (0 if k_eq_v else n_kv_heads)
    qkv_4d = qkv.reshape(b, s, total_h, head_dim)
    q = qkv_4d.narrow(2, 0, n_q_heads)
    k = qkv_4d.narrow(2, n_q_heads, n_kv_heads)
    v = None if k_eq_v else qkv_4d.narrow(2, n_q_heads + n_kv_heads, n_kv_heads)
    return eager_qkv_norm_rope(q, k, v, q_weight, k_weight, cos, sin, eps=eps)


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
    if not (
        fused_qk_norm_rope_enabled()
        and q.is_cuda
        and k.is_cuda
        and q_weight.is_cuda
        and k_weight.is_cuda
        and cos.is_cuda
        and sin.is_cuda
    ):
        return False
    if cos.requires_grad or sin.requires_grad:
        return False
    if q.ndim != 4 or k.ndim != 4 or q_weight.ndim != 1 or k_weight.ndim != 1 or cos.ndim != 3 or sin.ndim != 3:
        return False
    if cos.shape != sin.shape:
        return False
    qd = q.dtype
    if (
        qd != k.dtype
        or qd not in _SUPPORTED_DTYPES
        or q_weight.dtype not in _SUPPORTED_DTYPES
        or k_weight.dtype not in _SUPPORTED_DTYPES
        or cos.dtype not in _SUPPORTED_DTYPES
        or sin.dtype not in _SUPPORTED_DTYPES
    ):
        return False
    b, s, _, d = q.shape
    if (
        k.shape[0] != b
        or k.shape[1] != s
        or k.shape[3] != d
        or q_weight.shape[0] != d
        or k_weight.shape[0] != d
        or cos.shape[0] not in (1, b)
        or cos.shape[1] != s
        or cos.shape[2] != d
    ):
        return False
    if not (_MIN_HEAD_DIM <= d <= _MAX_HEAD_DIM and _is_power_of_two(d)):
        return False
    return v is None or (v.is_cuda and v.ndim == 4 and v.shape == k.shape and v.dtype == qd)


def can_use_fused_qkv_norm_rope_packed(
    qkv: torch.Tensor,
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    k_eq_v: bool = False,
) -> bool:
    """Whether a packed ``[B, S, total_h * D]`` or ``[B, S, total_h, D]`` QKV tensor satisfies the fused Triton
    kernel's preconditions."""
    if not (
        fused_qk_norm_rope_enabled()
        and qkv.is_cuda
        and q_weight.is_cuda
        and k_weight.is_cuda
        and cos.is_cuda
        and sin.is_cuda
    ):
        return False
    if cos.requires_grad or sin.requires_grad:
        return False
    if qkv.ndim not in (3, 4) or q_weight.ndim != 1 or k_weight.ndim != 1 or cos.ndim != 3 or sin.ndim != 3:
        return False
    if cos.shape != sin.shape or n_q_heads < 0 or n_kv_heads < 0:
        return False
    qd = qkv.dtype
    if (
        qd not in _SUPPORTED_DTYPES
        or q_weight.dtype not in _SUPPORTED_DTYPES
        or k_weight.dtype not in _SUPPORTED_DTYPES
        or cos.dtype not in _SUPPORTED_DTYPES
        or sin.dtype not in _SUPPORTED_DTYPES
    ):
        return False
    b, s = qkv.shape[0], qkv.shape[1]
    total_h = n_q_heads + n_kv_heads + (0 if k_eq_v else n_kv_heads)
    if qkv.ndim == 3:
        if qkv.shape[2] != total_h * head_dim:
            return False
    elif qkv.shape[2] != total_h or qkv.shape[3] != head_dim:
        return False
    if (
        q_weight.shape[0] != head_dim
        or k_weight.shape[0] != head_dim
        or cos.shape[0] not in (1, b)
        or cos.shape[1] != s
        or cos.shape[2] != head_dim
    ):
        return False
    return _MIN_HEAD_DIM <= head_dim <= _MAX_HEAD_DIM and _is_power_of_two(head_dim)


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


@triton.jit
def _cast_rtne(x, dtype: tl.constexpr):
    if dtype == tl.float32:
        return x
    return x.to(dtype, fp_downcast_rounding="rtne")


@triton.jit
def _add_no_fma(a, b):
    # Separate-round fp32 add: prevents LLVM/NVPTX from contracting bf16/fp16 products into FMA,
    # keeping fused QK-norm + RoPE bitwise-aligned with eager ``F.rms_norm`` + ``apply_rotary_pos_emb``.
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
        x_base = (b * q_sb + s * q_ss + h * q_sh)[:, None]
        x1 = tl.load(
            q_ptr + x_base + d_offs[None, :], mask=mask2d, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        x2 = tl.load(
            q_ptr + x_base + HALF_DIM + d_offs[None, :], mask=mask2d, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        mean_sq = (tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) * inv_d
        rstd = tl.rsqrt(mean_sq + eps)
        if STORE_RSTD:
            tl.store(rq_ptr + t_offs * n_q_heads + h, rstd, mask=t_mask)
        rstd2d = rstd[:, None]
        q_ty = oq_ptr.dtype.element_ty
        z1 = _cast_rtne(x1 * rstd2d * w1, q_ty).to(tl.float32)
        z2 = _cast_rtne(x2 * rstd2d * w2, q_ty).to(tl.float32)
        cos_base = (b * cos_sb + s * cos_ss)[:, None]
        sin_base = (b * sin_sb + s * sin_ss)[:, None]
        c1 = tl.load(cos_ptr + cos_base + d_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)
        c2 = tl.load(cos_ptr + cos_base + HALF_DIM + d_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)
        s1 = tl.load(sin_ptr + sin_base + d_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)
        s2 = tl.load(sin_ptr + sin_base + HALF_DIM + d_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)
        y1 = _sub_no_fma(_cast_rtne(z1 * c1, q_ty).to(tl.float32), _cast_rtne(z2 * s1, q_ty).to(tl.float32))
        y2 = _add_no_fma(_cast_rtne(z2 * c2, q_ty).to(tl.float32), _cast_rtne(z1 * s2, q_ty).to(tl.float32))
        y_base = (b * oq_sb + s * oq_ss + h * oq_sh)[:, None]
        tl.store(
            oq_ptr + y_base + d_offs[None, :], _cast_rtne(y1, q_ty), mask=mask2d, eviction_policy="evict_first"
        )
        tl.store(
            oq_ptr + y_base + HALF_DIM + d_offs[None, :],
            _cast_rtne(y2, q_ty),
            mask=mask2d,
            eviction_policy="evict_first",
        )
    elif HAS_KV:
        rem = pid_h - n_q_heads
        if rem < n_kv_heads:
            h = rem
            w1 = tl.load(kw_ptr + d_offs).to(tl.float32)[None, :]
            w2 = tl.load(kw_ptr + HALF_DIM + d_offs).to(tl.float32)[None, :]
            x_base = (b * k_sb + s * k_ss + h * k_sh)[:, None]
            x1 = tl.load(
                k_ptr + x_base + d_offs[None, :], mask=mask2d, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            x2 = tl.load(
                k_ptr + x_base + HALF_DIM + d_offs[None, :], mask=mask2d, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            mean_sq = (tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) * inv_d
            rstd = tl.rsqrt(mean_sq + eps)
            if STORE_RSTD:
                tl.store(rk_ptr + t_offs * n_kv_heads + h, rstd, mask=t_mask)
            rstd2d = rstd[:, None]
            xh1 = x1 * rstd2d
            xh2 = x2 * rstd2d
            if K_EQ_V:
                ov_base = (b * ov_sb + s * ov_ss + h * ov_sh)[:, None]
                tl.store(
                    ov_ptr + ov_base + d_offs[None, :],
                    xh1.to(ov_ptr.dtype.element_ty),
                    mask=mask2d,
                    eviction_policy="evict_first",
                )
                tl.store(
                    ov_ptr + ov_base + HALF_DIM + d_offs[None, :],
                    xh2.to(ov_ptr.dtype.element_ty),
                    mask=mask2d,
                    eviction_policy="evict_first",
                )
            k_ty = ok_ptr.dtype.element_ty
            z1 = _cast_rtne(xh1 * w1, k_ty).to(tl.float32)
            z2 = _cast_rtne(xh2 * w2, k_ty).to(tl.float32)
            cos_base = (b * cos_sb + s * cos_ss)[:, None]
            sin_base = (b * sin_sb + s * sin_ss)[:, None]
            c1 = tl.load(cos_ptr + cos_base + d_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)
            c2 = tl.load(cos_ptr + cos_base + HALF_DIM + d_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)
            s1 = tl.load(sin_ptr + sin_base + d_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)
            s2 = tl.load(sin_ptr + sin_base + HALF_DIM + d_offs[None, :], mask=mask2d, other=0.0).to(tl.float32)
            y1 = _sub_no_fma(_cast_rtne(z1 * c1, k_ty).to(tl.float32), _cast_rtne(z2 * s1, k_ty).to(tl.float32))
            y2 = _add_no_fma(_cast_rtne(z2 * c2, k_ty).to(tl.float32), _cast_rtne(z1 * s2, k_ty).to(tl.float32))
            y_base = (b * ok_sb + s * ok_ss + h * ok_sh)[:, None]
            tl.store(
                ok_ptr + y_base + d_offs[None, :],
                _cast_rtne(y1, k_ty),
                mask=mask2d,
                eviction_policy="evict_first",
            )
            tl.store(
                ok_ptr + y_base + HALF_DIM + d_offs[None, :],
                _cast_rtne(y2, k_ty),
                mask=mask2d,
                eviction_policy="evict_first",
            )
        elif not K_EQ_V:
            h = rem - n_kv_heads
            x_base = (b * v_sb + s * v_ss + h * v_sh)[:, None]
            y_base = (b * ov_sb + s * ov_ss + h * ov_sh)[:, None]
            x1 = tl.load(
                v_ptr + x_base + d_offs[None, :], mask=mask2d, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            x2 = tl.load(
                v_ptr + x_base + HALF_DIM + d_offs[None, :], mask=mask2d, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            mean_sq = (tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) * inv_d
            rstd = tl.rsqrt(mean_sq + eps)
            if STORE_RSTD:
                tl.store(rv_ptr + t_offs * n_kv_heads + h, rstd, mask=t_mask)
            rstd2d = rstd[:, None]
            tl.store(
                ov_ptr + y_base + d_offs[None, :],
                (x1 * rstd2d).to(ov_ptr.dtype.element_ty),
                mask=mask2d,
                eviction_policy="evict_first",
            )
            tl.store(
                ov_ptr + y_base + HALF_DIM + d_offs[None, :],
                (x2 * rstd2d).to(ov_ptr.dtype.element_ty),
                mask=mask2d,
                eviction_policy="evict_first",
            )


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
            q_ty = oq_ptr.dtype.element_ty
            z1 = _cast_rtne(x1 * rstd * w1, q_ty).to(tl.float32)
            z2 = _cast_rtne(x2 * rstd * w2, q_ty).to(tl.float32)
            y1 = _sub_no_fma(_cast_rtne(z1 * c1, q_ty).to(tl.float32), _cast_rtne(z2 * s1, q_ty).to(tl.float32))
            y2 = _add_no_fma(_cast_rtne(z2 * c2, q_ty).to(tl.float32), _cast_rtne(z1 * s2, q_ty).to(tl.float32))
            tl.store(oq_ptr + y_base + offs, _cast_rtne(y1, q_ty))
            tl.store(oq_ptr + y_base + HALF_DIM + offs, _cast_rtne(y2, q_ty))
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
                k_ty = ok_ptr.dtype.element_ty
                z1 = _cast_rtne(xh1 * w1, k_ty).to(tl.float32)
                z2 = _cast_rtne(xh2 * w2, k_ty).to(tl.float32)
                y1 = _sub_no_fma(_cast_rtne(z1 * c1, k_ty).to(tl.float32), _cast_rtne(z2 * s1, k_ty).to(tl.float32))
                y2 = _add_no_fma(_cast_rtne(z2 * c2, k_ty).to(tl.float32), _cast_rtne(z1 * s2, k_ty).to(tl.float32))
                tl.store(ok_ptr + y_base + offs, _cast_rtne(y1, k_ty))
                tl.store(ok_ptr + y_base + HALF_DIM + offs, _cast_rtne(y2, k_ty))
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
            q_ty = dq_ptr.dtype.element_ty
            dy1 = tl.load(dq_ptr + dy_base + offs).to(tl.float32)
            dy2 = tl.load(dq_ptr + dy_base + HALF_DIM + offs).to(tl.float32)
            dz1 = _cast_rtne(
                _add_no_fma(_cast_rtne(dy1 * c1, q_ty).to(tl.float32), _cast_rtne(dy2 * s2, q_ty).to(tl.float32)),
                q_ty,
            ).to(tl.float32)
            dz2 = _cast_rtne(
                _sub_no_fma(_cast_rtne(dy2 * c2, q_ty).to(tl.float32), _cast_rtne(dy1 * s1, q_ty).to(tl.float32)),
                q_ty,
            ).to(tl.float32)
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
                k_ty = dk_ptr.dtype.element_ty
                dyk1 = tl.load(dk_ptr + dyk_base + offs).to(tl.float32)
                dyk2 = tl.load(dk_ptr + dyk_base + HALF_DIM + offs).to(tl.float32)
                dzk1 = _cast_rtne(
                    _add_no_fma(
                        _cast_rtne(dyk1 * c1, k_ty).to(tl.float32), _cast_rtne(dyk2 * s2, k_ty).to(tl.float32)
                    ),
                    k_ty,
                ).to(tl.float32)
                dzk2 = _cast_rtne(
                    _sub_no_fma(
                        _cast_rtne(dyk2 * c2, k_ty).to(tl.float32), _cast_rtne(dyk1 * s1, k_ty).to(tl.float32)
                    ),
                    k_ty,
                ).to(tl.float32)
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


def _launch_fwd_tiled(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    qw_in: torch.Tensor,
    kw_in: torch.Tensor,
    cos_in: torch.Tensor,
    sin_in: torch.Tensor,
    oq: torch.Tensor,
    ok: torch.Tensor,
    ov: torch.Tensor,
    rq: torch.Tensor,
    rk: torch.Tensor,
    rv: torch.Tensor,
    s: int,
    n_tokens: int,
    hq: int,
    hkv: int,
    eps: float,
    q_sb: int,
    q_ss: int,
    q_sh: int,
    k_sb: int,
    k_ss: int,
    k_sh: int,
    v_sb: int,
    v_ss: int,
    v_sh: int,
    oq_sb: int,
    oq_sh: int,
    oq_ss: int,
    ok_sb: int,
    ok_sh: int,
    ok_ss: int,
    ov_sb: int,
    ov_sh: int,
    ov_ss: int,
    cos_sb: int,
    cos_ss: int,
    sin_sb: int,
    sin_ss: int,
    *,
    has_kv: bool,
    k_eq_v: bool,
    store_rstd: bool,
    head_dim: int,
    total_h: int,
) -> None:
    gx = (n_tokens + _FWD_TILED_BLOCK_T - 1) // _FWD_TILED_BLOCK_T
    if gx <= 0 or total_h <= 0:
        return
    eps_f = float(eps)
    ptr_or = (
        q_in.data_ptr()
        | k_in.data_ptr()
        | v_in.data_ptr()
        | qw_in.data_ptr()
        | kw_in.data_ptr()
        | cos_in.data_ptr()
        | sin_in.data_ptr()
        | oq.data_ptr()
        | ok.data_ptr()
        | ov.data_ptr()
        | rq.data_ptr()
        | rk.data_ptr()
        | rv.data_ptr()
    )
    stride_or = (
        q_sb
        | q_ss
        | q_sh
        | k_sb
        | k_ss
        | k_sh
        | v_sb
        | v_ss
        | v_sh
        | oq_sb
        | oq_sh
        | oq_ss
        | ok_sb
        | ok_sh
        | ok_ss
        | ov_sb
        | ov_sh
        | ov_ss
        | cos_sb
        | cos_ss
        | sin_sb
        | sin_ss
    )
    can_direct = (
        ((ptr_or | stride_or) & 15) == 0
        and 0 <= stride_or <= _INT32_MAX
        and n_tokens <= _INT32_MAX
        and not torch.compiler.is_compiling()
    )
    if can_direct:
        dev_idx = q_in.get_device()
        key = (
            dev_idx,
            q_in.dtype,
            k_in.dtype,
            qw_in.dtype,
            kw_in.dtype,
            cos_in.dtype,
            sin_in.dtype,
            oq.dtype,
            has_kv,
            k_eq_v,
            store_rstd,
            head_dim,
            _FWD_TILED_BLOCK_T,
            _FWD_TILED_NUM_WARPS,
        )
        entry = _lookup_compiled(_qkv_norm_rope_fwd_tiled_kernel, dev_idx, _fwd_tiled_cache, key)
        if entry is not None:
            st = _cuda_stream_ptr(q_in.device, dev_idx)
            entry[1](
                gx, total_h, 1, st, entry[2], entry[3], None, None, None,
                q_in, k_in, v_in, qw_in, kw_in, cos_in, sin_in,
                oq, ok, ov, rq, rk, rv,
                s, n_tokens, hq, hkv, eps_f,
                q_sb, q_ss, q_sh, k_sb, k_ss, k_sh, v_sb, v_ss, v_sh,
                oq_sb, oq_sh, oq_ss, ok_sb, ok_sh, ok_ss, ov_sb, ov_sh, ov_ss,
                cos_sb, cos_ss, sin_sb, sin_ss,
            )  # fmt: skip
            return
    ck = _qkv_norm_rope_fwd_tiled_kernel[(gx, total_h)](
        q_in, k_in, v_in, qw_in, kw_in, cos_in, sin_in,
        oq, ok, ov, rq, rk, rv,
        s, n_tokens, hq, hkv, eps_f,
        q_sb, q_ss, q_sh, k_sb, k_ss, k_sh, v_sb, v_ss, v_sh,
        oq_sb, oq_sh, oq_ss, ok_sb, ok_sh, ok_ss, ov_sb, ov_sh, ov_ss,
        cos_sb, cos_ss, sin_sb, sin_ss,
        HAS_KV=has_kv, K_EQ_V=k_eq_v, STORE_RSTD=store_rstd,
        HALF_DIM=head_dim // 2, HEAD_DIM=head_dim, BLOCK_T=_FWD_TILED_BLOCK_T,
        num_warps=_FWD_TILED_NUM_WARPS,
    )  # fmt: skip
    if can_direct:
        _store_compiled(_qkv_norm_rope_fwd_tiled_kernel, dev_idx, _fwd_tiled_cache, key, ck)


def _launch_fwd_1d(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    qw_in: torch.Tensor,
    kw_in: torch.Tensor,
    cos_in: torch.Tensor,
    sin_in: torch.Tensor,
    oq: torch.Tensor,
    ok: torch.Tensor,
    ov: torch.Tensor,
    rq: torch.Tensor,
    rk: torch.Tensor,
    rv: torch.Tensor,
    s: int,
    n_tokens: int,
    chunk_t: int,
    hq: int,
    hkv: int,
    eps: float,
    q_sb: int,
    q_ss: int,
    q_sh: int,
    k_sb: int,
    k_ss: int,
    k_sh: int,
    v_sb: int,
    v_ss: int,
    v_sh: int,
    oq_sb: int,
    oq_sh: int,
    oq_ss: int,
    ok_sb: int,
    ok_sh: int,
    ok_ss: int,
    ov_sb: int,
    ov_sh: int,
    ov_ss: int,
    cos_sb: int,
    cos_ss: int,
    sin_sb: int,
    sin_ss: int,
    *,
    has_kv: bool,
    k_eq_v: bool,
    store_rstd: bool,
    head_dim: int,
    aligned: bool,
    grid_t: int,
    total_h: int,
) -> None:
    if grid_t <= 0 or total_h <= 0:
        return
    eps_f = float(eps)
    num_warps = _num_warps_for_head_dim(head_dim)
    ptr_or = (
        q_in.data_ptr()
        | k_in.data_ptr()
        | v_in.data_ptr()
        | qw_in.data_ptr()
        | kw_in.data_ptr()
        | cos_in.data_ptr()
        | sin_in.data_ptr()
        | oq.data_ptr()
        | ok.data_ptr()
        | ov.data_ptr()
        | rq.data_ptr()
        | rk.data_ptr()
        | rv.data_ptr()
    )
    stride_or = (
        q_sb
        | q_ss
        | q_sh
        | k_sb
        | k_ss
        | k_sh
        | v_sb
        | v_ss
        | v_sh
        | oq_sb
        | oq_sh
        | oq_ss
        | ok_sb
        | ok_sh
        | ok_ss
        | ov_sb
        | ov_sh
        | ov_ss
        | cos_sb
        | cos_ss
        | sin_sb
        | sin_ss
    )
    can_direct = (
        (ptr_or & 15) == 0
        and 0 <= stride_or <= _INT32_MAX
        and n_tokens <= _INT32_MAX
        and not torch.compiler.is_compiling()
    )
    if can_direct:
        dev_idx = q_in.get_device()
        key = (
            dev_idx,
            q_in.dtype,
            k_in.dtype,
            qw_in.dtype,
            kw_in.dtype,
            cos_in.dtype,
            sin_in.dtype,
            oq.dtype,
            has_kv,
            k_eq_v,
            store_rstd,
            head_dim,
            aligned,
            num_warps,
        )
        entry = _lookup_compiled(_qkv_norm_rope_fwd_kernel, dev_idx, _fwd_1d_cache, key)
        if entry is not None:
            st = _cuda_stream_ptr(q_in.device, dev_idx)
            entry[1](
                grid_t, total_h, 1, st, entry[2], entry[3], None, None, None,
                q_in, k_in, v_in, qw_in, kw_in, cos_in, sin_in,
                oq, ok, ov, rq, rk, rv,
                s, n_tokens, chunk_t, hq, hkv, eps_f,
                q_sb, q_ss, q_sh, k_sb, k_ss, k_sh, v_sb, v_ss, v_sh,
                oq_sb, oq_sh, oq_ss, ok_sb, ok_sh, ok_ss, ov_sb, ov_sh, ov_ss,
                cos_sb, cos_ss, sin_sb, sin_ss,
            )  # fmt: skip
            return
    ck = _qkv_norm_rope_fwd_kernel[(grid_t, total_h)](
        q_in, k_in, v_in, qw_in, kw_in, cos_in, sin_in,
        oq, ok, ov, rq, rk, rv,
        s, n_tokens, chunk_t, hq, hkv, eps_f,
        q_sb, q_ss, q_sh, k_sb, k_ss, k_sh, v_sb, v_ss, v_sh,
        oq_sb, oq_sh, oq_ss, ok_sb, ok_sh, ok_ss, ov_sb, ov_sh, ov_ss,
        cos_sb, cos_ss, sin_sb, sin_ss,
        HAS_KV=has_kv, K_EQ_V=k_eq_v, STORE_RSTD=store_rstd,
        HALF_DIM=head_dim // 2, HEAD_DIM=head_dim, ALIGNED=aligned,
        num_warps=num_warps,
    )  # fmt: skip
    if can_direct:
        _store_compiled(_qkv_norm_rope_fwd_kernel, dev_idx, _fwd_1d_cache, key, ck)


def _launch_bwd(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_arg: torch.Tensor,
    qw_in: torch.Tensor,
    kw_in: torch.Tensor,
    cos_in: torch.Tensor,
    sin_in: torch.Tensor,
    rq: torch.Tensor,
    rk: torch.Tensor,
    rv_arg: torch.Tensor,
    dq_in: torch.Tensor,
    dk_in: torch.Tensor,
    dv_in: torch.Tensor,
    dxq: torch.Tensor,
    dxk: torch.Tensor,
    dxv: torch.Tensor,
    dwq_p: torch.Tensor,
    dwk_p: torch.Tensor,
    s: int,
    n_tokens: int,
    hq: int,
    hkv: int,
    q_sb: int,
    q_ss: int,
    q_sh: int,
    k_sb: int,
    k_ss: int,
    k_sh: int,
    v_sb: int,
    v_ss: int,
    v_sh: int,
    dq_sb: int,
    dq_sh: int,
    dq_ss: int,
    dk_sb: int,
    dk_sh: int,
    dk_ss: int,
    dv_sb: int,
    dv_sh: int,
    dv_ss: int,
    dxq_sb: int,
    dxq_ss: int,
    dxq_sh: int,
    dxk_sb: int,
    dxk_ss: int,
    dxk_sh: int,
    dxv_sb: int,
    dxv_ss: int,
    dxv_sh: int,
    cos_sb: int,
    cos_ss: int,
    sin_sb: int,
    sin_ss: int,
    *,
    has_kv: bool,
    k_eq_v: bool,
    needs_dxq: bool,
    needs_dxk: bool,
    needs_dxv: bool,
    needs_dwq: bool,
    needs_dwk: bool,
    head_dim: int,
    aligned: bool,
    p_tok: int,
    total_h: int,
    dev_idx: int,
    stream_ptr: int,
) -> None:
    if p_tok <= 0 or total_h <= 0:
        return
    num_warps = _num_warps_for_head_dim(head_dim)
    ptr_or = (
        q_in.data_ptr()
        | k_in.data_ptr()
        | v_arg.data_ptr()
        | qw_in.data_ptr()
        | kw_in.data_ptr()
        | cos_in.data_ptr()
        | sin_in.data_ptr()
        | rq.data_ptr()
        | rk.data_ptr()
        | rv_arg.data_ptr()
        | dq_in.data_ptr()
        | dk_in.data_ptr()
        | dv_in.data_ptr()
        | dxq.data_ptr()
        | dxk.data_ptr()
        | dxv.data_ptr()
        | dwq_p.data_ptr()
        | dwk_p.data_ptr()
    )
    stride_or = (
        q_sb
        | q_ss
        | q_sh
        | k_sb
        | k_ss
        | k_sh
        | v_sb
        | v_ss
        | v_sh
        | dq_sb
        | dq_sh
        | dq_ss
        | dk_sb
        | dk_sh
        | dk_ss
        | dv_sb
        | dv_sh
        | dv_ss
        | dxq_sb
        | dxq_ss
        | dxq_sh
        | dxk_sb
        | dxk_ss
        | dxk_sh
        | dxv_sb
        | dxv_ss
        | dxv_sh
        | cos_sb
        | cos_ss
        | sin_sb
        | sin_ss
    )
    can_direct = (
        (ptr_or & 15) == 0
        and 0 <= stride_or <= _INT32_MAX
        and n_tokens <= _INT32_MAX
        and not torch.compiler.is_compiling()
    )
    if can_direct:
        key = (
            dev_idx,
            q_in.dtype,
            k_in.dtype,
            qw_in.dtype,
            kw_in.dtype,
            cos_in.dtype,
            sin_in.dtype,
            dq_in.dtype,
            dk_in.dtype,
            dv_in.dtype,
            rq.dtype,
            has_kv,
            k_eq_v,
            needs_dxq,
            needs_dxk,
            needs_dxv,
            needs_dwq,
            needs_dwk,
            head_dim,
            aligned,
            num_warps,
        )
        entry = _lookup_compiled(_qkv_norm_rope_bwd_kernel, dev_idx, _bwd_cache, key)
        if entry is not None:
            entry[1](
                p_tok, total_h, 1, stream_ptr, entry[2], entry[3], None, None, None,
                q_in, k_in, v_arg, qw_in, kw_in, cos_in, sin_in,
                rq, rk, rv_arg,
                dq_in, dk_in, dv_in,
                dxq, dxk, dxv,
                dwq_p, dwk_p,
                s, n_tokens, hq, hkv,
                q_sb, q_ss, q_sh, k_sb, k_ss, k_sh, v_sb, v_ss, v_sh,
                dq_sb, dq_sh, dq_ss, dk_sb, dk_sh, dk_ss, dv_sb, dv_sh, dv_ss,
                dxq_sb, dxq_ss, dxq_sh, dxk_sb, dxk_ss, dxk_sh, dxv_sb, dxv_ss, dxv_sh,
                cos_sb, cos_ss, sin_sb, sin_ss,
            )  # fmt: skip
            return
    ck = _qkv_norm_rope_bwd_kernel[(p_tok, total_h)](
        q_in, k_in, v_arg, qw_in, kw_in, cos_in, sin_in,
        rq, rk, rv_arg,
        dq_in, dk_in, dv_in,
        dxq, dxk, dxv,
        dwq_p, dwk_p,
        s, n_tokens, hq, hkv,
        q_sb, q_ss, q_sh, k_sb, k_ss, k_sh, v_sb, v_ss, v_sh,
        dq_sb, dq_sh, dq_ss, dk_sb, dk_sh, dk_ss, dv_sb, dv_sh, dv_ss,
        dxq_sb, dxq_ss, dxq_sh, dxk_sb, dxk_ss, dxk_sh, dxv_sb, dxv_ss, dxv_sh,
        cos_sb, cos_ss, sin_sb, sin_ss,
        HAS_KV=has_kv, K_EQ_V=k_eq_v,
        NEEDS_DXQ=needs_dxq, NEEDS_DXK=needs_dxk, NEEDS_DXV=needs_dxv,
        NEEDS_DWQ=needs_dwq, NEEDS_DWK=needs_dwk,
        HALF_DIM=head_dim // 2, HEAD_DIM=head_dim, ALIGNED=aligned,
        num_warps=num_warps,
    )  # fmt: skip
    if can_direct:
        _store_compiled(_qkv_norm_rope_bwd_kernel, dev_idx, _bwd_cache, key, ck)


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
        qd = q_in.dtype
        out_dtype = (
            qd
            if (cos_in.dtype == qd and sin_in.dtype == qd)
            else torch.promote_types(torch.promote_types(qd, cos_in.dtype), sin_in.dtype)
        )
        oq = torch.empty((b, hq, s, d), device=q_in.device, dtype=out_dtype)
        n_tokens = b * s
        need_grad = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        rq = torch.empty((n_tokens, hq), device=q_in.device, dtype=torch.float32) if need_grad else oq
        if n_tokens > 0 and hq > 0:
            q_sb, q_ss, q_sh, _ = q_in.stride()
            oq_sb, oq_sh, oq_ss, _ = oq.stride()
            cos_s0, cos_ss, _ = cos_in.stride()
            sin_s0, sin_ss, _ = sin_in.stride()
            cos_sb = 0 if cos_in.shape[0] == 1 else cos_s0
            sin_sb = 0 if sin_in.shape[0] == 1 else sin_s0
            if d <= _FWD_TILED_MAX_HEAD_DIM:
                _launch_fwd_tiled(
                    q_in, q_in, q_in, qw_in, qw_in, cos_in, sin_in,
                    oq, oq, oq, rq, rq, rq,
                    s, n_tokens, hq, 0, eps,
                    q_sb, q_ss, q_sh, 0, 0, 0, 0, 0, 0,
                    oq_sb, oq_sh, oq_ss, 0, 0, 0, 0, 0, 0,
                    cos_sb, cos_ss, sin_sb, sin_ss,
                    has_kv=False, k_eq_v=False, store_rstd=need_grad, head_dim=d, total_h=hq,
                )  # fmt: skip
            else:
                aligned = _is_vec_aligned(q_in, oq, cos_in, sin_in)
                chunk_t, grid_t = _fwd_1d_chunk_and_grid(n_tokens, hq, q_in.get_device())
                _launch_fwd_1d(
                    q_in, q_in, q_in, qw_in, qw_in, cos_in, sin_in,
                    oq, oq, oq, rq, rq, rq,
                    s, n_tokens, chunk_t, hq, 0, eps,
                    q_sb, q_ss, q_sh, 0, 0, 0, 0, 0, 0,
                    oq_sb, oq_sh, oq_ss, 0, 0, 0, 0, 0, 0,
                    cos_sb, cos_ss, sin_sb, sin_ss,
                    has_kv=False, k_eq_v=False, store_rstd=need_grad, head_dim=d,
                    aligned=aligned, grid_t=grid_t, total_h=hq,
                )  # fmt: skip
        if need_grad:
            ctx.set_materialize_grads(False)
            ctx.save_for_backward(q_in, qw_in, cos_in, sin_in, rq)
        return oq

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q: torch.Tensor | None):
        needs_dxq, needs_dwq = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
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
        dev_idx = q_in.get_device()
        stream_ptr = _cuda_stream_ptr(q_in.device, dev_idx)
        p_tok = _bwd_p_tok(n_tokens, hq, dev_idx)
        dwq_p = _stream_dw_scratch(q_in.device, dev_idx, stream_ptr, 0, hq * p_tok, d) if needs_dwq else dxq
        q_sb, q_ss, q_sh, _ = q_in.stride()
        dq_sb, dq_sh, dq_ss, _ = dq_in.stride()
        dxq_sb, dxq_ss, dxq_sh, _ = dxq.stride()
        cos_s0, cos_ss, _ = cos_in.stride()
        sin_s0, sin_ss, _ = sin_in.stride()
        cos_sb = 0 if cos_in.shape[0] == 1 else cos_s0
        sin_sb = 0 if sin_in.shape[0] == 1 else sin_s0
        aligned = _is_vec_aligned(q_in, dq_in, dxq, cos_in, sin_in)
        _launch_bwd(
            q_in, q_in, q_in, qw_in, qw_in, cos_in, sin_in,
            rq, rq, rq,
            dq_in, dq_in, dq_in,
            dxq, dxq, dxq,
            dwq_p, dwq_p,
            s, n_tokens, hq, 0,
            q_sb, q_ss, q_sh, 0, 0, 0, 0, 0, 0,
            dq_sb, dq_sh, dq_ss, 0, 0, 0, 0, 0, 0,
            dxq_sb, dxq_ss, dxq_sh, 0, 0, 0, 0, 0, 0,
            cos_sb, cos_ss, sin_sb, sin_ss,
            has_kv=False, k_eq_v=False,
            needs_dxq=needs_dxq, needs_dxk=False, needs_dxv=False,
            needs_dwq=needs_dwq, needs_dwk=False,
            head_dim=d, aligned=aligned, p_tok=p_tok, total_h=hq,
            dev_idx=dev_idx, stream_ptr=stream_ptr,
        )  # fmt: skip
        dwq = dwq_p.sum(dim=0).to(qw_in.dtype) if needs_dwq else None
        return (dxq if needs_dxq else None), dwq, None, None, None


def _run_qkv_norm_rope_fwd(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    k_eq_v: bool,
    eps: float,
    need_grad: bool,
):
    qw_in = q_weight.contiguous()
    kw_in = k_weight.contiguous()
    cos_in = _ensure_unit_last_stride(cos)
    sin_in = _ensure_unit_last_stride(sin)

    b, s, hq, d = q_in.shape
    hkv = k_in.shape[2]
    n_tokens = b * s
    qd = q_in.dtype
    out_dtype = (
        qd
        if (cos_in.dtype == qd and sin_in.dtype == qd)
        else torch.promote_types(torch.promote_types(qd, cos_in.dtype), sin_in.dtype)
    )
    dev = q_in.device
    oq = torch.empty((b, hq, s, d), device=dev, dtype=out_dtype)
    ok = torch.empty((b, hkv, s, d), device=dev, dtype=out_dtype)
    ov = torch.empty((b, hkv, s, d), device=dev, dtype=k_in.dtype)

    rq = torch.empty((n_tokens, hq), device=dev, dtype=torch.float32) if need_grad else oq
    rk = torch.empty((n_tokens, hkv), device=dev, dtype=torch.float32) if need_grad else ok
    rv = torch.empty((n_tokens, hkv), device=dev, dtype=torch.float32) if (need_grad and not k_eq_v) else ov

    total_h = hq + hkv + (0 if k_eq_v else hkv)
    if n_tokens > 0 and total_h > 0:
        q_sb, q_ss, q_sh, _ = q_in.stride()
        k_sb, k_ss, k_sh, _ = k_in.stride()
        v_sb, v_ss, v_sh = (k_sb, k_ss, k_sh) if k_eq_v else v_in.stride()[:3]
        oq_sb, oq_sh, oq_ss, _ = oq.stride()
        ok_sb, ok_sh, ok_ss, _ = ok.stride()
        ov_sb, ov_sh, ov_ss, _ = ov.stride()
        cos_s0, cos_ss, _ = cos_in.stride()
        sin_s0, sin_ss, _ = sin_in.stride()
        cos_sb = 0 if cos_in.shape[0] == 1 else cos_s0
        sin_sb = 0 if sin_in.shape[0] == 1 else sin_s0
        if d <= _FWD_TILED_MAX_HEAD_DIM:
            _launch_fwd_tiled(
                q_in, k_in, v_in, qw_in, kw_in, cos_in, sin_in,
                oq, ok, ov, rq, rk, rv,
                s, n_tokens, hq, hkv, eps,
                q_sb, q_ss, q_sh, k_sb, k_ss, k_sh, v_sb, v_ss, v_sh,
                oq_sb, oq_sh, oq_ss, ok_sb, ok_sh, ok_ss, ov_sb, ov_sh, ov_ss,
                cos_sb, cos_ss, sin_sb, sin_ss,
                has_kv=True, k_eq_v=k_eq_v, store_rstd=need_grad, head_dim=d, total_h=total_h,
            )  # fmt: skip
        else:
            aligned = (
                _is_vec_aligned(q_in, k_in, oq, ok, ov, cos_in, sin_in)
                if k_eq_v
                else _is_vec_aligned(q_in, k_in, v_in, oq, ok, ov, cos_in, sin_in)
            )
            chunk_t, grid_t = _fwd_1d_chunk_and_grid(n_tokens, total_h, q_in.get_device())
            _launch_fwd_1d(
                q_in, k_in, v_in, qw_in, kw_in, cos_in, sin_in,
                oq, ok, ov, rq, rk, rv,
                s, n_tokens, chunk_t, hq, hkv, eps,
                q_sb, q_ss, q_sh, k_sb, k_ss, k_sh, v_sb, v_ss, v_sh,
                oq_sb, oq_sh, oq_ss, ok_sb, ok_sh, ok_ss, ov_sb, ov_sh, ov_ss,
                cos_sb, cos_ss, sin_sb, sin_ss,
                has_kv=True, k_eq_v=k_eq_v, store_rstd=need_grad, head_dim=d,
                aligned=aligned, grid_t=grid_t, total_h=total_h,
            )  # fmt: skip
    return oq, ok, ov, qw_in, kw_in, cos_in, sin_in, rq, rk, rv, out_dtype


def _run_qkv_norm_rope_bwd(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_arg: torch.Tensor,
    qw_in: torch.Tensor,
    kw_in: torch.Tensor,
    cos_in: torch.Tensor,
    sin_in: torch.Tensor,
    rq: torch.Tensor,
    rk: torch.Tensor,
    rv_arg: torch.Tensor,
    grad_q: torch.Tensor | None,
    grad_k: torch.Tensor | None,
    grad_v: torch.Tensor | None,
    dxq: torch.Tensor,
    dxk: torch.Tensor,
    dxv: torch.Tensor,
    *,
    k_eq_v: bool,
    out_dtype: torch.dtype,
    needs_dxq: bool,
    needs_dxk: bool,
    needs_dxv: bool,
    needs_dwq: bool,
    needs_dwk: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    b, s, hq, d = q_in.shape
    hkv = k_in.shape[2]
    n_tokens = b * s
    dev = q_in.device
    # In real attention backward all three gradients are present; materialize zeros only for partial synthetic calls.
    dq_in = (
        _ensure_unit_last_stride(grad_q)
        if grad_q is not None
        else torch.zeros((b, hq, s, d), device=dev, dtype=out_dtype)
    )
    dk_in = (
        _ensure_unit_last_stride(grad_k)
        if grad_k is not None
        else torch.zeros((b, hkv, s, d), device=dev, dtype=out_dtype)
    )
    dv_in = (
        _ensure_unit_last_stride(grad_v)
        if grad_v is not None
        else torch.zeros((b, hkv, s, d), device=dev, dtype=k_in.dtype)
    )

    total_h = hq + hkv + (0 if k_eq_v else hkv)
    dev_idx = q_in.get_device()
    stream_ptr = _cuda_stream_ptr(dev, dev_idx)
    p_tok = _bwd_p_tok(n_tokens, total_h, dev_idx)

    dwq_p = _stream_dw_scratch(dev, dev_idx, stream_ptr, 0, hq * p_tok, d) if needs_dwq else dxq
    dwk_p = _stream_dw_scratch(dev, dev_idx, stream_ptr, 1, hkv * p_tok, d) if needs_dwk else dxk

    q_sb, q_ss, q_sh, _ = q_in.stride()
    k_sb, k_ss, k_sh, _ = k_in.stride()
    v_sb, v_ss, v_sh = (k_sb, k_ss, k_sh) if k_eq_v else v_arg.stride()[:3]
    dq_sb, dq_sh, dq_ss, _ = dq_in.stride()
    dk_sb, dk_sh, dk_ss, _ = dk_in.stride()
    dv_sb, dv_sh, dv_ss, _ = dv_in.stride()
    dxq_sb, dxq_ss, dxq_sh, _ = dxq.stride()
    dxk_sb, dxk_ss, dxk_sh, _ = dxk.stride()
    dxv_sb, dxv_ss, dxv_sh = (dxk_sb, dxk_ss, dxk_sh) if k_eq_v else dxv.stride()[:3]
    cos_s0, cos_ss, _ = cos_in.stride()
    sin_s0, sin_ss, _ = sin_in.stride()
    cos_sb = 0 if cos_in.shape[0] == 1 else cos_s0
    sin_sb = 0 if sin_in.shape[0] == 1 else sin_s0
    aligned = (
        _is_vec_aligned(q_in, k_in, dq_in, dk_in, dv_in, dxq, dxk, cos_in, sin_in)
        if k_eq_v
        else _is_vec_aligned(q_in, k_in, v_arg, dq_in, dk_in, dv_in, dxq, dxk, dxv, cos_in, sin_in)
    )

    _launch_bwd(
        q_in, k_in, v_arg, qw_in, kw_in, cos_in, sin_in,
        rq, rk, rv_arg,
        dq_in, dk_in, dv_in,
        dxq, dxk, dxv,
        dwq_p, dwk_p,
        s, n_tokens, hq, hkv,
        q_sb, q_ss, q_sh, k_sb, k_ss, k_sh, v_sb, v_ss, v_sh,
        dq_sb, dq_sh, dq_ss, dk_sb, dk_sh, dk_ss, dv_sb, dv_sh, dv_ss,
        dxq_sb, dxq_ss, dxq_sh, dxk_sb, dxk_ss, dxk_sh, dxv_sb, dxv_ss, dxv_sh,
        cos_sb, cos_ss, sin_sb, sin_ss,
        has_kv=True, k_eq_v=k_eq_v,
        needs_dxq=needs_dxq, needs_dxk=needs_dxk, needs_dxv=needs_dxv,
        needs_dwq=needs_dwq, needs_dwk=needs_dwk,
        head_dim=d, aligned=aligned, p_tok=p_tok, total_h=total_h,
        dev_idx=dev_idx, stream_ptr=stream_ptr,
    )  # fmt: skip

    dwq = dwq_p.sum(dim=0).to(qw_in.dtype) if needs_dwq else None
    dwk = dwk_p.sum(dim=0).to(kw_in.dtype) if needs_dwk else None
    return dwq, dwk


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
        nig = ctx.needs_input_grad
        need_grad = nig[0] or nig[1] or nig[2] or nig[3] or nig[4]
        oq, ok, ov, qw_in, kw_in, cos_in, sin_in, rq, rk, rv, out_dtype = _run_qkv_norm_rope_fwd(
            q_in, k_in, v_in, q_weight, k_weight, cos, sin, k_eq_v=k_eq_v, eps=eps, need_grad=need_grad
        )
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
        nig = ctx.needs_input_grad
        needs_dxq = nig[0] and grad_q is not None
        needs_dwq = nig[3] and grad_q is not None
        needs_dxk = nig[1] and (grad_k is not None or (k_eq_v and grad_v is not None))
        needs_dwk = nig[4] and grad_k is not None
        needs_dxv = (not k_eq_v) and nig[2] and grad_v is not None

        if not (needs_dxq or needs_dwq or needs_dxk or needs_dwk or needs_dxv):
            return None, None, None, None, None, None, None, None

        b, s, hq, _ = q_in.shape
        hkv = k_in.shape[2]
        if b * s == 0 or (hq == 0 and hkv == 0):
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

        dev = q_in.device
        dxq = torch.empty(q_in.shape, device=dev, dtype=q_in.dtype) if needs_dxq else q_in
        dxk = torch.empty(k_in.shape, device=dev, dtype=k_in.dtype) if needs_dxk else k_in
        v_arg = k_in if k_eq_v else v_in
        rv_arg = rk if k_eq_v else rv
        dxv = dxk if k_eq_v else (torch.empty(v_in.shape, device=dev, dtype=v_in.dtype) if needs_dxv else v_in)

        dwq, dwk = _run_qkv_norm_rope_bwd(
            q_in, k_in, v_arg, qw_in, kw_in, cos_in, sin_in, rq, rk, rv_arg,
            grad_q, grad_k, grad_v, dxq, dxk, dxv,
            k_eq_v=k_eq_v, out_dtype=ctx.out_dtype,
            needs_dxq=needs_dxq, needs_dxk=needs_dxk, needs_dxv=needs_dxv,
            needs_dwq=needs_dwq, needs_dwk=needs_dwk,
        )  # fmt: skip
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


class _FusedPackedQKVNormRoPE(torch.autograd.Function):
    """Fused QKV RMSNorm + RoPE + transpose reading a packed ``[B, S, total_h * D]`` (or ``[B, S, total_h, D]``)
    joint-projection output in place and writing ``dQKV`` directly into one contiguous packed tensor in backward,
    eliminating split/slice/cat copies on both sides of the projection."""

    @staticmethod
    def forward(
        ctx,
        qkv: torch.Tensor,
        n_q_heads: int,
        n_kv_heads: int,
        head_dim: int,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_eq_v: bool,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qkv_shape = qkv.shape
        b, s = qkv_shape[0], qkv_shape[1]
        total_h = n_q_heads + n_kv_heads + (0 if k_eq_v else n_kv_heads)
        qkv_in = qkv if qkv.is_contiguous() else qkv.contiguous()
        qkv_4d = qkv_in.view(b, s, total_h, head_dim)
        q_in = qkv_4d.narrow(2, 0, n_q_heads)
        k_in = qkv_4d.narrow(2, n_q_heads, n_kv_heads)
        v_in = k_in if k_eq_v else qkv_4d.narrow(2, n_q_heads + n_kv_heads, n_kv_heads)

        nig = ctx.needs_input_grad
        need_grad = nig[0] or nig[4] or nig[5]
        oq, ok, ov, qw_in, kw_in, cos_in, sin_in, rq, rk, rv, out_dtype = _run_qkv_norm_rope_fwd(
            q_in, k_in, v_in, q_weight, k_weight, cos, sin, k_eq_v=k_eq_v, eps=eps, need_grad=need_grad
        )
        if need_grad:
            ctx.set_materialize_grads(False)
            ctx.save_for_backward(
                qkv_4d,
                qw_in,
                kw_in,
                cos_in,
                sin_in,
                rq,
                rk,
                None if k_eq_v else rv,
            )
            ctx.qkv_shape = qkv_shape
            ctx.n_q_heads = n_q_heads
            ctx.n_kv_heads = n_kv_heads
            ctx.k_eq_v = k_eq_v
            ctx.out_dtype = out_dtype
        return oq, ok, ov

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q: torch.Tensor | None, grad_k: torch.Tensor | None, grad_v: torch.Tensor | None):
        qkv_4d, qw_in, kw_in, cos_in, sin_in, rq, rk, rv = ctx.saved_tensors
        hq = ctx.n_q_heads
        hkv = ctx.n_kv_heads
        k_eq_v = ctx.k_eq_v
        nig = ctx.needs_input_grad
        needs_dx = nig[0] and (grad_q is not None or grad_k is not None or grad_v is not None)
        needs_dxq = needs_dx and grad_q is not None
        needs_dxk = needs_dx and (grad_k is not None or (k_eq_v and grad_v is not None))
        needs_dxv = (not k_eq_v) and needs_dx and grad_v is not None
        needs_dwq = nig[4] and grad_q is not None
        needs_dwk = nig[5] and grad_k is not None

        if not (needs_dxq or needs_dxk or needs_dxv or needs_dwq or needs_dwk):
            return None, None, None, None, None, None, None, None, None, None

        b, s, _, _ = qkv_4d.shape
        if b * s == 0 or (hq == 0 and hkv == 0):
            return (
                torch.zeros(ctx.qkv_shape, device=qkv_4d.device, dtype=qkv_4d.dtype) if needs_dx else None,
                None,
                None,
                None,
                torch.zeros_like(qw_in) if needs_dwq else None,
                torch.zeros_like(kw_in) if needs_dwk else None,
                None,
                None,
                None,
                None,
            )

        q_in = qkv_4d.narrow(2, 0, hq)
        k_in = qkv_4d.narrow(2, hq, hkv)
        v_arg = k_in if k_eq_v else qkv_4d.narrow(2, hq + hkv, hkv)
        rv_arg = rk if k_eq_v else rv

        if needs_dx:
            all_written = needs_dxq and needs_dxk and (k_eq_v or needs_dxv)
            dx_qkv = torch.empty_like(qkv_4d) if all_written else torch.zeros_like(qkv_4d)
            dxq = dx_qkv.narrow(2, 0, hq)
            dxk = dx_qkv.narrow(2, hq, hkv)
            dxv = dxk if k_eq_v else dx_qkv.narrow(2, hq + hkv, hkv)
        else:
            dx_qkv = None
            dxq, dxk, dxv = q_in, k_in, v_arg

        dwq, dwk = _run_qkv_norm_rope_bwd(
            q_in, k_in, v_arg, qw_in, kw_in, cos_in, sin_in, rq, rk, rv_arg,
            grad_q, grad_k, grad_v, dxq, dxk, dxv,
            k_eq_v=k_eq_v, out_dtype=ctx.out_dtype,
            needs_dxq=needs_dxq, needs_dxk=needs_dxk, needs_dxv=needs_dxv,
            needs_dwq=needs_dwq, needs_dwk=needs_dwk,
        )  # fmt: skip
        return (
            dx_qkv.view(ctx.qkv_shape) if dx_qkv is not None else None,
            None,
            None,
            None,
            dwq,
            dwk,
            None,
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


def fused_qkv_norm_rope_packed(
    qkv: torch.Tensor,
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    k_eq_v: bool = False,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused QKV RMSNorm + RoPE + transpose directly over a packed ``[B, S, total_h * D]`` joint-projection output."""
    if can_use_fused_qkv_norm_rope_packed(
        qkv, n_q_heads, n_kv_heads, head_dim, q_weight, k_weight, cos, sin, k_eq_v=k_eq_v
    ):
        return _FusedPackedQKVNormRoPE.apply(
            qkv, n_q_heads, n_kv_heads, head_dim, q_weight, k_weight, cos, sin, k_eq_v, eps
        )
    return eager_qkv_norm_rope_packed(
        qkv, n_q_heads, n_kv_heads, head_dim, q_weight, k_weight, cos, sin, k_eq_v=k_eq_v, eps=eps
    )
