"""Fused Gemma-4 router tail (``topk -> softmax -> * per_expert_scale[idx]``).

Replaces the 6-launch PyTorch eager tail (``F.softmax`` over all ``E`` experts, ``topk``, ``sum``, ``div``,
``index_select``, ``mul``) and its 6-launch backward (which also saves the full ``[N, E]`` fp32 probability tensor)
with PyTorch's exact ``torch.topk`` (preserving CUDA's exact tie-breaking order across equal bf16 logits, using fp32
above the bf16 topk crossover) followed by a single direct-launch Triton kernel over only the ``top_k`` winners and an
exact two-kernel backward exploiting the softmax-denominator cancellation identity
(``u = topk(softmax(z)) / sum(topk(softmax(z))) = softmax(z_I)``)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from halo.kernels.indexed_scale import _indexed_scale_bwd_cuda, indexed_scale, warm_indexed_scale_kernel

_MAX_EXPERTS = 256
_MAX_TOP_K = 16
_FWD_ROWS_PER_CTA = 16
_ROWS_PER_CTA = 4
_FP32_TOPK_MIN_ROWS = 2049
_INT32_MAX = 0x7FFFFFFF

_get_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_fwd_cache: dict[tuple, tuple] = {}
_bwd_cache: dict[tuple, tuple] = {}
_dscale_elem_scratch: dict[tuple[int, int], torch.Tensor] = {}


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


def _stream_dscale_elem(device: torch.device, dev_idx: int, stream_ptr: int, n_rows: int, top_k: int) -> torch.Tensor:
    needed = n_rows * top_k
    if torch.cuda.is_current_stream_capturing():
        return torch.empty((n_rows, top_k), dtype=torch.float32, device=device)
    key = (dev_idx, stream_ptr)
    buf = _dscale_elem_scratch.get(key)
    if buf is None or buf.numel() < needed:
        buf = torch.empty(needed, dtype=torch.float32, device=device)
        _dscale_elem_scratch[key] = buf
    return buf[:needed].view(n_rows, top_k)


@triton.jit(do_not_specialize=["n_rows"])
def _fused_router_topk_tail_fwd_kernel(
    top_z_ptr,
    top_idx_ptr,
    scale_ptr,
    out_w_ptr,
    norm_w_ptr,
    n_rows,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    ROWS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    r_offs = pid * ROWS + tl.arange(0, ROWS).to(tl.int64)
    r_mask = r_offs < n_rows
    k_offs = tl.arange(0, K_PAD)
    k_mask = k_offs < TOP_K
    mask = r_mask[:, None] & k_mask[None, :]
    offs = r_offs[:, None] * TOP_K + k_offs[None, :]

    z = tl.load(top_z_ptr + offs, mask=mask, other=-float("inf")).to(tl.float32)
    z = tl.where(k_mask[None, :], z, -float("inf"))
    z_max = tl.max(z, axis=1)[:, None]
    # Exact IEEE exp + round-to-nearest div over the top-K logits matches softmax(z)[I] / sum(softmax(z)[I]) to 1 ULP.
    ex = tl.where(k_mask[None, :], libdevice.exp(z - z_max), 0.0)
    norm_w = tl.div_rn(ex, tl.sum(ex, axis=1)[:, None])

    idx = tl.load(top_idx_ptr + offs, mask=mask, other=0).to(tl.int32)
    scales = tl.load(scale_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    out_w = norm_w * scales

    tl.store(out_w_ptr + offs, out_w, mask=mask)
    tl.store(norm_w_ptr + offs, norm_w, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _fused_router_bwd_scores_kernel(
    grad_w_ptr,
    norm_w_ptr,
    top_idx_ptr,
    scale_ptr,
    d_scores_ptr,
    d_scale_elem_ptr,
    n_rows,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    ROWS: tl.constexpr,
    NEEDS_SCORES: tl.constexpr,
    NEEDS_SCALE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    r_offs = pid * ROWS + tl.arange(0, ROWS).to(tl.int64)
    r_mask = r_offs < n_rows
    k_offs = tl.arange(0, K_PAD)
    k_mask = k_offs < TOP_K
    in_mask = r_mask[:, None] & k_mask[None, :]
    in_offs = r_offs[:, None] * TOP_K + k_offs[None, :]

    g = tl.load(grad_w_ptr + in_offs, mask=in_mask, other=0.0).to(tl.float32)
    u = tl.load(norm_w_ptr + in_offs, mask=in_mask, other=0.0).to(tl.float32)

    if NEEDS_SCALE:
        tl.store(d_scale_elem_ptr + in_offs, g * u, mask=in_mask)

    if NEEDS_SCORES:
        idx = tl.load(top_idx_ptr + in_offs, mask=in_mask, other=0).to(tl.int32)
        s = tl.load(scale_ptr + idx, mask=in_mask, other=0.0).to(tl.float32)
        du = g * s
        c_u = tl.sum(du * u, axis=1)[:, None]
        # Exact gradient through topk(softmax(z)) / sum: dL/dz_{i_k} = u_k * (du_k - c_u), 0 elsewhere.
        dz = tl.where(k_mask[None, :], u * (du - c_u), 0.0)
        e_offs = tl.arange(0, E_PAD)
        e_mask = e_offs < E
        eq = (idx[:, :, None] == e_offs[None, None, :]) & k_mask[None, :, None]
        d_row = tl.sum(tl.where(eq, dz[:, :, None], 0.0), axis=1)
        out_mask = r_mask[:, None] & e_mask[None, :]
        tl.store(
            d_scores_ptr + r_offs[:, None] * E + e_offs[None, :],
            d_row.to(d_scores_ptr.dtype.element_ty),
            mask=out_mask,
        )


def _eager_gemma4_router_tail(
    expert_scores: torch.Tensor, per_expert_scale: torch.Tensor, top_k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    softmax_dtype = torch.promote_types(expert_scores.dtype, torch.float32)
    probs = F.softmax(expert_scores, dim=-1, dtype=softmax_dtype)
    top_k_weights, top_k_index = torch.topk(probs, k=top_k, dim=-1)
    top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
    top_k_weights = top_k_weights * indexed_scale(per_expert_scale, top_k_index)
    return top_k_weights, top_k_index


def _can_use_fused_router(expert_scores: torch.Tensor, per_expert_scale: torch.Tensor, top_k: int) -> bool:
    if (
        not expert_scores.is_cuda
        or not per_expert_scale.is_cuda
        or torch.compiler.is_compiling()
        or expert_scores.ndim < 2
        or per_expert_scale.ndim != 1
        or expert_scores.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or per_expert_scale.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return False
    num_experts = expert_scores.shape[-1]
    return (
        per_expert_scale.shape[0] == num_experts
        and 1 <= num_experts <= _MAX_EXPERTS
        and 1 <= top_k <= min(_MAX_TOP_K, num_experts)
    )


class _FusedGemma4RouterTail(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        expert_scores: torch.Tensor,
        per_expert_scale: torch.Tensor,
        top_k: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prefix_shape = expert_scores.shape[:-1]
        num_experts = expert_scores.shape[-1]
        scores_2d = expert_scores.reshape(-1, num_experts)
        if not scores_2d.is_contiguous():
            scores_2d = scores_2d.contiguous()
        scale_1d = per_expert_scale if per_expert_scale.is_contiguous() else per_expert_scale.contiguous()
        n_rows = scores_2d.shape[0]
        device = scores_2d.device

        if n_rows == 0:
            out_w = torch.empty((0, top_k), device=device, dtype=torch.float32)
            out_idx = torch.empty((0, top_k), device=device, dtype=torch.long)
            norm_w = torch.empty((0, top_k), device=device, dtype=torch.float32)
        else:
            # PyTorch CUDA topk on fp32 avoids slow bf16/fp16 conversions in bitonicSortKVInPlace at large row counts
            # while matching torch.topk(F.softmax(scores, fp32)) tie order bit-for-bit across all row counts.
            topk_in = (
                scores_2d.float()
                if (scores_2d.dtype != torch.float32 and n_rows >= _FP32_TOPK_MIN_ROWS)
                else scores_2d
            )
            top_z, out_idx = torch.topk(topk_in, k=top_k, dim=-1)
            out_w = torch.empty((n_rows, top_k), device=device, dtype=torch.float32)
            norm_w = torch.empty((n_rows, top_k), device=device, dtype=torch.float32)

            k_pad = triton.next_power_of_2(top_k)
            grid_x = triton.cdiv(n_rows, _FWD_ROWS_PER_CTA)
            dev_idx = scores_2d.get_device()
            can_direct = (
                (
                    top_z.data_ptr()
                    | out_idx.data_ptr()
                    | scale_1d.data_ptr()
                    | out_w.data_ptr()
                    | norm_w.data_ptr()
                )
                & 15
            ) == 0 and n_rows <= _INT32_MAX
            fwd_key = (dev_idx, top_z.dtype, scale_1d.dtype, top_k, k_pad, _FWD_ROWS_PER_CTA)
            entry = (
                _lookup_compiled(_fused_router_topk_tail_fwd_kernel, dev_idx, _fwd_cache, fwd_key)
                if can_direct
                else None
            )
            if entry is not None:
                st = _cuda_stream_ptr(device, dev_idx)
                entry[1](
                    grid_x, 1, 1, st, entry[2], entry[3], None, None, None,
                    top_z, out_idx, scale_1d, out_w, norm_w, n_rows,
                )  # fmt: skip
            else:
                ck = _fused_router_topk_tail_fwd_kernel[(grid_x,)](
                    top_z,
                    out_idx,
                    scale_1d,
                    out_w,
                    norm_w,
                    n_rows,
                    TOP_K=top_k,
                    K_PAD=k_pad,
                    ROWS=_FWD_ROWS_PER_CTA,
                    num_warps=4,
                )
                if can_direct:
                    _store_compiled(_fused_router_topk_tail_fwd_kernel, dev_idx, _fwd_cache, fwd_key, ck)

        ctx.save_for_backward(norm_w, out_idx, scale_1d)
        ctx.orig_scores_shape = expert_scores.shape
        ctx.scores_dtype = expert_scores.dtype
        ctx.num_experts = num_experts
        ctx.top_k = top_k
        ctx.mark_non_differentiable(out_idx)
        ctx.set_materialize_grads(False)
        return out_w.view(*prefix_shape, top_k), out_idx.view(*prefix_shape, top_k)

    @staticmethod
    def backward(ctx, grad_out_w: torch.Tensor | None, _grad_out_idx: torch.Tensor | None):
        needs_scores, needs_scale = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if grad_out_w is None or not (needs_scores or needs_scale):
            return None, None, None

        norm_w, out_idx, scale_1d = ctx.saved_tensors
        num_experts = ctx.num_experts
        top_k = ctx.top_k
        n_rows = norm_w.shape[0]
        device = norm_w.device

        if n_rows == 0:
            d_scores = (
                torch.zeros(ctx.orig_scores_shape, device=device, dtype=ctx.scores_dtype) if needs_scores else None
            )
            d_scale = torch.zeros(num_experts, device=device, dtype=scale_1d.dtype) if needs_scale else None
            return d_scores, d_scale, None

        grad_2d = grad_out_w.reshape(n_rows, top_k)
        if not grad_2d.is_contiguous():
            grad_2d = grad_2d.contiguous()

        dev_idx = norm_w.get_device()
        st = _cuda_stream_ptr(device, dev_idx)
        d_scores = (
            torch.empty((n_rows, num_experts), device=device, dtype=ctx.scores_dtype) if needs_scores else norm_w
        )
        d_scale_elem = _stream_dscale_elem(device, dev_idx, st, n_rows, top_k) if needs_scale else norm_w

        e_pad = triton.next_power_of_2(num_experts)
        k_pad = triton.next_power_of_2(top_k)
        grid_x = triton.cdiv(n_rows, _ROWS_PER_CTA)
        ptr_or = (
            grad_2d.data_ptr()
            | norm_w.data_ptr()
            | out_idx.data_ptr()
            | scale_1d.data_ptr()
            | d_scores.data_ptr()
            | d_scale_elem.data_ptr()
        )
        can_direct = (ptr_or & 15) == 0 and n_rows <= _INT32_MAX
        bwd_key = (
            dev_idx,
            grad_2d.dtype,
            scale_1d.dtype,
            d_scores.dtype,
            num_experts,
            e_pad,
            top_k,
            k_pad,
            _ROWS_PER_CTA,
            needs_scores,
            needs_scale,
        )
        entry = _lookup_compiled(_fused_router_bwd_scores_kernel, dev_idx, _bwd_cache, bwd_key) if can_direct else None
        if entry is not None:
            entry[1](
                grid_x, 1, 1, st, entry[2], entry[3], None, None, None,
                grad_2d, norm_w, out_idx, scale_1d, d_scores, d_scale_elem, n_rows,
            )  # fmt: skip
        else:
            ck = _fused_router_bwd_scores_kernel[(grid_x,)](
                grad_2d,
                norm_w,
                out_idx,
                scale_1d,
                d_scores,
                d_scale_elem,
                n_rows,
                E=num_experts,
                E_PAD=e_pad,
                TOP_K=top_k,
                K_PAD=k_pad,
                ROWS=_ROWS_PER_CTA,
                NEEDS_SCORES=needs_scores,
                NEEDS_SCALE=needs_scale,
                num_warps=4,
            )
            if can_direct:
                _store_compiled(_fused_router_bwd_scores_kernel, dev_idx, _bwd_cache, bwd_key, ck)

        d_scale = _indexed_scale_bwd_cuda(d_scale_elem, out_idx, num_experts, scale_1d.dtype) if needs_scale else None
        return (d_scores.view(ctx.orig_scores_shape) if needs_scores else None), d_scale, None


def fused_gemma4_router_tail(
    expert_scores: torch.Tensor,
    per_expert_scale: torch.Tensor,
    top_k: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``top_k_weights, top_k_index`` for Gemma-4's router tail using ``torch.topk`` + a fused Triton tail:

    ``probs = softmax(expert_scores, dim=-1, dtype=fp32)``,
    ``top_k_w, top_k_idx = topk(probs, k=top_k, dim=-1)``,
    ``top_k_w = (top_k_w / top_k_w.sum(-1, keepdim=True)) * per_expert_scale[top_k_idx]``.
    """
    if _can_use_fused_router(expert_scores, per_expert_scale, top_k):
        return _FusedGemma4RouterTail.apply(expert_scores, per_expert_scale, top_k)
    return _eager_gemma4_router_tail(expert_scores, per_expert_scale, top_k)


def warm_fused_router_kernels(
    num_experts: int,
    top_k: int,
    device: torch.device,
    dtype: torch.dtype,
    scale_dtype: torch.dtype | None = None,
) -> None:
    """Precompile the fused router forward/backward and ``indexed_scale`` backward binaries for ``dtype``."""
    if device.type != "cuda":
        return
    s_dtype = dtype if scale_dtype is None else scale_dtype
    scores = torch.zeros((4, num_experts), device=device, dtype=dtype, requires_grad=True)
    scale = torch.ones((num_experts,), device=device, dtype=s_dtype, requires_grad=True)
    if not _can_use_fused_router(scores, scale, top_k):
        return
    warm_indexed_scale_kernel(num_experts, device, s_dtype)
    with torch.enable_grad():
        top_w, _ = fused_gemma4_router_tail(scores, scale, top_k=top_k)
        torch.autograd.grad(top_w.sum(), (scores, scale))
    if dtype != torch.float32:
        # Also warm the fp32 top_z forward variant used when n_rows >= _FP32_TOPK_MIN_ROWS so no JIT happens mid-run.
        scores_f32 = torch.zeros((4, num_experts), device=device, dtype=torch.float32)
        with torch.no_grad():
            fused_gemma4_router_tail(scores_f32, scale.detach(), top_k=top_k)
