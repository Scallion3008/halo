"""Fused MoE sigmoid top-k router kernels and BF16-in/FP32-out Tensor Core router projection.

Replaces SIMT FP32 router GEMMs, ``flat.float()`` activation upcasts, and unfused ``sigmoid + bias + topk + norm``
with Blackwell BF16 Tensor Core matmuls (2-slice BF16 exact backward) and single-pass Triton routing kernels.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag

# ``HALO_FUSED_MOE_ROUTER=0`` runs the MoE router eagerly on CUDA too.
_FUSED_MOE_ROUTER_ENABLED = env_flag("HALO_FUSED_MOE_ROUTER", True)

MAX_FUSED_EXPERTS = 512
MAX_FUSED_TOPK = 16
_WARMUP_TOKENS = 16


def fused_moe_router_enabled() -> bool:
    return _FUSED_MOE_ROUTER_ENABLED


def supports_fused_sigmoid_topk(num_experts: int, top_k: int) -> bool:
    return 1 <= top_k <= num_experts <= MAX_FUSED_EXPERTS and top_k <= MAX_FUSED_TOPK


def _router_block_config(num_experts: int) -> tuple[int, int, int]:
    """``(block_e, block_n, num_warps)`` keyed only by expert count so one binary serves every token count."""
    block_e = max(16, triton.next_power_of_2(num_experts))
    block_n = 8 if block_e > 256 else 16
    return block_e, block_n, 4


def _eager_sigmoid_topk_routing(
    router_logits: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    top_k: int,
    norm_topk_prob: bool,
    scaling_factor: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    scores = router_logits.float().sigmoid()
    sel = scores + bias.float() if bias is not None else scores
    topk_idx = torch.topk(sel, k=top_k, dim=-1, sorted=False)[1]
    topk_weights = scores.gather(1, topk_idx)
    if norm_topk_prob:
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + eps)
    topk_weights = topk_weights * scaling_factor
    return topk_idx, topk_weights


def _split_fp32_to_bf16_pair(grad_logits: torch.Tensor) -> torch.Tensor:
    """Split an fp32 ``[N, E]`` tensor into a concatenated ``[N, 2*E]`` bf16 ``(hi, lo)`` residual pair."""
    g_f32 = grad_logits.float()
    g_hi = g_f32.to(torch.bfloat16)
    g_hi_f32 = g_hi.float()
    g_lo = torch.where(g_f32 == g_hi_f32, torch.zeros_like(g_f32), g_f32 - g_hi_f32).to(torch.bfloat16)
    return torch.cat((g_hi, g_lo), dim=-1)


def _bf16_pair_linear_backward(
    g_split: torch.Tensor,
    flat_2d: torch.Tensor | None,
    weight_2d: torch.Tensor | None,
    *,
    num_experts: int,
    needs_dx: bool,
    needs_dw: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Compute ``dx = (G_hi + G_lo) @ W`` and ``dw = (G_hi + G_lo)^T @ X`` via one BF16 Tensor Core GEMM each."""
    dx: torch.Tensor | None = None
    dw: torch.Tensor | None = None
    if needs_dx:
        assert weight_2d is not None
        w_dup = torch.cat((weight_2d, weight_2d), dim=0)
        dx = torch.mm(g_split, w_dup)
    if needs_dw:
        assert flat_2d is not None
        dw_pair = torch.mm(g_split.t(), flat_2d, out_dtype=torch.float32)
        dw = (dw_pair[:num_experts] + dw_pair[num_experts:]).to(torch.bfloat16)
    return dx, dw


# Token count and runtime routing flags stay unspecialized so one compiled binary serves every batch shape.
@triton.jit(do_not_specialize=["n_tokens", "has_bias", "norm_topk_prob", "scaling_factor", "eps"])
def _sigmoid_topk_fwd_kernel(
    logits_ptr,
    bias_ptr,
    topk_idx_ptr,
    topk_w_ptr,
    topk_p_ptr,
    n_tokens,
    has_bias,
    norm_topk_prob,
    scaling_factor,
    eps,
    NUM_EXPERTS: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Scalar int64 row base + int32 tile offsets keep 128-bit vector loads while supporting >2**31 elements.
    row_base = tl.program_id(0).to(tl.int64) * BLOCK_N
    rem_rows = n_tokens.to(tl.int64) - row_base
    offs_n = tl.arange(0, BLOCK_N)
    offs_e = tl.arange(0, BLOCK_E)
    valid_n = offs_n < rem_rows
    valid_e = offs_e < NUM_EXPERTS
    mask_ne = valid_n[:, None] & valid_e[None, :]

    logits_base = logits_ptr + row_base * NUM_EXPERTS
    idx_base = topk_idx_ptr + row_base * TOP_K
    w_base = topk_w_ptr + row_base * TOP_K
    p_base = topk_p_ptr + row_base * TOP_K

    logits = tl.load(logits_base + offs_n[:, None] * NUM_EXPERTS + offs_e[None, :], mask=mask_ne, other=0.0).to(
        tl.float32
    )
    probs = tl.sigmoid(logits)
    if has_bias:
        bias = tl.load(bias_ptr + offs_e, mask=valid_e, other=0.0).to(tl.float32)
        sel = tl.where(valid_e[None, :], probs + bias[None, :], float("-inf"))
    else:
        sel = tl.where(valid_e[None, :], probs, float("-inf"))

    sum_p = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        best_idx = tl.argmax(sel, axis=1)
        is_best = offs_e[None, :] == best_idx[:, None]
        best_p = tl.sum(tl.where(is_best, probs, 0.0), axis=1)
        sel = tl.where(is_best, float("-inf"), sel)
        tl.store(idx_base + offs_n * TOP_K + k, best_idx.to(tl.int64), mask=valid_n)
        tl.store(p_base + offs_n * TOP_K + k, best_p, mask=valid_n)
        sum_p += best_p

    scale = scaling_factor / (sum_p + eps) if norm_topk_prob else tl.full((BLOCK_N,), scaling_factor, tl.float32)
    for k in tl.static_range(TOP_K):
        pk = tl.load(p_base + offs_n * TOP_K + k, mask=valid_n, other=0.0)
        tl.store(w_base + offs_n * TOP_K + k, pk * scale, mask=valid_n)


@triton.jit(do_not_specialize=["n_tokens", "norm_topk_prob", "scaling_factor", "eps"])
def _sigmoid_topk_bwd_kernel(
    grad_w_ptr,
    topk_p_ptr,
    topk_idx_ptr,
    out_ptr,
    n_tokens,
    norm_topk_prob,
    scaling_factor,
    eps,
    NUM_EXPERTS: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_E: tl.constexpr,
    SPLIT_BF16: tl.constexpr,
):
    row_base = tl.program_id(0).to(tl.int64) * BLOCK_N
    rem_rows = n_tokens.to(tl.int64) - row_base
    offs_n = tl.arange(0, BLOCK_N)
    offs_e = tl.arange(0, BLOCK_E)
    valid_n = offs_n < rem_rows
    valid_e = offs_e < NUM_EXPERTS
    mask_ne = valid_n[:, None] & valid_e[None, :]

    gw_base = grad_w_ptr + row_base * TOP_K
    p_base = topk_p_ptr + row_base * TOP_K
    idx_base = topk_idx_ptr + row_base * TOP_K

    if norm_topk_prob:
        sum_p = tl.zeros((BLOCK_N,), dtype=tl.float32)
        dot_gp = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k in tl.static_range(TOP_K):
            pk = tl.load(p_base + offs_n * TOP_K + k, mask=valid_n, other=0.0).to(tl.float32)
            gk = tl.load(gw_base + offs_n * TOP_K + k, mask=valid_n, other=0.0).to(tl.float32)
            sum_p += pk
            dot_gp += gk * pk
        inv_denom = 1.0 / (sum_p + eps)
        mean_gp = (scaling_factor * dot_gp) * (inv_denom * inv_denom)
    else:
        inv_denom = tl.zeros((BLOCK_N,), dtype=tl.float32)
        mean_gp = tl.zeros((BLOCK_N,), dtype=tl.float32)

    g_fp32 = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        pk = tl.load(p_base + offs_n * TOP_K + k, mask=valid_n, other=0.0).to(tl.float32)
        gk = tl.load(gw_base + offs_n * TOP_K + k, mask=valid_n, other=0.0).to(tl.float32)
        dp = (scaling_factor * gk) * inv_denom - mean_gp if norm_topk_prob else scaling_factor * gk
        gamma = dp * pk * (1.0 - pk)
        idx = tl.load(idx_base + offs_n * TOP_K + k, mask=valid_n, other=-1)
        is_k = offs_e[None, :] == idx[:, None]
        g_fp32 += tl.where(is_k, gamma[:, None], 0.0)

    if SPLIT_BF16:
        g_hi = g_fp32.to(tl.bfloat16)
        g_hi_f32 = g_hi.to(tl.float32)
        g_lo = tl.where(g_fp32 == g_hi_f32, 0.0, g_fp32 - g_hi_f32).to(tl.bfloat16)
        row_stride = 2 * NUM_EXPERTS
        out_base = out_ptr + row_base * row_stride
        tl.store(out_base + offs_n[:, None] * row_stride + offs_e[None, :], g_hi, mask=mask_ne)
        tl.store(out_base + offs_n[:, None] * row_stride + NUM_EXPERTS + offs_e[None, :], g_lo, mask=mask_ne)
    else:
        out_base = out_ptr + row_base * NUM_EXPERTS
        tl.store(out_base + offs_n[:, None] * NUM_EXPERTS + offs_e[None, :], g_fp32, mask=mask_ne)


def _launch_sigmoid_topk_fwd(
    logits: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    top_k: int,
    norm_topk_prob: bool,
    scaling_factor: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_tokens, num_experts = logits.shape
    if not logits.is_contiguous():
        logits = logits.contiguous()
    topk_idx = torch.empty((n_tokens, top_k), device=logits.device, dtype=torch.int64)
    topk_w = torch.empty((n_tokens, top_k), device=logits.device, dtype=torch.float32)
    topk_p = torch.empty((n_tokens, top_k), device=logits.device, dtype=torch.float32)
    if n_tokens == 0:
        return topk_idx, topk_w, topk_p

    if bias is not None:
        if bias.device != logits.device:
            raise RuntimeError(f"Router selection bias is on {bias.device}, expected {logits.device}.")
        bias_t = bias.contiguous().float()
        has_bias = 1
    else:
        # Aligned fp32 dummy pointer keeps pointer dtype/alignment identical to the biased binary.
        bias_t = topk_p
        has_bias = 0

    block_e, block_n, num_warps = _router_block_config(num_experts)
    _sigmoid_topk_fwd_kernel[(triton.cdiv(n_tokens, block_n),)](
        logits,
        bias_t,
        topk_idx,
        topk_w,
        topk_p,
        n_tokens,
        has_bias,
        int(norm_topk_prob),
        float(scaling_factor),
        float(eps),
        NUM_EXPERTS=num_experts,
        TOP_K=top_k,
        BLOCK_E=block_e,
        BLOCK_N=block_n,
        num_warps=num_warps,
    )
    return topk_idx, topk_w, topk_p


def _launch_sigmoid_topk_bwd(
    grad_w: torch.Tensor,
    topk_p: torch.Tensor,
    topk_idx: torch.Tensor,
    *,
    num_experts: int,
    top_k: int,
    norm_topk_prob: bool,
    scaling_factor: float,
    eps: float,
    split_bf16: bool,
) -> torch.Tensor:
    n_tokens = topk_p.shape[0]
    out_cols = 2 * num_experts if split_bf16 else num_experts
    out_dtype = torch.bfloat16 if split_bf16 else torch.float32
    out = torch.empty((n_tokens, out_cols), device=topk_p.device, dtype=out_dtype)
    if n_tokens == 0:
        return out

    if grad_w.dtype != torch.float32:
        grad_w = grad_w.float()
    if not grad_w.is_contiguous():
        grad_w = grad_w.contiguous()

    block_e, block_n, num_warps = _router_block_config(num_experts)
    _sigmoid_topk_bwd_kernel[(triton.cdiv(n_tokens, block_n),)](
        grad_w,
        topk_p,
        topk_idx,
        out,
        n_tokens,
        int(norm_topk_prob),
        float(scaling_factor),
        float(eps),
        NUM_EXPERTS=num_experts,
        TOP_K=top_k,
        BLOCK_N=block_n,
        BLOCK_E=block_e,
        SPLIT_BF16=split_bf16,
        num_warps=num_warps,
    )
    return out


class _BF16ToFP32Linear(torch.autograd.Function):
    """``F.linear(flat.float(), weight.float())`` on BF16 Tensor Cores: exact BF16xBF16->FP32 forward and 2-slice BF16
    Tensor Core backward with no FP32 ``flat`` activation copy."""

    @staticmethod
    def forward(ctx, flat: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            flat_2d = flat.contiguous()
            weight_2d = weight.contiguous()
            logits = torch.mm(flat_2d, weight_2d.t(), out_dtype=torch.float32)
        needs_dx, needs_dw = ctx.needs_input_grad
        ctx.save_for_backward(flat_2d if needs_dw else None, weight_2d if needs_dx else None)
        ctx.flat_shape = flat.shape
        ctx.weight_shape = weight.shape
        return logits

    @staticmethod
    def backward(ctx, grad_logits: torch.Tensor):
        flat_2d, weight_2d = ctx.saved_tensors
        needs_dx, needs_dw = ctx.needs_input_grad
        if not (needs_dx or needs_dw):
            return None, None
        n_tokens = ctx.flat_shape[0]
        num_experts = ctx.weight_shape[0]
        if n_tokens == 0:
            dx = torch.empty(ctx.flat_shape, device=grad_logits.device, dtype=torch.bfloat16) if needs_dx else None
            dw = torch.zeros(ctx.weight_shape, device=grad_logits.device, dtype=torch.bfloat16) if needs_dw else None
            return dx, dw
        with torch.amp.autocast("cuda", enabled=False):
            g_split = _split_fp32_to_bf16_pair(grad_logits)
            dx, dw = _bf16_pair_linear_backward(
                g_split, flat_2d, weight_2d, num_experts=num_experts, needs_dx=needs_dx, needs_dw=needs_dw
            )
        return dx, dw


class _FusedSigmoidTopkRouting(torch.autograd.Function):
    """Fused ``sigmoid -> +bias -> topk -> gather -> renorm -> scale`` over fp32 logits, saving only ``[N, K]``."""

    @staticmethod
    def forward(
        ctx,
        router_logits: torch.Tensor,
        bias: torch.Tensor | None,
        top_k: int,
        norm_topk_prob: bool,
        scaling_factor: float,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast("cuda", enabled=False):
            logits_f32 = router_logits.float() if router_logits.dtype != torch.float32 else router_logits
            topk_idx, topk_w, topk_p = _launch_sigmoid_topk_fwd(
                logits_f32,
                bias,
                top_k=top_k,
                norm_topk_prob=norm_topk_prob,
                scaling_factor=scaling_factor,
                eps=eps,
            )
        ctx.mark_non_differentiable(topk_idx)
        ctx.save_for_backward(topk_idx, topk_p)
        ctx.num_experts = router_logits.shape[-1]
        ctx.logits_dtype = router_logits.dtype
        ctx.top_k = top_k
        ctx.norm_topk_prob = norm_topk_prob
        ctx.scaling_factor = scaling_factor
        ctx.eps = eps
        return topk_idx, topk_w

    @staticmethod
    def backward(ctx, _grad_idx, grad_w: torch.Tensor | None):
        if grad_w is None or not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None
        topk_idx, topk_p = ctx.saved_tensors
        with torch.amp.autocast("cuda", enabled=False):
            grad_logits = _launch_sigmoid_topk_bwd(
                grad_w,
                topk_p,
                topk_idx,
                num_experts=ctx.num_experts,
                top_k=ctx.top_k,
                norm_topk_prob=ctx.norm_topk_prob,
                scaling_factor=ctx.scaling_factor,
                eps=ctx.eps,
                split_bf16=False,
            )
            if ctx.logits_dtype != torch.float32:
                grad_logits = grad_logits.to(ctx.logits_dtype)
        return grad_logits, None, None, None, None, None


class _FusedSigmoidTopkRouter(torch.autograd.Function):
    """End-to-end BF16->FP32 Tensor Core projection + fused sigmoid top-k routing, saving no ``[N, H]`` fp32 copy or
    ``[N, E]`` logits and computing backward ``dx``/``dw`` via 2-slice BF16 Tensor Core GEMMs."""

    @staticmethod
    def forward(
        ctx,
        flat: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        top_k: int,
        norm_topk_prob: bool,
        scaling_factor: float,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast("cuda", enabled=False):
            flat_2d = flat.contiguous()
            weight_2d = weight.contiguous()
            logits = torch.mm(flat_2d, weight_2d.t(), out_dtype=torch.float32)
            topk_idx, topk_w, topk_p = _launch_sigmoid_topk_fwd(
                logits,
                bias,
                top_k=top_k,
                norm_topk_prob=norm_topk_prob,
                scaling_factor=scaling_factor,
                eps=eps,
            )
        ctx.mark_non_differentiable(topk_idx)
        needs_dx = ctx.needs_input_grad[0]
        needs_dw = ctx.needs_input_grad[1]
        ctx.save_for_backward(
            flat_2d if needs_dw else None,
            weight_2d if needs_dx else None,
            topk_idx,
            topk_p,
        )
        ctx.flat_shape = flat.shape
        ctx.weight_shape = weight.shape
        ctx.top_k = top_k
        ctx.norm_topk_prob = norm_topk_prob
        ctx.scaling_factor = scaling_factor
        ctx.eps = eps
        return topk_idx, topk_w

    @staticmethod
    def backward(ctx, _grad_idx, grad_w: torch.Tensor | None):
        needs_dx = ctx.needs_input_grad[0]
        needs_dw = ctx.needs_input_grad[1]
        if grad_w is None or not (needs_dx or needs_dw):
            return None, None, None, None, None, None, None
        flat_2d, weight_2d, topk_idx, topk_p = ctx.saved_tensors
        n_tokens = ctx.flat_shape[0]
        num_experts = ctx.weight_shape[0]
        if n_tokens == 0:
            dx = torch.empty(ctx.flat_shape, device=grad_w.device, dtype=torch.bfloat16) if needs_dx else None
            dw = torch.zeros(ctx.weight_shape, device=grad_w.device, dtype=torch.bfloat16) if needs_dw else None
            return dx, dw, None, None, None, None, None
        with torch.amp.autocast("cuda", enabled=False):
            g_split = _launch_sigmoid_topk_bwd(
                grad_w,
                topk_p,
                topk_idx,
                num_experts=num_experts,
                top_k=ctx.top_k,
                norm_topk_prob=ctx.norm_topk_prob,
                scaling_factor=ctx.scaling_factor,
                eps=ctx.eps,
                split_bf16=True,
            )
            dx, dw = _bf16_pair_linear_backward(
                g_split, flat_2d, weight_2d, num_experts=num_experts, needs_dx=needs_dx, needs_dw=needs_dw
            )
        return dx, dw, None, None, None, None, None


def bf16_to_fp32_linear(flat: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``F.linear(flat.float(), weight.float())`` on BF16 Tensor Cores when enabled on CUDA, else eager fp32."""
    if (
        flat.is_cuda
        and fused_moe_router_enabled()
        and flat.ndim == 2
        and weight.ndim == 2
        and flat.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
    ):
        return _BF16ToFP32Linear.apply(flat, weight)
    with torch.amp.autocast("cuda", enabled=False):
        return F.linear(flat.float(), weight.float())


def fused_sigmoid_topk_routing(
    router_logits: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    top_k: int,
    norm_topk_prob: bool,
    scaling_factor: float,
    eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sigmoid + selection-only bias + top-k + optional renorm + scale; Triton on CUDA, eager fallback otherwise."""
    num_experts = router_logits.shape[-1]
    if (
        router_logits.is_cuda
        and fused_moe_router_enabled()
        and router_logits.ndim == 2
        and supports_fused_sigmoid_topk(num_experts, top_k)
    ):
        return _FusedSigmoidTopkRouting.apply(router_logits, bias, top_k, norm_topk_prob, scaling_factor, eps)
    return _eager_sigmoid_topk_routing(
        router_logits, bias, top_k=top_k, norm_topk_prob=norm_topk_prob, scaling_factor=scaling_factor, eps=eps
    )


def fused_sigmoid_topk_router(
    flat: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    top_k: int,
    norm_topk_prob: bool,
    scaling_factor: float,
    eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """End-to-end router projection and sigmoid top-k selection; fused BF16 Tensor Core + Triton on CUDA."""
    num_experts = weight.shape[0]
    if (
        flat.is_cuda
        and fused_moe_router_enabled()
        and flat.ndim == 2
        and weight.ndim == 2
        and flat.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and supports_fused_sigmoid_topk(num_experts, top_k)
    ):
        return _FusedSigmoidTopkRouter.apply(flat, weight, bias, top_k, norm_topk_prob, scaling_factor, eps)
    return fused_sigmoid_topk_routing(
        bf16_to_fp32_linear(flat, weight),
        bias,
        top_k=top_k,
        norm_topk_prob=norm_topk_prob,
        scaling_factor=scaling_factor,
        eps=eps,
    )


def warm_sigmoid_topk_kernels(
    num_experts: int,
    top_k: int,
    *,
    device: torch.device,
    split_bf16: bool,
    hidden_dim: int | None = None,
) -> None:
    """Precompile forward and backward router Triton kernels (and BF16->FP32 GEMM handle) ahead of DeepEP dispatch."""
    if device.type != "cuda" or not fused_moe_router_enabled() or not supports_fused_sigmoid_topk(num_experts, top_k):
        return
    logits = torch.zeros((_WARMUP_TOKENS, num_experts), device=device, dtype=torch.float32)
    bias = torch.zeros((num_experts,), device=device, dtype=torch.float32)
    topk_idx, topk_w, topk_p = _launch_sigmoid_topk_fwd(
        logits, bias, top_k=top_k, norm_topk_prob=True, scaling_factor=1.0, eps=1e-20
    )
    _launch_sigmoid_topk_bwd(
        topk_w,
        topk_p,
        topk_idx,
        num_experts=num_experts,
        top_k=top_k,
        norm_topk_prob=True,
        scaling_factor=1.0,
        eps=1e-20,
        split_bf16=split_bf16,
    )
    if split_bf16 and hidden_dim is not None:
        flat = torch.zeros((_WARMUP_TOKENS, hidden_dim), device=device, dtype=torch.bfloat16)
        weight = torch.zeros((num_experts, hidden_dim), device=device, dtype=torch.bfloat16)
        g_split = torch.zeros((_WARMUP_TOKENS, 2 * num_experts), device=device, dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", enabled=False):
            torch.mm(flat, weight.t(), out_dtype=torch.float32)
            _bf16_pair_linear_backward(g_split, flat, weight, num_experts=num_experts, needs_dx=True, needs_dw=True)
