"""gpt-oss's grouped expert FFN as QuACK varlen GEMMs on sm_90, with gate and up interleaved ``[g0, u0, g1, u1, ...]``
along the first projection's output: its expert bias and the clamped SwiGLU run in that GEMM's epilogue, the second
projection's bias in its own, and the activation gradient in the epilogue of the GEMM that produces its input. One
QuACK compile serves every row count. ``HALO_GPTOSS_FUSED_EXPERT_FFN=0`` turns it off."""

import functools
from collections.abc import Callable
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch.autograd import Function

from halo.env import env_flag
from halo.kernels.grouped_mm import find_quack_gemm
from halo.kernels.moe_permute import expert_bias_grad

# QuACK builds a host launch plan per receive length, about 0.2 ms per call over the FFN's six QuACK GEMMs, which a
# host-bound step pays in full. On gpt-oss-20b at ep2 on H200 the fused FFN loses at 8K rows per rank and wins from
# 16K, so below this the layer keeps its unfused kernels.
FUSED_EXPERT_FFN_MIN_ROWS = 12288


class _FusedKernels(NamedTuple):
    # (tokens, gate_up, bias=, cu_seqlens_m=) -> {"D": preact, "postact": the activation}, both bf16.
    gate_up_act: Callable
    # (grad_out, downᵀ, preact, cu_seqlens_m=) -> {"D": the preact gradient, interleaved as preact}.
    down_dgrad_dact: Callable
    gemm: Callable


@functools.cache
def _fused_kernels(device: torch.device, alpha: float, limit: float) -> _FusedKernels | None:
    """The fused GEMMs where :func:`find_quack_gemm` finds QuACK, else ``None``. QuACK's compile key fingerprints each
    epilogue's closure, so ``alpha`` and ``limit`` select their own kernels."""
    gemm = find_quack_gemm(device)
    if gemm is None:
        return None
    try:
        from quack.activation import (  # noqa: PLC0415 — optional dep, absent off the CUDA images
            dswiglu_oai,
            swiglu_oai,
        )
        from quack.epilogue.frontend import gemm_epilogue  # noqa: PLC0415
        from quack.epilogue.math import pack, unpack  # noqa: PLC0415
        from quack.epilogue.ops import RowVecLoad  # noqa: PLC0415
    except ImportError:
        return None

    # Pinned as a per-expert row vector: inferred from its shape, the [E, 2M] bias reads as an [M, 2M] tile when a
    # receive holds one row per expert, and as ambiguous when the rows equal 2M.
    @gemm_epilogue(outputs=("postact",), mode="acc_pair", ops={"bias": RowVecLoad("bias")})
    def gate_up_act(acc, bias):
        gate, up = unpack(acc + bias)
        return {"postact": swiglu_oai(gate, up, alpha=alpha, limit=limit), "D": pack(gate, up)}

    @gemm_epilogue(mode="packed_cd_b16x2")
    def down_dgrad_dact(acc, c):
        gate, up = unpack(c)
        grad_gate, grad_up, _ = dswiglu_oai(gate, up, acc, alpha=alpha, limit=limit)
        return {"D": pack(grad_gate, grad_up)}

    return _FusedKernels(gate_up_act, down_dgrad_dact, gemm)


def fused_expert_ffn_enabled() -> bool:
    """``HALO_GPTOSS_FUSED_EXPERT_FFN``, which every rank must agree on: it decides a layer's expert parameters."""
    return env_flag("HALO_GPTOSS_FUSED_EXPERT_FFN", True)


def supports_fused_expert_ffn(device: torch.device, alpha: float, limit: float) -> bool:
    return fused_expert_ffn_enabled() and _fused_kernels(device, alpha, limit) is not None


class _FusedExpertFFN(Function):
    @staticmethod
    def forward(ctx, tokens, gate_up, gate_up_bias, down, down_bias, cu_seqlens, expert_ids, kernels):
        fc1 = kernels.gate_up_act(tokens, gate_up, cu_seqlens_m=cu_seqlens, bias=gate_up_bias, tuned=False)
        preact, postact = fc1["D"], fc1["postact"]
        out = kernels.gemm(postact, down, bias=down_bias, cu_seqlens_m=cu_seqlens, tuned=False)
        ctx.save_for_backward(tokens, gate_up, down, preact, postact, cu_seqlens, expert_ids)
        ctx.kernels = kernels
        return out

    @staticmethod
    def backward(ctx, grad_out):
        tokens, gate_up, down, preact, postact, cu_seqlens, expert_ids = ctx.saved_tensors
        kernels, needs = ctx.kernels, ctx.needs_input_grad
        grad_out = grad_out.contiguous()
        grad_pre = kernels.down_dgrad_dact(
            grad_out, down.transpose(-2, -1), preact, cu_seqlens_m=cu_seqlens, tuned=False
        )["D"]
        experts = gate_up.shape[0]
        grads = (
            kernels.gemm(grad_pre, gate_up.transpose(-2, -1), cu_seqlens_m=cu_seqlens, tuned=False)
            if needs[0]
            else None,
            kernels.gemm(tokens.T, grad_pre, cu_seqlens_k=cu_seqlens, tuned=False) if needs[1] else None,
            expert_bias_grad(grad_pre, expert_ids, experts) if needs[2] else None,
            kernels.gemm(postact.T, grad_out, cu_seqlens_k=cu_seqlens, tuned=False) if needs[3] else None,
            expert_bias_grad(grad_out, expert_ids, experts) if needs[4] else None,
        )
        return *grads, None, None, None


def fused_expert_ffn(
    tokens: torch.Tensor,
    gate_up: torch.Tensor,
    gate_up_bias: torch.Tensor,
    down: torch.Tensor,
    down_bias: torch.Tensor,
    offs: torch.Tensor,
    expert_ids: torch.Tensor,
    *,
    alpha: float,
    limit: float,
) -> torch.Tensor:
    """``down(swiglu(tokens @ gate_up + gate_up_bias)) + down_bias`` per expert over expert-sorted bf16 ``tokens``
    ``[T, H]``, where ``offs`` ends each expert's rows and ``expert_ids`` names each row's: ``gate_up`` ``[E, H, 2M]``
    and its bias ``[E, 2M]`` interleaved, ``down`` ``[E, M, H]``. Needs :func:`supports_fused_expert_ffn`."""
    kernels = _fused_kernels(tokens.device, alpha, limit)
    cu_seqlens = F.pad(offs.to(torch.int32), (1, 0))
    return _FusedExpertFFN.apply(
        tokens.contiguous(), gate_up, gate_up_bias, down, down_bias, cu_seqlens, expert_ids, kernels
    )


def warm_fused_expert_ffn(
    gate_up: torch.Tensor,
    gate_up_bias: torch.Tensor,
    down: torch.Tensor,
    down_bias: torch.Tensor,
    *,
    alpha: float,
    limit: float,
) -> None:
    """Call with grad enabled. Runs :func:`fused_expert_ffn` forward and backward over zero tokens, one row per expert,
    compiling every kernel it launches; the weights receive no gradient."""
    experts, hidden = gate_up.shape[:2]
    device = gate_up.device
    tokens = torch.zeros((experts, hidden), device=device, dtype=gate_up.dtype, requires_grad=True)
    weights = [w.detach().requires_grad_() for w in (gate_up, gate_up_bias, down, down_bias)]
    offs = torch.arange(1, experts + 1, device=device, dtype=torch.int32)
    out = fused_expert_ffn(tokens, *weights, offs, torch.arange(experts, device=device), alpha=alpha, limit=limit)
    torch.autograd.grad(out.sum(), (tokens, *weights))
