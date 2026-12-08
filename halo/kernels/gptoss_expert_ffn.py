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

# QuACK keys a host launch plan on every operand's shape, and a receive's length is new on nearly every call: cold, the
# six GEMMs' plans cost about 0.4 ms of host time per forward and backward on H200. Padded to a multiple of this many
# rows, a receive reuses the plans of earlier ones; the padding costs only its memory, as no GEMM's groups reach it.
FUSED_EXPERT_FFN_ROW_MULTIPLE = 256
# Only a receive below this many rows is padded. A larger one has GPU time enough that warm plans gain under 1%
# (gpt-oss-20b at ep2 on H200, 4k x1), and the max-batch points it comes from must not grow their peak memory.
FUSED_EXPERT_FFN_PADDED_MAX_ROWS = 12288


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
        return _zero_padding(out, expert_ids.shape[0])

    @staticmethod
    def backward(ctx, grad_out):
        tokens, gate_up, down, preact, postact, cu_seqlens, expert_ids = ctx.saved_tensors
        kernels, needs = ctx.kernels, ctx.needs_input_grad
        grad_out = grad_out.contiguous()
        grad_pre = kernels.down_dgrad_dact(
            grad_out, down.transpose(-2, -1), preact, cu_seqlens_m=cu_seqlens, tuned=False
        )["D"]
        experts, receive = gate_up.shape[0], expert_ids.shape[0]
        grads = (
            _zero_padding(
                kernels.gemm(grad_pre, gate_up.transpose(-2, -1), cu_seqlens_m=cu_seqlens, tuned=False), receive
            )
            if needs[0]
            else None,
            kernels.gemm(tokens.T, grad_pre, cu_seqlens_k=cu_seqlens, tuned=False) if needs[1] else None,
            expert_bias_grad(grad_pre[:receive], expert_ids, experts) if needs[2] else None,
            kernels.gemm(postact.T, grad_out, cu_seqlens_k=cu_seqlens, tuned=False) if needs[3] else None,
            expert_bias_grad(grad_out[:receive], expert_ids, experts) if needs[4] else None,
        )
        return *grads, None, None, None


def _zero_padding(rows: torch.Tensor, receive: int) -> torch.Tensor:
    """``rows`` with those past the ``receive`` sorted ones, which no varlen GEMM writes, zeroed."""
    if rows.shape[0] > receive:
        rows[receive:].zero_()
    return rows


def resolve_fused_expert_ffn_rows(receive: int) -> int:
    """The rows :func:`fused_expert_ffn` takes a receive of ``receive`` sorted rows in, padding past them included."""
    if receive >= FUSED_EXPERT_FFN_PADDED_MAX_ROWS:
        return receive
    return -(-receive // FUSED_EXPERT_FFN_ROW_MULTIPLE) * FUSED_EXPERT_FFN_ROW_MULTIPLE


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
    ``[R, H]``: ``offs`` ends each expert's rows and ``expert_ids`` names the expert of each of the first ``offs[-1]``;
    ``gate_up`` ``[E, H, 2M]`` and its bias ``[E, 2M]`` are interleaved, ``down`` is ``[E, M, H]``. The rows after
    ``offs[-1]`` are padding, in no expert's group and zero in the output and in the tokens' gradient. Needs
    :func:`supports_fused_expert_ffn`."""
    kernels = _fused_kernels(tokens.device, alpha, limit)
    cu_seqlens = F.pad(offs.to(torch.int32), (1, 0))
    return _FusedExpertFFN.apply(
        tokens.contiguous(), gate_up, gate_up_bias, down, down_bias, cu_seqlens, expert_ids, kernels
    )
