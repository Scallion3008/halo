"""gpt-oss's grouped expert FFN as QuACK varlen GEMMs on sm_90, with gate and up interleaved ``[g0, u0, g1, u1, ...]``
along the first projection's output: its expert bias and the clamped SwiGLU run in that GEMM's epilogue, the second
projection's bias in its own, and the activation gradient in the epilogue of the GEMM that produces its input. A padded
receive's epilogues round where the unfused grouped GEMMs and Triton GLU do; a larger one's run QuACK's faster forms.
One QuACK compile per set serves every row count. ``HALO_GPTOSS_FUSED_EXPERT_FFN=0`` turns it off."""

import functools
import math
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

# The (device, alpha, limit) whose two epilogue sets have both compiled.
_warmed_epilogue_sets: set[tuple] = set()


class _FusedKernels(NamedTuple):
    # (tokens, gate_up, bias=, cu_seqlens_m=) -> {"D": preact, "postact": the activation}, both bf16.
    gate_up_act: Callable
    # (postact, down, bias=, cu_seqlens_m=) -> {"D": the expert output}; None adds the bias in ``gemm``'s own epilogue.
    down_proj: Callable | None
    # (grad_out, downᵀ, preact, cu_seqlens_m=) -> {"D": the preact gradient, interleaved as preact}.
    down_dgrad_dact: Callable
    gemm: Callable


def _fast_epilogues(alpha: float, limit: float) -> tuple[Callable, None, Callable]:
    """QuACK's ``swiglu_oai`` over the fp32 accumulators plus the bias, and its gradient over the fp32 dgrad: fewer
    roundings than the unfused path, so the trained model differs from it at the rounding level."""
    from quack.activation import dswiglu_oai, swiglu_oai  # noqa: PLC0415 — optional dep, absent off the CUDA images
    from quack.epilogue.frontend import gemm_epilogue  # noqa: PLC0415
    from quack.epilogue.math import pack, unpack  # noqa: PLC0415
    from quack.epilogue.ops import RowVecLoad  # noqa: PLC0415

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

    return gate_up_act, None, down_dgrad_dact


def _exact_epilogues(alpha: float, limit: float) -> tuple[Callable, Callable, Callable]:
    """The unfused path's numerics bit for bit, but in a rare one-ulp case."""
    import cutlass  # noqa: PLC0415 — optional dep, absent off the CUDA images
    from cutlass.cute import arch as cute_arch  # noqa: PLC0415
    from cutlass.cute import math as cute_math  # noqa: PLC0415
    from quack.epilogue.frontend import gemm_epilogue  # noqa: PLC0415
    from quack.epilogue.math import pack, unpack  # noqa: PLC0415
    from quack.epilogue.ops import RowVecLoad  # noqa: PLC0415

    # The unfused path, op for op: each grouped GEMM's output rounds to bf16 before its bias add, which rounds again,
    # and fused_glu's Triton kernels run on those bf16 values in fp32. Explicitly rounded products and sums keep the
    # compiler from contracting any pair into an FMA that Triton doesn't emit; its one FMA is spelled out below.
    rounding = cute_math.RoundingMode.NEAREST_EVEN
    mul = functools.partial(cute_math.mul, rounding=rounding)
    add = functools.partial(cute_math.add, rounding=rounding)
    fma = functools.partial(cute_math.fma, rounding=rounding)

    def bf16(x):
        return x.to(cutlass.BFloat16).to(cutlass.Float32)

    def sigmoid(x):
        """``tl.sigmoid`` as Triton lowers it, ``1 / (1 + exp(-x))`` with the exp an ``ex2.approx`` of ``-x * log2(e)``
        and the quotient a ``div.full``, in fewer instructions. Flushing an exp below 2**-126 to zero leaves ``1 + exp``
        at 1, and ``div.full`` of 1 by a denominator above 2**126 is a quarter of the reciprocal of a quarter of it."""
        denom = add(cute_math.exp2(mul(-x, math.log2(math.e)), approx=True, ftz=True), 1.0)
        scale = cutlass.Float32(
            cutlass.select_(denom > 2.0**126, cutlass.Float32(0.25).ir_value(), cutlass.Float32(1.0).ir_value())
        )
        return mul(cute_math.rcp(mul(denom, scale), approx=True, ftz=True), scale)

    def indicator(inside):
        """1.0 where ``inside`` holds, else 0.0: multiplied into a gradient as Triton does, keeping a masked zero's
        sign."""
        return cutlass.Float32(
            cutlass.select_(inside, cutlass.Float32(1.0).ir_value(), cutlass.Float32(0.0).ir_value())
        )

    def clamped_glu_terms(gate, up):
        """fused_glu's ``_clamped_glu_terms`` with ``UP_PLUS_ONE``: the clamped ``up + 1``, the clamped gate times
        ``alpha``, the sigmoid of that and the GLU."""
        # One min.f32 or max.f32 each, as Triton emits; the DSL's own min and max compile to compares and selects.
        up_g = add(cute_arch.fmin(cute_arch.fmax(up, -limit), limit), 1.0)
        gate_a = cute_arch.fmin(gate, limit)
        gate_alpha = mul(gate_a, alpha)
        s = sigmoid(gate_alpha)
        return up_g, gate_alpha, s, mul(gate_a, s)

    # The bias pinned as in _fast_epilogues.
    @gemm_epilogue(outputs=("postact",), mode="acc_pair", ops={"bias": RowVecLoad("bias")})
    def gate_up_act(acc, bias):
        (gate_acc, up_acc), (gate_bias, up_bias) = unpack(acc), unpack(bias)
        gate, up = bf16(add(bf16(gate_acc), gate_bias)), bf16(add(bf16(up_acc), up_bias))
        up_g, _, _, glu = clamped_glu_terms(gate, up)
        return {"postact": mul(glu, up_g), "D": pack(gate, up)}

    @gemm_epilogue(ops={"bias": RowVecLoad("bias")})
    def down_proj(acc, bias):
        return {"D": add(bf16(acc), bias)}

    @gemm_epilogue(mode="packed_cd_b16x2")
    def down_dgrad_dact(acc, c):
        gate, up = unpack(c)
        dout = bf16(acc)
        up_g, gate_alpha, s, glu = clamped_glu_terms(gate, up)
        dglu = fma(mul(gate_alpha, s), 1.0 - s, s)
        # As in torch, the bound itself is inside the clamp's pass-through interval.
        up_in = indicator((up >= -limit) & (up <= limit))
        gate_in = indicator(gate <= limit)
        return {"D": pack(mul(mul(mul(dout, up_g), dglu), gate_in), mul(mul(dout, glu), up_in))}

    return gate_up_act, down_proj, down_dgrad_dact


@functools.cache
def _fused_kernels(device: torch.device, alpha: float, limit: float, exact: bool) -> _FusedKernels | None:
    """The fused GEMMs where :func:`find_quack_gemm` finds QuACK, else ``None``, with the epilogues of
    :func:`_exact_epilogues` or :func:`_fast_epilogues`. QuACK's compile key fingerprints each epilogue's closure, so
    ``alpha`` and ``limit`` select their own kernels."""
    gemm = find_quack_gemm(device)
    if gemm is None:
        return None
    try:
        epilogues = (_exact_epilogues if exact else _fast_epilogues)(alpha, limit)
    except ImportError:
        return None
    return _FusedKernels(*epilogues, gemm)


def fused_expert_ffn_enabled() -> bool:
    """``HALO_GPTOSS_FUSED_EXPERT_FFN``, which every rank must agree on: it decides a layer's expert parameters."""
    return env_flag("HALO_GPTOSS_FUSED_EXPERT_FFN", True)


def supports_fused_expert_ffn(device: torch.device, alpha: float, limit: float) -> bool:
    kernels = (_fused_kernels(device, alpha, limit, exact) for exact in (False, True))
    return fused_expert_ffn_enabled() and all(k is not None for k in kernels)


def _forward_gemms(kernels: _FusedKernels, *operands: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The preact, its activation and the expert output over :func:`fused_expert_ffn`'s ``operands``, the rows past
    the receive unwritten."""
    tokens, gate_up, gate_up_bias, down, down_bias, cu_seqlens = operands
    fc1 = kernels.gate_up_act(tokens, gate_up, cu_seqlens_m=cu_seqlens, bias=gate_up_bias, tuned=False)
    preact, postact = fc1["D"], fc1["postact"]
    if kernels.down_proj is None:
        out = kernels.gemm(postact, down, bias=down_bias, cu_seqlens_m=cu_seqlens, tuned=False)
    else:
        out = kernels.down_proj(postact, down, cu_seqlens_m=cu_seqlens, bias=down_bias, tuned=False)["D"]
    return preact, postact, out


class _FusedExpertFFN(Function):
    @staticmethod
    def forward(ctx, tokens, gate_up, gate_up_bias, down, down_bias, cu_seqlens, expert_ids, kernels):
        preact, postact, out = _forward_gemms(kernels, tokens, gate_up, gate_up_bias, down, down_bias, cu_seqlens)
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


def _is_padded(receive: int) -> bool:
    return receive < FUSED_EXPERT_FFN_PADDED_MAX_ROWS


def resolve_fused_expert_ffn_rows(receive: int) -> int:
    """The rows :func:`fused_expert_ffn` takes a receive of ``receive`` sorted rows in, padding past them included."""
    if not _is_padded(receive):
        return receive
    return -(-receive // FUSED_EXPERT_FFN_ROW_MULTIPLE) * FUSED_EXPERT_FFN_ROW_MULTIPLE


def _warm_other_epilogues(exact: bool, alpha: float, limit: float, *operands: torch.Tensor) -> None:
    """Compile the epilogue set a first receive doesn't take, on that receive's ``operands``: the EP warm-up runs only
    padded receives, and a set compiling at a later one would stall every peer mid-run."""
    tokens, _, _, down, _, cu_seqlens = operands
    if (tokens.device, alpha, limit) in _warmed_epilogue_sets:
        return
    _warmed_epilogue_sets.add((tokens.device, alpha, limit))
    other = _fused_kernels(tokens.device, alpha, limit, not exact)
    with torch.no_grad():
        preact, _, out = _forward_gemms(other, *operands)
        other.down_dgrad_dact(
            torch.zeros_like(out), down.transpose(-2, -1), preact, cu_seqlens_m=cu_seqlens, tuned=False
        )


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
    # A padded receive, from short rows where a run's first steps are chaotic, trains what the unfused path trains. A
    # larger one runs the faster epilogues: exact rounding there cost 2-4% of the step (gpt-oss-20b at ep2 on H200,
    # 4k and 8k x1).
    exact = _is_padded(expert_ids.shape[0])
    kernels = _fused_kernels(tokens.device, alpha, limit, exact)
    operands = (tokens.contiguous(), gate_up, gate_up_bias, down, down_bias, F.pad(offs.to(torch.int32), (1, 0)))
    _warm_other_epilogues(exact, alpha, limit, *operands)
    return _FusedExpertFFN.apply(*operands, expert_ids, kernels)
