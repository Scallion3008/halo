"""gpt-oss's grouped expert FFN as QuACK varlen GEMMs on sm_90, with gate and up interleaved ``[g0, u0, g1, u1, ...]``
along the first projection's output: its expert bias and the clamped SwiGLU run in that GEMM's epilogue, the second
projection's bias in its own, and the activation gradient in the epilogue of the GEMM that produces its input. Each
epilogue rounds where the unfused grouped GEMMs and Triton GLU do, so both paths train the same model. Each GEMM's launch
plans serve every row count. ``HALO_GPTOSS_FUSED_EXPERT_FFN=0`` turns it off."""

import functools
import math
from collections.abc import Callable
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch.autograd import Function

from halo.env import env_flag
from halo.kernels.grouped_mm import find_quack_gemm
from halo.kernels.moe_permute import expert_bias_grad, expert_onehot

# A small receive is padded with zero rows to a multiple of this many. The padding costs only its memory, as no GEMM's
# groups reach it.
FUSED_EXPERT_FFN_ROW_MULTIPLE = 256
# Only a receive below this many rows is padded, so the max-batch points a larger one comes from keep their peak memory.
FUSED_EXPERT_FFN_PADDED_MAX_ROWS = 12288
# A receive of at least this many rows runs each GEMM on its tile for QuACK's dynamic tile scheduler, a smaller one on
# its tile for the static scheduler. On gpt-oss-20b at ep2 on H200 the dynamic tiles gain 4k x1 and 8k x1 1-2% of a step
# over the static ones, and lose 1k x1, whose step waits on the host, 2-3%.
_DYNAMIC_MIN_ROWS = 12288
# Each GEMM's QuACK tiles as (tile_m, tile_n, cluster_m, cluster_n, swizzle), all pingpong: on the static scheduler, and
# on the dynamic one where it beats that (else None): the fastest of a tournament at gpt-oss-20b's ep2 receives of 4k to
# 49k rows on H200. A tile changes no element's K-reduction order, so every tile stores the same bits.
_TILES = {
    "gate_up_act": ((128, 192, 1, 1, 2), (128, 192, 1, 1, 1)),
    "down_proj": ((128, 192, 1, 1, 2), (128, 192, 1, 1, 1)),
    "down_dgrad_dact": ((128, 160, 1, 2, 2), None),
    "gate_up_dgrad": ((128, 192, 1, 1, 2), (128, 192, 1, 1, 1)),
    "gate_up_wgrad": ((192, 128, 1, 2, 8), (192, 128, 1, 2, 8)),
    "down_wgrad": ((128, 192, 2, 1, 8), (128, 192, 1, 1, 1)),
}


class _FusedKernels(NamedTuple):
    """Each GEMM on its tiles from :data:`_TILES`."""

    # (tokens, gate_up, bias=, cu_seqlens_m=) -> {"D": preact, "postact": the activation}, both bf16.
    gate_up_act: Callable
    # (postact, down, bias=, cu_seqlens_m=) -> {"D": the expert output}.
    down_proj: Callable
    # (grad_out, downᵀ, preact, cu_seqlens_m=) -> {"D": the preact gradient, interleaved as preact}.
    down_dgrad_dact: Callable
    # The plain GEMMs take their second operand transposed, as the kernel reads it.
    # (grad_pre, gate_up, cu_seqlens_m=) -> the tokens' gradient.
    gate_up_dgrad: Callable
    # (tokensᵀ, grad_preᵀ, cu_seqlens_k=) -> gate_up's gradient.
    gate_up_wgrad: Callable
    # (postactᵀ, grad_outᵀ, cu_seqlens_k=) -> down's gradient.
    down_wgrad: Callable


@functools.cache
def _fused_kernels(device: torch.device, alpha: float, limit: float) -> _FusedKernels | None:
    """The fused GEMMs where :func:`find_quack_gemm` finds QuACK, else ``None``. QuACK's compile key fingerprints each
    epilogue's closure, so ``alpha`` and ``limit`` select their own kernels."""
    if find_quack_gemm(device) is None:
        return None
    try:
        import cutlass  # noqa: PLC0415 — optional dep, absent off the CUDA images
        from cutlass.cute import arch as cute_arch  # noqa: PLC0415
        from cutlass.cute import math as cute_math  # noqa: PLC0415
        from quack.epilogue.frontend import gemm_epilogue  # noqa: PLC0415
        from quack.epilogue.math import pack, unpack  # noqa: PLC0415
        from quack.epilogue.ops import RowVecLoad  # noqa: PLC0415
        from quack.gemm import run_gemm_plan  # noqa: PLC0415
        from quack.gemm_config import GemmConfig  # noqa: PLC0415
        from quack.gemm_interface import gemm_tuned  # noqa: PLC0415
    except ImportError:
        return None

    def configs(name):
        """``name``'s configs below :data:`_DYNAMIC_MIN_ROWS` rows and from there, each built once."""

        def config(tile, dynamic):
            m, n, cluster_m, cluster_n, swizzle = tile
            return GemmConfig(
                tile_m=m,
                tile_n=n,
                cluster_m=cluster_m,
                cluster_n=cluster_n,
                max_swizzle_size=swizzle,
                pingpong=True,
                is_dynamic_persistent=dynamic,
            )

        static_tile, dynamic_tile = _TILES[name]
        small = config(static_tile, dynamic=False)
        return small, small if dynamic_tile is None else config(dynamic_tile, dynamic=True)

    # QuACK's dynamic tile scheduler counts a launch's tiles off a zeroed int32, which its own calls allocate each time.
    # Here a launch takes the next slot of one zeroed buffer, zeroed again once every slot is used, all launches being on
    # one stream: an allocation and a memset launch less per GEMM.
    semaphores = torch.zeros(1024, dtype=torch.int32, device=device)
    slots = semaphores.unbind()
    taken = [0]

    def next_semaphore():
        """A zeroed int32 slot no queued launch uses."""
        if taken[0] == len(slots):
            semaphores.zero_()
            taken[0] = 0
        taken[0] += 1
        return slots[taken[0] - 1]

    # QuACK's eager calls key their launch plans on every operand's shape, so a warm call hashes them all and a receive of
    # a new length builds them again. A plan reads only the operands' dtypes and strides, which no row count changes:
    # each GEMM here keeps one per tile and operand layout, built by QuACK's own call, and launches it directly.
    def epilogue_gemm(epilogue, name):
        """``epilogue``'s varlen GEMM on ``name``'s tiles, called as QuACK's eager ``epilogue`` is; ``tuned`` is moot with
        the tiles pinned."""
        tiles = configs(name)
        plans = {}
        aux_width = 2 if epilogue.mode == "acc_pair" else 1

        def run(a, b, c=None, *, cu_seqlens_m, tuned=False, **operands):
            rows, width = a.shape[0], b.shape[-1]
            out = {"D": a.new_empty((rows, width)) if c is None else torch.empty_like(c)}
            for output in epilogue.outputs:
                out[output] = a.new_empty((rows, width // aux_width))
            key = (a.dtype, a.stride(), b.dtype, b.stride(), None if c is None else (c.dtype, c.stride()))
            key += tuple((operand, t.dtype, t.stride()) for operand, t in operands.items())
            pair = plans.get(key)
            if pair is None:
                # The first call, the EP warm-up's, compiles and launches both tiles, so no kernel compiles or loads in a
                # step; both store the same output.
                pair = plans[key] = tuple(
                    epilogue.plan(a, b, c, out=out, config=config, cu_seqlens_m=cu_seqlens_m, **operands)
                    for config in tiles
                )
                picks = (0, 1)
            else:
                picks = (rows >= _DYNAMIC_MIN_ROWS,)
            for pick in picks:
                semaphore = next_semaphore() if tiles[pick].is_dynamic_persistent else None
                pair[pick].run(a, b, c, out=out, tile_count_semaphore=semaphore, cu_seqlens_m=cu_seqlens_m, **operands)
            return out

        return run

    def plain_gemm(name):
        """QuACK's varlen GEMM ``a @ b_tᵀ`` per group on ``name``'s tiles."""
        tiles = configs(name)
        plans = {}

        def run(a, b_t, *, cu_seqlens_m=None, cu_seqlens_k=None):
            rows, width = a.shape[0], b_t.shape[-2]
            out = a.new_empty((rows, width) if cu_seqlens_k is None else (cu_seqlens_k.shape[0] - 1, rows, width))
            key = (a.dtype, a.stride(), b_t.dtype, b_t.stride())
            pair = plans.get(key)
            if pair is None:
                # QuACK's eager varlen GEMM on a pinned tile returns the plan it launched. The first call, the EP
                # warm-up's, compiles and launches both tiles; both store the same output.
                pair = plans[key] = tuple(
                    gemm_tuned.fn(a, b_t.mT, out, cu_seqlens_m=cu_seqlens_m, cu_seqlens_k=cu_seqlens_k, config=config)[
                        -1
                    ]
                    for config in tiles
                )
            else:
                large = (a.shape[0] if cu_seqlens_k is None else a.shape[1]) >= _DYNAMIC_MIN_ROWS
                semaphore = next_semaphore() if tiles[large].is_dynamic_persistent else None
                run_gemm_plan(
                    pair[large],
                    a,
                    b_t,
                    out,
                    None,
                    tile_count_semaphore=semaphore,
                    cu_seqlens_m=cu_seqlens_m,
                    cu_seqlens_k=cu_seqlens_k,
                )
            return out

        return run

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

    # Pinned as a per-expert row vector: inferred from its shape, the [E, 2M] bias reads as an [M, 2M] tile when a
    # receive holds one row per expert, and as ambiguous when the rows equal 2M.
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

    return _FusedKernels(
        *(
            epilogue_gemm(epilogue, name)
            for name, epilogue in (
                ("gate_up_act", gate_up_act),
                ("down_proj", down_proj),
                ("down_dgrad_dact", down_dgrad_dact),
            )
        ),
        *(plain_gemm(name) for name in ("gate_up_dgrad", "gate_up_wgrad", "down_wgrad")),
    )


def fused_expert_ffn_enabled() -> bool:
    """``HALO_GPTOSS_FUSED_EXPERT_FFN``, which every rank must agree on: it decides a layer's expert parameters."""
    return env_flag("HALO_GPTOSS_FUSED_EXPERT_FFN", True)


def supports_fused_expert_ffn(device: torch.device, alpha: float, limit: float) -> bool:
    return fused_expert_ffn_enabled() and _fused_kernels(device, alpha, limit) is not None


class _FusedExpertFFN(Function):
    @staticmethod
    def forward(ctx, tokens, gate_up, gate_up_bias, down, down_bias, cu_seqlens, expert_ids, kernels):
        fc1 = kernels.gate_up_act(tokens, gate_up, cu_seqlens_m=cu_seqlens, bias=gate_up_bias)
        preact, postact = fc1["D"], fc1["postact"]
        out = kernels.down_proj(postact, down, cu_seqlens_m=cu_seqlens, bias=down_bias)["D"]
        ctx.save_for_backward(tokens, gate_up, down, preact, postact, cu_seqlens, expert_ids)
        ctx.kernels = kernels
        return _zero_padding(out, expert_ids.shape[0])

    @staticmethod
    def backward(ctx, grad_out):
        tokens, gate_up, down, preact, postact, cu_seqlens, expert_ids = ctx.saved_tensors
        kernels, needs = ctx.kernels, ctx.needs_input_grad
        grad_out = grad_out.contiguous()
        grad_pre = kernels.down_dgrad_dact(grad_out, down.transpose(-2, -1), preact, cu_seqlens_m=cu_seqlens)["D"]
        experts, receive = gate_up.shape[0], expert_ids.shape[0]
        # Built once for both biases' gradients.
        onehot = expert_onehot(expert_ids, experts, grad_out.dtype) if needs[2] or needs[4] else None
        grads = (
            _zero_padding(kernels.gate_up_dgrad(grad_pre, gate_up, cu_seqlens_m=cu_seqlens), receive)
            if needs[0]
            else None,
            kernels.gate_up_wgrad(tokens.T, grad_pre.T, cu_seqlens_k=cu_seqlens) if needs[1] else None,
            expert_bias_grad(grad_pre[:receive], expert_ids, experts, onehot) if needs[2] else None,
            kernels.down_wgrad(postact.T, grad_out.T, cu_seqlens_k=cu_seqlens) if needs[3] else None,
            expert_bias_grad(grad_out[:receive], expert_ids, experts, onehot) if needs[4] else None,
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
