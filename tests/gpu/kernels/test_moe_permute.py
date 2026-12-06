#!/usr/bin/env python
"""Fused MoE permute/unpermute kernels match an fp64 ``index_add_`` reference, forward and backward.

Kernels walk sentinel-padded ``inv_map`` instead of materializing ``[recv_N, top_k, H]``, so cases cover sentinel
slots, token-less rows and empty dispatch.
"""

from unittest.mock import patch

import torch

from halo.distributed.expert_parallel.deepep import backends as backends_mod
from halo.distributed.expert_parallel.deepep.backends import _ElasticBackend
from halo.kernels import moe_permute
from halo.kernels.moe_permute import (
    MoEGatherPermute,
    MoEWeightedUnpermute,
    build_inv_map,
    gather_reduce_rows,
    gather_rows,
    warm_permute_kernels,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err, max_abs_rel_err

DTYPE_TOLS = ((torch.float32, 1e-5), (torch.bfloat16, 2e-2))
# A bf16 result accumulated in fp32 is the exact result rounded once; rounding a partial sum to bf16 lands 1.4x-1.7x
# that floor at dense routings.
BF16_FLOOR_RATIO_MAX = 1.1
# (tokens, top_k, hidden, fraction of the top_k slots that hold a row) — covers N_TILES 1..4 (<=4096) and 2D (>4096),
# including Nemotron's EP8 H=2688 top_k=6 sparse routing (~78% sentinels) and unaligned hidden dims.
ROUTINGS = (
    (517, 8, 2816, 0.5),
    (257, 6, 2688, 0.22),
    (64, 4, 100, 1.0),
    (33, 8, 1025, 0.1),
    (64, 4, 4096, 0.5),
    (41, 4, 5120, 0.5),
)


def _routing(n_tokens: int, top_k: int, n_sorted: int, generator: torch.Generator):
    slots = torch.arange(n_tokens, device="cuda").repeat_interleave(top_k)
    token_idx = slots[torch.randperm(slots.numel(), generator=generator, device="cuda")[:n_sorted]]
    return token_idx, build_inv_map(token_idx, n_tokens, top_k)


def _check_against_index_add(expert_out, weights, token_idx, inv_map, n_tokens, grad, tol):
    out = MoEWeightedUnpermute.apply(expert_out, weights, token_idx, inv_map)
    out.backward(grad)
    ref_out = expert_out.detach().double().requires_grad_(True)
    ref_w = weights.detach().double().requires_grad_(True)
    expected = torch.zeros(n_tokens, expert_out.shape[1], dtype=torch.float64, device="cuda")
    expected = expected.index_add(0, token_idx, ref_out * ref_w.unsqueeze(-1))
    expected.backward(grad.double())
    for got, want in ((out, expected.detach()), (expert_out.grad, ref_out.grad), (weights.grad, ref_w.grad)):
        assert max_abs_rel_err(got, want) < tol
        if got.dtype == torch.bfloat16:
            floor = fro_rel_err(want.to(torch.bfloat16), want)
            assert fro_rel_err(got, want) <= BF16_FLOOR_RATIO_MAX * floor, (fro_rel_err(got, want), floor)


def test_weighted_unpermute_matches_index_add(dtype, tol, n_tokens, top_k, hidden, fill):
    generator = torch.Generator(device="cuda").manual_seed(n_tokens)
    n_sorted = int(n_tokens * top_k * fill)
    token_idx, inv_map = _routing(n_tokens, top_k, n_sorted, generator)
    expert_out = torch.randn(n_sorted, hidden, generator=generator, device="cuda", dtype=dtype).requires_grad_(True)
    weights = torch.rand(n_sorted, generator=generator, device="cuda", dtype=dtype).requires_grad_(True)
    grad = torch.randn(n_tokens, hidden, generator=generator, device="cuda", dtype=dtype)
    _check_against_index_add(expert_out, weights, token_idx, inv_map, n_tokens, grad, tol)


def test_weighted_unpermute_takes_strided_inputs():
    """The backward kernel indexes saved tensors with unit strides, so it needs contiguous copies, and reads the
    incoming gradient at its own row stride."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    n_tokens, top_k, hidden = 257, 8, 704
    n_sorted = n_tokens * top_k // 2
    token_idx, inv_map = _routing(n_tokens, top_k, n_sorted, generator)
    wide_out = torch.randn(n_sorted, 2 * hidden, generator=generator, device="cuda").requires_grad_(True)
    wide_w = torch.rand(n_sorted, 2, generator=generator, device="cuda").requires_grad_(True)
    expert_out, weights = wide_out[:, :hidden], wide_w[:, 0]
    expert_out.retain_grad()
    weights.retain_grad()
    assert not expert_out.is_contiguous() and not weights.is_contiguous()
    grad = torch.randn(n_tokens, hidden + 64, generator=generator, device="cuda")[:, :hidden]
    assert grad.stride() == (hidden + 64, 1)
    _check_against_index_add(expert_out, weights, token_idx, inv_map, n_tokens, grad, 1e-5)


def test_one_backward_compile_serves_every_gradient_row_stride():
    """Training hands the backward a row-strided view of the padded transport buffer; a new binary would compile inside
    the dispatch-combine span."""
    kernel = moe_permute._weighted_unpermute_bwd_kernel
    generator = torch.Generator(device="cuda").manual_seed(0)
    token_idx, inv_map = _routing(64, 2, 128, generator)

    def run(row_stride: int) -> None:
        expert_out = torch.randn(128, 360, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        weights = torch.rand(128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        grad = torch.randn(64, row_stride, device="cuda", dtype=torch.bfloat16)[:, :360]
        MoEWeightedUnpermute.apply(expert_out, weights, token_idx, inv_map).backward(grad)

    kernel.device_caches.clear()
    run(360)
    warm = len(kernel.device_caches[torch.cuda.current_device()][0])
    for row_stride in (384, 361, 3072):
        run(row_stride)
    assert len(kernel.device_caches[torch.cuda.current_device()][0]) == warm, "a row stride compiled a new binary"


def test_gather_reduce_sums_only_real_rows():
    src = torch.arange(1, 7, device="cuda", dtype=torch.float32).unsqueeze(-1).expand(6, 3).contiguous()
    # 6 == len(src): sentinel, including a sentinel preceding a real slot.
    inv_map = torch.tensor([[0, 3], [5, 6], [6, 2], [6, 6]], device="cuda")
    out = gather_reduce_rows(src, inv_map)
    torch.testing.assert_close(out[:, 0], torch.tensor([1.0 + 4.0, 6.0, 3.0, 0.0], device="cuda"))


def test_gather_reduce_takes_a_strided_weight():
    """The kernel indexes the weight with a unit stride, so a strided weight must reach it as a contiguous copy."""
    generator = torch.Generator(device="cuda").manual_seed(2)
    n_tokens, top_k, hidden = 65, 4, 300
    n_sorted = n_tokens * top_k // 2
    token_idx, inv_map = _routing(n_tokens, top_k, n_sorted, generator)
    src = torch.randn(n_sorted, hidden, generator=generator, device="cuda")
    weight = torch.rand(n_sorted, 3, generator=generator, device="cuda")[:, 1]
    assert not weight.is_contiguous()
    expected = torch.zeros(n_tokens, hidden, dtype=torch.float64, device="cuda")
    expected = expected.index_add(0, token_idx, src.double() * weight.double().unsqueeze(-1))
    assert max_abs_rel_err(gather_reduce_rows(src, inv_map, weight), expected) < 1e-5


def test_empty_dispatch():
    inv_map = torch.zeros(0, 8, dtype=torch.long, device="cuda")
    out = MoEWeightedUnpermute.apply(
        torch.zeros(0, 16, device="cuda"),
        torch.zeros(0, device="cuda"),
        torch.zeros(0, dtype=torch.long, device="cuda"),
        inv_map,
    )
    assert out.shape == (0, 16)


def test_weights_needing_no_grad_keep_no_expert_outputs(dtype):
    """The backward neither keeps nor reads expert outputs, writes the same gradient bit for bit, and runs the
    weight-gradient case's binary."""
    kernel = moe_permute._weighted_unpermute_bwd_kernel
    generator = torch.Generator(device="cuda").manual_seed(1)
    n_tokens, top_k, hidden = 129, 8, 1100
    n_sorted = n_tokens * top_k // 2
    token_idx, inv_map = _routing(n_tokens, top_k, n_sorted, generator)
    expert_out = torch.randn(n_sorted, hidden, generator=generator, device="cuda", dtype=dtype)
    weights = torch.rand(n_sorted, generator=generator, device="cuda", dtype=dtype)
    grad = torch.randn(n_tokens, hidden, generator=generator, device="cuda", dtype=dtype)
    runs = {}
    for weights_need_grad in (True, False):
        eo, w = expert_out.clone().requires_grad_(True), weights.clone().requires_grad_(weights_need_grad)
        saved = []
        with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
            out = MoEWeightedUnpermute.apply(eo, w, token_idx, inv_map)
        out.backward(grad)
        runs[weights_need_grad] = (sum(t.numel() * t.element_size() for t in saved), eo.grad)
        if weights_need_grad:
            compiled = len(kernel.device_caches[torch.cuda.current_device()][0])
    (full_bytes, full_grad), (saved_bytes, expert_grad) = runs[True], runs[False]
    assert saved_bytes == full_bytes - expert_out.numel() * expert_out.element_size()
    assert torch.equal(expert_grad, full_grad)
    assert len(kernel.device_caches[torch.cuda.current_device()][0]) == compiled, (
        "the frozen-weight backward compiled a binary of its own"
    )


def test_one_compile_serves_every_row_count():
    """The sorted-row count changes every step; its class (1, a multiple of 16, neither) must not select a new
    binary."""
    kernel = moe_permute._gather_reduce_kernel
    generator = torch.Generator(device="cuda").manual_seed(0)

    def run(n_tokens: int) -> None:
        token_idx, inv_map = _routing(n_tokens, 2, n_tokens * 2, generator)
        expert_out = torch.randn(n_tokens * 2, 256, device="cuda", dtype=torch.bfloat16)
        weights = torch.rand(n_tokens * 2, device="cuda", dtype=torch.bfloat16)
        MoEWeightedUnpermute.apply(expert_out, weights, token_idx, inv_map)

    kernel.device_caches.clear()  # Start from an empty cache, whatever earlier checks compiled.
    run(8)
    warm = len(kernel.device_caches[torch.cuda.current_device()][0])
    for n_tokens in (1, 3, 17, 24, 513):
        run(n_tokens)
    assert len(kernel.device_caches[torch.cuda.current_device()][0]) == warm, "a row count compiled a new binary"


def test_gather_rows_matches_index_select():
    """``gather_rows`` matches ``index_select`` bit-for-bit across N_TILES 1..4 & 2D (>4096), dtypes, aligned and
    unaligned row strides (DeepEP padded views), non-unit trailing strides, broadcast rows, and empty indices."""
    generator = torch.Generator(device="cuda").manual_seed(7)
    for dtype in (torch.bfloat16, torch.float32):
        for hidden in (100, 1025, 2048, 2688, 4096, 5120):
            n_src, n_out = 97, 211
            idx = torch.randint(0, n_src, (n_out,), generator=generator, device="cuda", dtype=torch.long)
            src = torch.randn(n_src, hidden, generator=generator, device="cuda", dtype=dtype)
            assert torch.equal(gather_rows(src, idx), src.index_select(0, idx)), (dtype, hidden, "contig")

            # Aligned row-strided view (DeepEP padded transport buffer, e.g. 2688 -> 2816).
            pad = ((hidden + 127) // 128) * 128 + 128
            wide_aligned = torch.randn(n_src, pad, generator=generator, device="cuda", dtype=dtype)[:, :hidden]
            assert torch.equal(gather_rows(wide_aligned, idx), wide_aligned.index_select(0, idx)), (
                dtype,
                hidden,
                "aligned_stride",
            )

            # Unaligned row-strided view.
            wide_unaligned = torch.randn(n_src, hidden + 1, generator=generator, device="cuda", dtype=dtype)[
                :, :hidden
            ]
            assert torch.equal(gather_rows(wide_unaligned, idx), wide_unaligned.index_select(0, idx)), (
                dtype,
                hidden,
                "unaligned_stride",
            )

        # Non-unit trailing stride, row-broadcast (stride(0)==0), and empty output.
        transposed = torch.randn(2688, 64, generator=generator, device="cuda", dtype=dtype).t()
        idx = torch.randint(0, 64, (130,), generator=generator, device="cuda", dtype=torch.long)
        assert torch.equal(gather_rows(transposed, idx), transposed.index_select(0, idx))

        broadcast = torch.randn(1, 2688, generator=generator, device="cuda", dtype=dtype).expand(64, 2688)
        got_bc = gather_rows(broadcast, idx)
        assert got_bc.is_contiguous() and torch.equal(got_bc, broadcast.index_select(0, idx))

        empty_idx = torch.empty(0, device="cuda", dtype=torch.long)
        got_empty = gather_rows(torch.empty(0, 2688, device="cuda", dtype=dtype), empty_idx)
        assert got_empty.shape == (0, 2688) and got_empty.dtype == dtype


def test_gather_rows_one_compile_serves_aligned_strides_and_counts():
    """One warmed binary serves every aligned row stride (contiguous tokens and DeepEP-padded grads) and row count."""
    kernel = moe_permute._gather_rows_kernel
    reduce_kernel = moe_permute._gather_reduce_kernel
    kernel.device_caches.clear()
    reduce_kernel.device_caches.clear()

    warm_permute_kernels(16, 2688, 6, torch.device("cuda"), torch.bfloat16, 2816)
    warm_rows = len(kernel.device_caches[torch.cuda.current_device()][0])
    warm_reduce = len(reduce_kernel.device_caches[torch.cuda.current_device()][0])

    for n_out, row_stride in ((1, 2688), (17, 2816), (513, 3072), (1024, 2689)):
        src = torch.randn(64, row_stride, device="cuda", dtype=torch.bfloat16)[:, :2688]
        idx = torch.randint(0, 64, (n_out,), device="cuda", dtype=torch.long)
        gather_rows(src, idx)
    assert len(kernel.device_caches[torch.cuda.current_device()][0]) == warm_rows, (
        "gather_rows compiled a new binary past warm_permute_kernels"
    )
    # Padded and unpadded gather_reduce_rows across row counts must compile zero new binaries past warm_permute_kernels.
    generator = torch.Generator(device="cuda").manual_seed(42)
    for n_tokens in (1, 17, 131):
        _, inv_map = _routing(n_tokens, 6, n_tokens * 2, generator)
        src = torch.randn(n_tokens * 2, 2688, device="cuda", dtype=torch.bfloat16)
        w = torch.rand(n_tokens * 2, device="cuda", dtype=torch.bfloat16)
        gather_reduce_rows(src, inv_map, out_padded_hidden=2816)
        gather_reduce_rows(src, inv_map, w, out_padded_hidden=2816)
        gather_reduce_rows(src, inv_map)
        gather_reduce_rows(src, inv_map, w)
    assert len(reduce_kernel.device_caches[torch.cuda.current_device()][0]) == warm_reduce, (
        "padded gather_reduce_rows compiled a new binary past warm_permute_kernels"
    )


def test_gather_reduce_fused_zero_pad_and_backend_handoff():
    """Fused zero-pad in ``_gather_reduce_kernel`` matches unpadded values bit-for-bit, writes exact zeros in trailing
    columns across N_TILES 1..4 / tile-crossing / 2D / unaligned / weighted (including w=inf) / empty cases, and safely
    hands off to ``_ElasticBackend._pad_or_reuse`` while rejecting arbitrary strided views with NaN/Inf garbage."""
    generator = torch.Generator(device="cuda").manual_seed(99)
    cases = (
        (65, 6, 2688, 2816, 0.25),  # Nemotron Lightning (N_TILES=3, pad fits in last tile)
        (49, 4, 2880, 3072, 0.5),  # GptOss (N_TILES=3, pad ends at 3072)
        (33, 4, 2048, 2304, 0.5),  # Crosses from 2 tiles into 3rd (2D fallback)
        (41, 4, 100, 256, 0.8),  # Unaligned hidden -> aligned pad
        (29, 4, 5120, 5376, 0.5),  # 2D (>4096)
    )
    for n_tokens, top_k, hidden, padded, fill in cases:
        n_sorted = int(n_tokens * top_k * fill)
        _, inv_map = _routing(n_tokens, top_k, n_sorted, generator)
        src = torch.randn(n_sorted, hidden, generator=generator, device="cuda", dtype=torch.bfloat16)
        w = torch.rand(n_sorted, generator=generator, device="cuda", dtype=torch.bfloat16)
        for weight in (None, w):
            bufs: list[torch.Tensor] = []
            out = gather_reduce_rows(src, inv_map, weight, out_padded_hidden=padded, on_padded_buf=bufs.append)
            ref = gather_reduce_rows(src, inv_map, weight)
            assert out.shape == (n_tokens, hidden) and out.stride() == (padded, 1)
            assert len(bufs) == 1 and bufs[0].shape == (n_tokens, padded)
            assert torch.equal(out, ref), (hidden, padded, weight is not None)
            assert torch.count_nonzero(bufs[0][:, hidden:]) == 0, (hidden, padded, weight is not None)

    # Non-finite weight must NOT contaminate trailing pad columns (0.0 * inf -> NaN guard).
    _, inv_map = _routing(16, 6, 32, generator)
    src = torch.randn(32, 2688, device="cuda", dtype=torch.bfloat16)
    w_inf = torch.full((32,), float("inf"), device="cuda", dtype=torch.bfloat16)
    bufs = []
    gather_reduce_rows(src, inv_map, w_inf, out_padded_hidden=2816, on_padded_buf=bufs.append)
    assert torch.isfinite(bufs[0][:, 2688:]).all() and torch.count_nonzero(bufs[0][:, 2688:]) == 0

    # End-to-end autograd backward handoff (MoEGatherPermute -> Dispatch.backward -> _ElasticBackend._pad_or_reuse).
    # In real training, recv_x is a non-leaf output of DeepEPDispatchFunction (not a leaf AccumulateGrad target).
    class _StubDispatcher:
        hidden_dim = 2688

    backend = _ElasticBackend(_StubDispatcher())
    seen_reused: list[torch.Tensor] = []

    class _FakeDispatch(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.view_as(x)

        @staticmethod
        def backward(ctx, grad_recv_x):
            assert grad_recv_x.stride() == (2816, 1)
            with patch.object(backends_mod, "pad_hidden_dim", side_effect=AssertionError("must reuse zero-padded grad")):
                reused = backend._pad_or_reuse(grad_recv_x)
            assert reused.shape == (32, 2816) and reused.data_ptr() == grad_recv_x.data_ptr()
            assert torch.count_nonzero(reused[:, 2688:]) == 0
            seen_reused.append(reused)
            return reused[:, :2688]

    token_idx, inv_map = _routing(32, 6, 48, generator)
    tokens = torch.randn(32, 2688, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    recv_x = _FakeDispatch.apply(tokens)
    sorted_tok = MoEGatherPermute.apply(recv_x, token_idx, inv_map, backend.padded_hidden, backend.record_zero_padded)
    sorted_tok.backward(torch.randn_like(sorted_tok))
    assert len(seen_reused) == 1 and tokens.grad is not None

    # Unrelated strided view with NaN/Inf in trailing columns must take pad_hidden_dim and zero trailing cols.
    garbage = torch.randn(32, 2816, device="cuda", dtype=torch.bfloat16)
    garbage[:, 2688:] = float("nan")
    garbage[0, 2688] = float("inf")
    cleaned = backend._pad_or_reuse(garbage[:, :2688])
    assert cleaned.data_ptr() != garbage.data_ptr()
    assert torch.equal(cleaned[:, :2688], garbage[:, :2688])
    assert torch.isfinite(cleaned[:, 2688:]).all() and torch.count_nonzero(cleaned[:, 2688:]) == 0


@gpu_test_main(exact_world_size=1, prefix="moe_permute", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtype, tol in DTYPE_TOLS:
        for n_tokens, top_k, hidden, fill in ROUTINGS:
            record_check(
                checks,
                f"weighted_unpermute_matches_index_add[{dtype}-{n_tokens}x{top_k}x{hidden}]",
                lambda: test_weighted_unpermute_matches_index_add(dtype, tol, n_tokens, top_k, hidden, fill),
            )
    record_check(checks, "weighted_unpermute_takes_strided_inputs", test_weighted_unpermute_takes_strided_inputs)
    for dtype, _ in DTYPE_TOLS:
        record_check(
            checks,
            f"weights_needing_no_grad_keep_no_expert_outputs[{dtype}]",
            lambda: test_weights_needing_no_grad_keep_no_expert_outputs(dtype),
        )
    record_check(checks, "gather_reduce_sums_only_real_rows", test_gather_reduce_sums_only_real_rows)
    record_check(checks, "gather_reduce_takes_a_strided_weight", test_gather_reduce_takes_a_strided_weight)
    record_check(checks, "empty_dispatch", test_empty_dispatch)
    record_check(checks, "one_compile_serves_every_row_count", test_one_compile_serves_every_row_count)
    record_check(
        checks,
        "one_backward_compile_serves_every_gradient_row_stride",
        test_one_backward_compile_serves_every_gradient_row_stride,
    )
    record_check(checks, "gather_rows_matches_index_select", test_gather_rows_matches_index_select)
    record_check(
        checks,
        "gather_rows_one_compile_serves_aligned_strides_and_counts",
        test_gather_rows_one_compile_serves_aligned_strides_and_counts,
    )
    record_check(
        checks,
        "gather_reduce_fused_zero_pad_and_backend_handoff",
        test_gather_reduce_fused_zero_pad_and_backend_handoff,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
