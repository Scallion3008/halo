#!/usr/bin/env python
"""On sm_90, grouped GEMMs from ``QUACK_MIN_ROWS`` rows run QuACK's varlen GEMM, bit for bit torch's: forward, input
gradient and weight gradient, at the expert shapes gpt-oss-20b receives under EP, with empty experts and on a side
stream. A layout's first call compiles QuACK at any row count, so the EP warm-up leaves nothing to compile mid-run, and
an adapter-rank GEMM keeps torch's kernel."""

from unittest.mock import patch

import torch
import torch.nn.functional as F

from halo.kernels import grouped_mm as grouped_mm_module
from halo.kernels.grouped_mm import QUACK_MIN_ROWS, grouped_mm
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
# gpt-oss-20b at ep2: 16 local experts, hidden 2880, an intermediate width of 2880.
EXPERTS, K, N = 16, 2880, 2880
# Below the switch, at it, past it and unaligned, and a long receive; the warm-up's 1 row per expert first.
ROWS = (EXPERTS, 4096, QUACK_MIN_ROWS, QUACK_MIN_ROWS + 3, 49152)
ZERO_EXPERTS = (3, 4, 15)


def _offsets(rows: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    weights = torch.rand(EXPERTS, generator=generator) + 0.5
    weights[list(ZERO_EXPERTS)] = 0
    counts = torch.distributions.Multinomial(rows, weights / weights.sum()).sample().long()
    return torch.cumsum(counts, 0).to(torch.int32).to(DEV)


def _torch_reference(x, w, grad, offs):
    out = F.grouped_mm(x, w, offs=offs)
    dx = F.grouped_mm(grad, w.transpose(-2, -1), offs=offs)
    dw = F.grouped_mm(x.transpose(-2, -1), grad, offs=offs)
    return out, dx, dw


def _halo(x, w, grad, offs):
    x, w = x.detach().requires_grad_(), w.detach().requires_grad_()
    out = grouped_mm(x, w, offs=offs)
    out.backward(grad)
    return out.detach(), x.grad, w.grad


def _same(got: torch.Tensor, want: torch.Tensor) -> bool:
    """Bit identity includes dtype, shape and layout, which a later kernel's addressing reads."""
    return (
        got.dtype == want.dtype
        and got.shape == want.shape
        and got.stride() == want.stride()
        and torch.equal(got, want)
    )


class _CountingGemm:
    def __init__(self, gemm):
        self.gemm, self.calls = gemm, 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self.gemm(*args, **kwargs)


def test_every_grouped_gemm_matches_torch_bit_for_bit_and_takes_quack_from_the_switch():
    assert torch.cuda.get_device_capability() == (9, 0), "the QuACK route is sm_90 only"
    real = grouped_mm_module._quack_gemm(torch.device(DEV, torch.cuda.current_device()))
    assert real is not None, "QuACK is off or missing on this sm_90 image"
    counting = _CountingGemm(real)
    grouped_mm_module._quack_layouts.clear()
    w = torch.randn(EXPERTS, K, N, device=DEV, dtype=torch.bfloat16) / K**0.5
    with patch.object(grouped_mm_module, "_quack_gemm", lambda device: counting):
        for i, rows in enumerate(ROWS):
            offs = _offsets(rows, i)
            x = torch.randn(rows, K, device=DEV, dtype=torch.bfloat16)
            grad = torch.randn(rows, N, device=DEV, dtype=torch.bfloat16)
            before = counting.calls
            got, want = _halo(x, w, grad, offs), _torch_reference(x, w, grad, offs)
            for name, g, r in zip(("out", "dx", "dw"), got, want, strict=True):
                assert _same(g, r), f"{rows} rows: {name} differs from torch's grouped GEMM"
            taken = counting.calls - before
            # The first call per layout compiles QuACK beside torch's kernel; later ones take QuACK from the switch.
            expected = 3 if i == 0 or rows >= QUACK_MIN_ROWS else 0
            assert taken == expected, f"{rows} rows: QuACK ran {taken} of 3 GEMMs, expected {expected}"
            log(f"  {rows:6d} rows: bit-identical, QuACK took {taken}/3")


def test_a_narrow_gemm_keeps_torchs_kernel():
    """An adapter-rank width is below ``QUACK_MIN_WIDTH``, where QuACK's default tile was never measured."""
    counting = _CountingGemm(grouped_mm_module._quack_gemm(torch.device(DEV, torch.cuda.current_device())))
    rows, rank = 2 * QUACK_MIN_ROWS, 16
    w = torch.randn(EXPERTS, K, rank, device=DEV, dtype=torch.bfloat16)
    offs = _offsets(rows, 3)
    x = torch.randn(rows, K, device=DEV, dtype=torch.bfloat16)
    grad = torch.randn(rows, rank, device=DEV, dtype=torch.bfloat16)
    with patch.object(grouped_mm_module, "_quack_gemm", lambda device: counting):
        got = _halo(x, w, grad, offs)
    assert counting.calls == 0, f"QuACK ran {counting.calls} adapter-rank GEMMs"
    for name, g, r in zip(("out", "dx", "dw"), got, _torch_reference(x, w, grad, offs), strict=True):
        assert _same(g, r), f"rank {rank}: {name} differs"


def test_a_receive_of_no_rows_matches_torch():
    w = torch.randn(EXPERTS, K, N, device=DEV, dtype=torch.bfloat16)
    offs = torch.zeros(EXPERTS, device=DEV, dtype=torch.int32)
    x = torch.empty(0, K, device=DEV, dtype=torch.bfloat16)
    grad = torch.empty(0, N, device=DEV, dtype=torch.bfloat16)
    for name, g, r in zip(
        ("out", "dx", "dw"), _halo(x, w, grad, offs), _torch_reference(x, w, grad, offs), strict=True
    ):
        assert _same(g, r), f"zero rows: {name} differs"


def test_quack_runs_on_the_callers_stream():
    """A launch on another stream would read ``x`` before the side stream's slept copy lands."""
    rows = 2 * QUACK_MIN_ROWS
    w = torch.randn(EXPERTS, K, N, device=DEV, dtype=torch.bfloat16)
    offs = _offsets(rows, 7)
    source = torch.randn(rows, K, device=DEV, dtype=torch.bfloat16)
    want = F.grouped_mm(source, w, offs=offs)
    x = torch.zeros_like(source)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        torch.cuda._sleep(200_000_000)
        x.copy_(source)
        got = grouped_mm(x, w, offs=offs)
    torch.cuda.current_stream().wait_stream(side)
    assert torch.equal(got, want), "QuACK launched off the caller's stream and read the operand before it was written"


@gpu_test_main(exact_world_size=1, prefix="grouped_mm_quack", process_group=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(
        checks,
        "matches_torch_and_takes_quack_from_the_switch",
        test_every_grouped_gemm_matches_torch_bit_for_bit_and_takes_quack_from_the_switch,
    )
    record_check(checks, "narrow_gemm_keeps_torch", test_a_narrow_gemm_keeps_torchs_kernel)
    record_check(checks, "no_rows_matches_torch", test_a_receive_of_no_rows_matches_torch)
    record_check(checks, "runs_on_the_callers_stream", test_quack_runs_on_the_callers_stream)
    return {"checks": checks}


if __name__ == "__main__":
    run()
