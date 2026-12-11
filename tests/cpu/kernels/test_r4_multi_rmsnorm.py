#!/usr/bin/env python
"""CPU contract tests for Round-4 fused triple-consumer RMSNorm with residual skip and wave-scaled grids."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from halo.kernels import rmsnorm as rmsnorm_mod
from halo.kernels.rmsnorm import (
    _FAST_2816_BWD_WAVES,
    _FAST_2816_FWD_WAVES,
    _FAST_2816_TRIPLE_BWD_WAVES,
    _FAST_2816_TRIPLE_FWD_WAVES,
    _bwd_progs_2816,
    _fwd_progs_2816,
    fused_triple_rms_norm_with_skip,
)


@pytest.mark.parametrize("weight_grad", [True, False], ids=["trained-w", "frozen-w"])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32], ids=["bf16-w", "fp32-w"])
@pytest.mark.parametrize("use_skip", [True, False], ids=["with-skip", "no-skip"])
def test_fused_triple_rms_norm_with_skip_cpu_matches_eager(weight_grad, weight_dtype, use_skip):
    torch.manual_seed(7)
    x = torch.randn(2, 5, 16, dtype=torch.bfloat16, requires_grad=True)
    w1 = torch.randn(16, dtype=weight_dtype, requires_grad=weight_grad)
    w2 = torch.randn(16, dtype=weight_dtype, requires_grad=weight_grad)
    w3 = torch.randn(16, dtype=weight_dtype, requires_grad=weight_grad)
    dy1, dy2, dy3, dskip = (torch.randn_like(x) for _ in range(4))

    y1, y2, y3, x_skip = fused_triple_rms_norm_with_skip(x, w1, w2, w3, 1e-6)
    loss = (y1 * dy1 + y2 * dy2 + y3 * dy3).sum()
    if use_skip:
        loss = loss + (x_skip * dskip).sum()
    loss.backward()

    x_ref = x.detach().clone().requires_grad_(True)
    w1_ref = w1.detach().clone().requires_grad_(weight_grad)
    w2_ref = w2.detach().clone().requires_grad_(weight_grad)
    w3_ref = w3.detach().clone().requires_grad_(weight_grad)

    def _ref_norm(t, w):
        if weight_dtype != t.dtype:
            return F.rms_norm(t.float(), (16,), w.float(), 1e-6).type_as(t)
        return F.rms_norm(t, (16,), w, 1e-6)

    r1, r2, r3 = _ref_norm(x_ref, w1_ref), _ref_norm(x_ref, w2_ref), _ref_norm(x_ref, w3_ref)
    ref_loss = (r1 * dy1 + r2 * dy2 + r3 * dy3).sum()
    if use_skip:
        ref_loss = ref_loss + (x_ref * dskip).sum()
    ref_loss.backward()

    assert torch.equal(y1, r1)
    assert torch.equal(y2, r2)
    assert torch.equal(y3, r3)
    assert torch.equal(x_skip, x)
    assert torch.equal(x.grad, x_ref.grad)
    if weight_grad:
        assert torch.equal(w1.grad, w1_ref.grad)
        assert torch.equal(w2.grad, w2_ref.grad)
        assert torch.equal(w3.grad, w3_ref.grad)


def test_bwd_progs_2816_scales_waves_by_row_count():
    with patch.object(rmsnorm_mod, "_sm_count", return_value=148):
        assert _bwd_progs_2816(64, 0, max_waves=_FAST_2816_BWD_WAVES) == 64
        assert _bwd_progs_2816(1024, 0, max_waves=_FAST_2816_BWD_WAVES) == 148
        assert _bwd_progs_2816(2048, 0, max_waves=_FAST_2816_BWD_WAVES) == 148
        assert _bwd_progs_2816(4096, 0, max_waves=_FAST_2816_BWD_WAVES) == 296
        assert _bwd_progs_2816(8192, 0, max_waves=_FAST_2816_BWD_WAVES) == 148 * _FAST_2816_BWD_WAVES
        assert _bwd_progs_2816(20480, 0, max_waves=_FAST_2816_TRIPLE_BWD_WAVES) == 148 * _FAST_2816_TRIPLE_BWD_WAVES
        assert _fwd_progs_2816(64, 0, waves=_FAST_2816_FWD_WAVES) == 64
        assert _fwd_progs_2816(8192, 0, waves=_FAST_2816_FWD_WAVES) == 148 * _FAST_2816_FWD_WAVES
        assert _fwd_progs_2816(16384, 0, waves=_FAST_2816_TRIPLE_FWD_WAVES) == 148 * _FAST_2816_TRIPLE_FWD_WAVES


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
