#!/usr/bin/env python
"""CPU contract tests for ``multi_tensor_l2_norm_sq``: empty inputs, mixed dtypes, non-contiguous/unaligned views,
and NaN/Inf propagation."""

from __future__ import annotations

import math

import pytest
import torch

from halo.kernels.grad_norm import multi_tensor_l2_norm_sq


def _reference_norm_sq(shards: list[torch.Tensor]) -> torch.Tensor:
    total = torch.zeros((), dtype=torch.float32)
    for shard in shards:
        if shard.numel():
            total = total + shard.norm(dtype=torch.float32).pow(2)
    return total


def test_empty_and_zero_numel_shards_return_zero():
    zero = multi_tensor_l2_norm_sq([], device="cpu")
    assert zero.shape == () and zero.dtype is torch.float32 and zero.item() == 0.0

    empty_tensors = [torch.empty(0, dtype=torch.bfloat16), torch.empty((3, 0), dtype=torch.float32)]
    zero_empty = multi_tensor_l2_norm_sq(empty_tensors, device="cpu")
    assert zero_empty.shape == () and zero_empty.dtype is torch.float32 and zero_empty.item() == 0.0


def test_mixed_dtypes_and_views_match_fp32_reference():
    g = torch.manual_seed(7)
    base = torch.randn(17, 13, generator=g, dtype=torch.bfloat16)
    shards = [
        torch.randn(5, 9, generator=g, dtype=torch.float32),
        torch.randn(11, 7, generator=g, dtype=torch.bfloat16),
        torch.randn(6, 8, generator=g, dtype=torch.float16),
        base.t(),
        base.reshape(-1)[1:],
        torch.randn(3, generator=g, dtype=torch.float32) * 1e3,
    ]
    got = multi_tensor_l2_norm_sq(shards, device="cpu")
    want = _reference_norm_sq(shards)
    assert got.shape == () and got.dtype is torch.float32
    torch.testing.assert_close(got, want, rtol=1e-6, atol=0)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_gradients_propagate(bad_value):
    good = torch.ones(16, dtype=torch.bfloat16)
    bad = torch.tensor([1.0, bad_value, 2.0], dtype=torch.float32)
    got = multi_tensor_l2_norm_sq([good, bad], device="cpu")
    if math.isnan(bad_value):
        assert torch.isnan(got)
    else:
        assert torch.isinf(got) and got.item() > 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
