#!/usr/bin/env python
"""CPU contract tests for Blackwell high-occupancy RMSNorm and fused residual-add + RMSNorm helpers."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from halo.env import env_pinned
from halo.kernels import rmsnorm as rmsnorm_mod
from halo.kernels.rmsnorm import (
    _FAST_2816_MIN_ROWS,
    _FAST_2816_WIDTH,
    _should_use_fast_2816,
    blackwell_triton_rms_norm_enabled,
    fused_add_rms_norm,
    fused_rms_norm_residual_add,
    rms_norm_gemma,
)


def test_blackwell_triton_rmsnorm_env_flag():
    with env_pinned("HALO_BLACKWELL_TRITON_RMSNORM", ""):
        assert blackwell_triton_rms_norm_enabled() is True
    with env_pinned("HALO_BLACKWELL_TRITON_RMSNORM", "0"):
        assert blackwell_triton_rms_norm_enabled() is False
    with env_pinned("HALO_BLACKWELL_TRITON_RMSNORM", "1"):
        assert blackwell_triton_rms_norm_enabled() is True


@pytest.mark.parametrize("weight_grad", [True, False], ids=["trained-w", "frozen-w"])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32], ids=["bf16-w", "fp32-w"])
def test_fused_rms_norm_residual_add_cpu_matches_eager(weight_grad, weight_dtype):
    torch.manual_seed(0)
    x = torch.randn(2, 5, 16, dtype=torch.bfloat16, requires_grad=True)
    res = torch.randn(2, 5, 16, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(16, dtype=weight_dtype, requires_grad=weight_grad)
    dy = torch.randn_like(x)

    out = fused_rms_norm_residual_add(x, res, w, 1e-6)
    out.backward(dy)

    x_ref = x.detach().clone().requires_grad_(True)
    r_ref = res.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(weight_grad)
    if weight_dtype != x_ref.dtype:
        norm_ref = F.rms_norm(x_ref.float(), (16,), w_ref.float(), 1e-6).type_as(x_ref)
    else:
        norm_ref = F.rms_norm(x_ref, (16,), w_ref, 1e-6)
    ref = r_ref + norm_ref
    ref.backward(dy)

    assert torch.equal(out, ref)
    assert torch.equal(x.grad, x_ref.grad)
    assert torch.equal(res.grad, r_ref.grad)
    if weight_grad:
        assert torch.equal(w.grad, w_ref.grad)


@pytest.mark.parametrize("weight_grad", [True, False], ids=["trained-w", "frozen-w"])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32], ids=["bf16-w", "fp32-w"])
def test_fused_add_rms_norm_cpu_matches_eager(weight_grad, weight_dtype):
    torch.manual_seed(1)
    a = torch.randn(2, 5, 16, dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn(2, 5, 16, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(16, dtype=weight_dtype, requires_grad=weight_grad)
    dy = torch.randn_like(a)

    out = fused_add_rms_norm(a, b, w, 1e-6)
    out.backward(dy)

    a_ref = a.detach().clone().requires_grad_(True)
    b_ref = b.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(weight_grad)
    s_ref = a_ref + b_ref
    if weight_dtype != s_ref.dtype:
        ref = F.rms_norm(s_ref.float(), (16,), w_ref.float(), 1e-6).type_as(s_ref)
    else:
        ref = F.rms_norm(s_ref, (16,), w_ref, 1e-6)
    ref.backward(dy)

    assert torch.equal(out, ref)
    assert torch.equal(a.grad, a_ref.grad)
    assert torch.equal(b.grad, b_ref.grad)
    if weight_grad:
        assert torch.equal(w.grad, w_ref.grad)


def test_rms_norm_gemma_weightless_cpu():
    x = torch.randn(4, 16, dtype=torch.bfloat16, requires_grad=True)
    out = rms_norm_gemma(x, None, 1e-6)
    ref = F.rms_norm(x, (16,), None, 1e-6)
    assert torch.equal(out, ref)


def test_should_use_fast_2816_gates_width_rows_device_and_flags():
    w = torch.nn.Parameter(torch.ones(_FAST_2816_WIDTH, dtype=torch.bfloat16))
    w_wrong_width = torch.nn.Parameter(torch.ones(512, dtype=torch.bfloat16))

    # CPU tensor is always rejected.
    cpu_big = torch.empty(_FAST_2816_MIN_ROWS, _FAST_2816_WIDTH, dtype=torch.bfloat16)
    assert _should_use_fast_2816(cpu_big, w) is False

    # Simulate plain torch.Tensor metadata on CUDA via a mock-free subclass/property override:
    # _should_use_fast_2816 checks `type(hidden_states) is torch.Tensor`, so test the early rejections and
    # verify a subclass (like DTensor) is rejected even on large CUDA-like shapes.
    class _FakeTensorSubclass(torch.Tensor):
        pass

    sub = torch.empty(2, _FAST_2816_WIDTH, dtype=torch.bfloat16).as_subclass(_FakeTensorSubclass)
    assert _should_use_fast_2816(sub, w) is False
    assert _should_use_fast_2816(cpu_big, None) is False
    assert _should_use_fast_2816(torch.empty(_FAST_2816_MIN_ROWS, 512, dtype=torch.bfloat16), w_wrong_width) is False

    # Tiny row count (< _FAST_2816_MIN_ROWS, e.g. 1-token decode) must never enter fast 2816 path.
    fake_small = SimpleNamespace(
        is_cuda=True,
        shape=(_FAST_2816_MIN_ROWS - 1, _FAST_2816_WIDTH),
        numel=lambda: (_FAST_2816_MIN_ROWS - 1) * _FAST_2816_WIDTH,
        dtype=torch.bfloat16,
    )
    with (
        patch.object(rmsnorm_mod, "_is_blackwell_cuda", return_value=True),
        env_pinned("HALO_BLACKWELL_TRITON_RMSNORM", "1"),
    ):
        assert _should_use_fast_2816(fake_small, w) is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
