#!/usr/bin/env python
"""CPU tests for ``halo/kernels/joint_linear.py`` and packed ``fused_qkv_norm_rope_packed``."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels.joint_linear import (
    can_use_joint_linear,
    joint_linear,
    joint_linear_enabled,
    joint_linear_modules,
)
from halo.kernels.qk_norm_rope import (
    can_use_fused_qkv_norm_rope_packed,
    eager_qkv_norm_rope,
    eager_qkv_norm_rope_packed,
    fused_qkv_norm_rope_packed,
)


def test_joint_linear_env_flag(monkeypatch):
    monkeypatch.delenv("HALO_JOINT_LINEAR", raising=False)
    assert joint_linear_enabled() is True
    monkeypatch.setenv("HALO_JOINT_LINEAR", "0")
    assert joint_linear_enabled() is False


@pytest.mark.parametrize("shape", [(5, 16), (2, 7, 16)])
@pytest.mark.parametrize("out_sizes", [(12, 12), (24, 8, 8)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_joint_linear_matches_separate_linear_fwd_and_bwd(shape, out_sizes, dtype):
    torch.manual_seed(42)
    k = shape[-1]
    x0 = torch.randn(*shape, dtype=dtype)
    ws0 = [torch.randn(n, k, dtype=dtype) * 0.2 for n in out_sizes]
    dy = torch.randn(*shape[:-1], sum(out_sizes), dtype=dtype)

    x_ref = x0.clone().requires_grad_(True)
    ws_ref = [w.clone().requires_grad_(True) for w in ws0]
    y_ref = torch.cat([F.linear(x_ref, w) for w in ws_ref], dim=-1)
    y_ref.backward(dy)

    x_got = x0.clone().requires_grad_(True)
    ws_got = [w.clone().requires_grad_(True) for w in ws0]
    y_got = joint_linear(x_got, *ws_got)
    y_got.backward(dy)

    tol = {"rtol": 1e-5, "atol": 1e-5} if dtype == torch.float32 else {"rtol": 2e-2, "atol": 2e-2}
    torch.testing.assert_close(y_got, y_ref, **tol)
    torch.testing.assert_close(x_got.grad, x_ref.grad, **tol)
    for w_got, w_ref in zip(ws_got, ws_ref, strict=True):
        assert w_got.grad is not None
        assert w_got.grad.is_contiguous()
        torch.testing.assert_close(w_got.grad, w_ref.grad, **tol)


def test_joint_linear_fp64_gradcheck_and_partial_grads():
    torch.manual_seed(7)
    x = torch.randn(2, 3, 6, dtype=torch.float64, requires_grad=True)
    w1 = torch.randn(4, 6, dtype=torch.float64, requires_grad=True)
    w2 = torch.randn(5, 6, dtype=torch.float64, requires_grad=True)
    w3 = torch.randn(3, 6, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(joint_linear, (x, w1, w2, w3))

    # Partial requires_grad: only w2 trainable, x and w1/w3 frozen.
    x_f = x.detach().clone().requires_grad_(False)
    w1_f = w1.detach().clone().requires_grad_(False)
    w2_t = w2.detach().clone().requires_grad_(True)
    w3_f = w3.detach().clone().requires_grad_(False)
    dy = torch.randn(2, 3, 12, dtype=torch.float64)
    y = joint_linear(x_f, w1_f, w2_t, w3_f)
    y.backward(dy)
    assert x_f.grad is None and w1_f.grad is None and w3_f.grad is None
    ref_dw2 = dy[..., 4:9].reshape(-1, 5).t() @ x_f.reshape(-1, 6)
    torch.testing.assert_close(w2_t.grad, ref_dw2)

    # Non-contiguous input still computes exact forward and backward.
    x_nc = torch.randn(3, 2, 6, dtype=torch.float64).transpose(0, 1).requires_grad_(True)
    assert not x_nc.is_contiguous()
    w1_nc = w1.detach().clone().requires_grad_(True)
    w2_nc = w2.detach().clone().requires_grad_(True)
    y_nc = joint_linear(x_nc, w1_nc, w2_nc)
    dy_nc = torch.randn_like(y_nc)
    y_nc.backward(dy_nc)

    x_c = x_nc.detach().contiguous().requires_grad_(True)
    w1_c = w1.detach().clone().requires_grad_(True)
    w2_c = w2.detach().clone().requires_grad_(True)
    torch.cat((F.linear(x_c, w1_c), F.linear(x_c, w2_c)), dim=-1).backward(dy_nc)
    torch.testing.assert_close(x_nc.grad, x_c.grad)
    torch.testing.assert_close(w1_nc.grad, w1_c.grad)
    torch.testing.assert_close(w2_nc.grad, w2_c.grad)


def test_joint_linear_guards_and_cpu_fallback():
    x = torch.randn(2, 4, 8)
    m1 = nn.Linear(8, 6, bias=False)
    m2 = nn.Linear(8, 4, bias=False)
    assert not can_use_joint_linear(x, (m1, m2))
    out = joint_linear_modules(x, (m1, m2))
    assert torch.equal(out, torch.cat((m1(x), m2(x)), dim=-1))

    with torch.no_grad():
        out_ng = joint_linear(x, m1.weight, m2.weight)
    torch.testing.assert_close(out_ng, out, rtol=1e-6, atol=1e-6)

    # Checkpointed reentrant pass exercises both no_grad (Pass 1) and in_backward_pass() (Pass 2).
    x_c = x.clone().requires_grad_(True)
    w1_c = m1.weight.detach().clone().requires_grad_(True)
    w2_c = m2.weight.detach().clone().requires_grad_(True)
    y_c = torch.utils.checkpoint.checkpoint(lambda inp: joint_linear(inp, w1_c, w2_c), x_c, use_reentrant=True)
    dy = torch.randn_like(y_c)
    y_c.backward(dy)

    x_r = x.clone().requires_grad_(True)
    w1_r = m1.weight.detach().clone().requires_grad_(True)
    w2_r = m2.weight.detach().clone().requires_grad_(True)
    torch.cat((F.linear(x_r, w1_r), F.linear(x_r, w2_r)), dim=-1).backward(dy)
    torch.testing.assert_close(x_c.grad, x_r.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(w1_c.grad, w1_r.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(w2_c.grad, w2_r.grad, rtol=1e-5, atol=1e-5)

    with pytest.raises(ValueError, match="at least two"):
        joint_linear(x, m1.weight)


@pytest.mark.parametrize("k_eq_v", [False, True])
@pytest.mark.parametrize("ndim", [3, 4])
def test_fused_qkv_norm_rope_packed_cpu_fallback_matches_unpacked(k_eq_v, ndim):
    torch.manual_seed(13)
    b, s, hq, hkv, d = 2, 5, 4, 2, 32
    total_h = hq + hkv + (0 if k_eq_v else hkv)
    qkv0 = torch.randn(b, s, total_h * d) if ndim == 3 else torch.randn(b, s, total_h, d)
    qw0 = torch.randn(d) * 0.2 + 1.0
    kw0 = torch.randn(d) * 0.2 + 1.0
    angles = torch.randn(b, s, d // 2)
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1)
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1)

    assert not can_use_fused_qkv_norm_rope_packed(qkv0, hq, hkv, d, qw0, kw0, cos, sin, k_eq_v=k_eq_v)

    qkv_got = qkv0.clone().requires_grad_(True)
    qw_got = qw0.clone().requires_grad_(True)
    kw_got = kw0.clone().requires_grad_(True)
    oq_got, ok_got, ov_got = fused_qkv_norm_rope_packed(
        qkv_got, hq, hkv, d, qw_got, kw_got, cos, sin, k_eq_v=k_eq_v, eps=1e-6
    )

    qkv_ref = qkv0.clone().requires_grad_(True)
    qw_ref = qw0.clone().requires_grad_(True)
    kw_ref = kw0.clone().requires_grad_(True)
    oq_ref, ok_ref, ov_ref = eager_qkv_norm_rope_packed(
        qkv_ref, hq, hkv, d, qw_ref, kw_ref, cos, sin, k_eq_v=k_eq_v, eps=1e-6
    )

    qkv_4d = qkv0.view(b, s, total_h, d)
    oq_u, ok_u, ov_u = eager_qkv_norm_rope(
        qkv_4d.narrow(2, 0, hq),
        qkv_4d.narrow(2, hq, hkv),
        None if k_eq_v else qkv_4d.narrow(2, hq + hkv, hkv),
        qw0,
        kw0,
        cos,
        sin,
        eps=1e-6,
    )
    assert torch.equal(oq_got, oq_ref) and torch.equal(oq_got, oq_u)
    assert torch.equal(ok_got, ok_ref) and torch.equal(ok_got, ok_u)
    assert torch.equal(ov_got, ov_ref) and torch.equal(ov_got, ov_u)

    dq, dk, dv = torch.randn_like(oq_got), torch.randn_like(ok_got), torch.randn_like(ov_got)
    torch.autograd.backward((oq_got, ok_got, ov_got), (dq, dk, dv))
    torch.autograd.backward((oq_ref, ok_ref, ov_ref), (dq, dk, dv))
    torch.testing.assert_close(qkv_got.grad, qkv_ref.grad, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(qw_got.grad, qw_ref.grad, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(kw_got.grad, kw_ref.grad, rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
