#!/usr/bin/env python
"""GPU parity checks for the fused Triton grouped gated RMSNorm against upstream ``NemotronHRMSNormGated``:
Lightning and Super VL group sizes, gated and ungated modes, FP32 and BF16 forward/backward gradients, and patch
dispatch."""

from __future__ import annotations

import functools
import os

import torch
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling

from halo.kernels.grouped_rms_norm_gated import grouped_rms_norm_gated
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

_SEED = 1234
_FP32_REL = 1e-5
_BF16_REL = 5e-3


def _check_norm_parity(
    device: torch.device,
    shape: tuple[int, ...],
    group_size: int,
    dtype: torch.dtype,
    with_gate: bool,
    tol: float,
) -> None:
    torch.manual_seed(_SEED)
    eps = 1e-5
    hidden_size = shape[-1]
    mod = nemotron_modeling.NemotronHRMSNormGated(hidden_size, group_size, eps=eps).to(device=device, dtype=dtype)
    with torch.no_grad():
        mod.weight.normal_(mean=1.0, std=0.2)

    x_ref = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
    g_ref = torch.randn(shape, device=device, dtype=dtype, requires_grad=True) if with_gate else None
    dy = torch.randn(shape, device=device, dtype=dtype)

    prev = os.environ.get("HALO_NEMOTRON_FUSED_GATED_NORM")
    os.environ["HALO_NEMOTRON_FUSED_GATED_NORM"] = "0"
    try:
        y_ref = mod(x_ref, g_ref)
        y_ref.backward(dy)
    finally:
        if prev is None:
            os.environ.pop("HALO_NEMOTRON_FUSED_GATED_NORM", None)
        else:
            os.environ["HALO_NEMOTRON_FUSED_GATED_NORM"] = prev

    dx_ref = x_ref.grad.clone()
    dw_ref = mod.weight.grad.clone()
    dg_ref = g_ref.grad.clone() if with_gate else None

    x_tri = x_ref.detach().clone().requires_grad_(True)
    w_tri = mod.weight.detach().clone().requires_grad_(True)
    g_tri = g_ref.detach().clone().requires_grad_(True) if with_gate else None
    y_tri = grouped_rms_norm_gated(x_tri, w_tri, group_size, eps, g_tri)
    y_tri.backward(dy)

    assert y_tri.dtype == y_ref.dtype, f"dtype mismatch: {y_tri.dtype} vs {y_ref.dtype}"
    assert fro_rel_err(y_tri, y_ref) <= tol, f"out rel L2 {fro_rel_err(y_tri, y_ref):.3e}"
    assert fro_rel_err(x_tri.grad, dx_ref) <= tol, f"dx rel L2 {fro_rel_err(x_tri.grad, dx_ref):.3e}"
    assert fro_rel_err(w_tri.grad, dw_ref) <= tol, f"dw rel L2 {fro_rel_err(w_tri.grad, dw_ref):.3e}"
    if with_gate:
        assert fro_rel_err(g_tri.grad, dg_ref) <= tol, f"dg rel L2 {fro_rel_err(g_tri.grad, dg_ref):.3e}"


def test_patched_module_dispatches_and_respects_kill_switch(device: torch.device) -> None:
    apply_nemotron_h_patches()
    mod = nemotron_modeling.NemotronHRMSNormGated(4096, 512, eps=1e-5).to(device=device, dtype=torch.bfloat16)
    x = torch.randn(1, 256, 4096, device=device, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(1, 256, 4096, device=device, dtype=torch.bfloat16, requires_grad=True)

    os.environ["HALO_NEMOTRON_FUSED_GATED_NORM"] = "1"
    y_fused = mod(x, g)
    assert "GroupedRMSNormGatedFunction" in type(y_fused.grad_fn).__name__, type(y_fused.grad_fn).__name__

    os.environ["HALO_NEMOTRON_FUSED_GATED_NORM"] = "0"
    try:
        y_eager = mod(x, g)
        assert "GroupedRMSNormGatedFunction" not in type(y_eager.grad_fn).__name__, type(y_eager.grad_fn).__name__
        assert fro_rel_err(y_fused, y_eager) <= _BF16_REL
    finally:
        os.environ.pop("HALO_NEMOTRON_FUSED_GATED_NORM", None)


@gpu_test_main(exact_world_size=1, prefix="grouped_rms_norm_gated")
def run(ctx):
    device = ctx.device
    checks: dict[str, bool] = {}
    cases = [
        ("lightning_bf16_gated", (1, 4096, 4096), 512, torch.bfloat16, True, _BF16_REL),
        ("lightning_bf16_large_batch", (12, 4096, 4096), 512, torch.bfloat16, True, _BF16_REL),
        ("supervl_bf16_gated", (1, 2048, 8192), 1024, torch.bfloat16, True, _BF16_REL),
        ("lightning_fp32_gated", (1, 1024, 4096), 512, torch.float32, True, _FP32_REL),
        ("lightning_bf16_nogate", (1, 2048, 4096), 512, torch.bfloat16, False, _BF16_REL),
        ("tiny_non_pow2_rows", (2, 137, 64), 32, torch.bfloat16, True, _BF16_REL),
    ]
    for name, shape, gs, dtype, with_gate, tol in cases:
        record_check(checks, name, functools.partial(_check_norm_parity, device, shape, gs, dtype, with_gate, tol))
    record_check(
        checks,
        "patched_dispatch_and_kill_switch",
        functools.partial(test_patched_module_dispatches_and_respects_kill_switch, device),
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
