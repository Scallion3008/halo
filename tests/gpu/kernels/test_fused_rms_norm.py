#!/usr/bin/env python
"""GPU parity tests for high-occupancy Blackwell Triton RMSNorm across single-tile and split-tail widths,
gemma/llama/none casting modes, weight offsets, weightless/frozen weights, mixed dtypes, and native routing."""

from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels.fused_rms_norm import (
    blackwell_rms_norm_enabled,
    fused_rms_norm,
    should_use_fused_rms_norm,
    warm_fused_rms_norm_kernels,
    warm_model_rms_norm_kernels,
)
from halo.model_loading.liger.fused_modules import _native_rms_norm_class
from tests.common.harness import gpu_test_main
from tests.common.rank_log import log


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()


def _eager_reference(
    x: torch.Tensor,
    w: torch.Tensor | None,
    *,
    eps: float,
    offset: float,
    casting_mode: str,
) -> torch.Tensor:
    shape = (x.shape[-1],)
    w_eff = (w + offset) if (w is not None and offset != 0.0) else w
    if casting_mode == "llama":
        normed = F.rms_norm(x, shape, None, eps)
        return normed if w_eff is None else w_eff * normed
    if w_eff is not None and w_eff.dtype != x.dtype:
        return F.rms_norm(x.float(), shape, w_eff.float(), eps).type_as(x)
    return F.rms_norm(x, shape, w_eff, eps)


def _check_parity(
    name: str,
    *,
    shape: tuple[int, ...],
    act_dtype: torch.dtype,
    weight_dtype: torch.dtype | None = None,
    eps: float = 1e-5,
    offset: float = 0.0,
    casting_mode: str = "gemma",
    weight_requires_grad: bool = True,
    non_contiguous: bool = False,
) -> dict[str, bool]:
    gen = torch.Generator(device="cuda").manual_seed(17)
    h = shape[-1]
    x_raw = torch.randn(shape, device="cuda", dtype=act_dtype, generator=gen) * 2.5
    if non_contiguous:
        x_raw = x_raw.transpose(0, 1)
    x_ref = x_raw.detach().clone().requires_grad_(True)
    x_tri = x_raw.detach().clone().requires_grad_(True)

    if weight_dtype is not None:
        w_base = torch.empty(h, device="cuda", dtype=weight_dtype).uniform_(0.3, 2.5, generator=gen)
        w_ref = w_base.detach().clone().requires_grad_(weight_requires_grad)
        w_tri = w_base.detach().clone().requires_grad_(weight_requires_grad)
    else:
        w_ref = None
        w_tri = None

    y_ref = _eager_reference(x_ref, w_ref, eps=eps, offset=offset, casting_mode=casting_mode)
    y_tri = fused_rms_norm(x_tri, w_tri, eps=eps, offset=offset, casting_mode=casting_mode)

    dy = torch.randn(y_ref.shape, device="cuda", dtype=y_ref.dtype, generator=gen)
    y_ref.backward(dy)
    y_tri.backward(dy)

    tol_rel = 1e-5 if act_dtype == torch.float32 else 1.5e-2
    y_rel = _rel_l2(y_tri, y_ref)
    dx_rel = _rel_l2(x_tri.grad, x_ref.grad)
    dtype_ok = y_tri.dtype == y_ref.dtype and x_tri.grad.dtype == x_ref.grad.dtype

    dw_ok = True
    dw_rel = 0.0
    if w_ref is not None and weight_requires_grad:
        dw_rel = _rel_l2(w_tri.grad, w_ref.grad)
        dw_ok = dw_rel < tol_rel and w_tri.grad.dtype == w_ref.grad.dtype
    elif w_tri is not None:
        dw_ok = w_tri.grad is None

    log(f"{name}: y_rel={y_rel:.3e}, dx_rel={dx_rel:.3e}, dw_rel={dw_rel:.3e}, dtype_ok={dtype_ok}")
    return {
        f"{name}_fwd": y_rel < tol_rel and dtype_ok,
        f"{name}_dx": dx_rel < tol_rel,
        f"{name}_dw": dw_ok,
    }


def _check_casting_mode_distinction() -> dict[str, bool]:
    """Verify llama mode rounds normalized activations before weight multiply while gemma mode stays fp32."""
    gen = torch.Generator(device="cuda").manual_seed(31)
    x = torch.randn(256, 2688, device="cuda", dtype=torch.bfloat16, generator=gen) * 3.0
    w = torch.empty(2688, device="cuda", dtype=torch.bfloat16).uniform_(0.3, 3.0, generator=gen)
    eager_llama = F.rms_norm(x, (2688,), None, 1e-6) * w
    eager_gemma = F.rms_norm(x, (2688,), w, 1e-6)

    out_llama = fused_rms_norm(x, w, eps=1e-6, casting_mode="llama")
    out_gemma = fused_rms_norm(x, w, eps=1e-6, casting_mode="gemma")

    llama_vs_llama = (out_llama != eager_llama).float().mean().item()
    gemma_vs_llama = (out_gemma != eager_llama).float().mean().item()
    gemma_vs_gemma = (out_gemma != eager_gemma).float().mean().item()
    log(
        f"casting_distinction: llama_vs_llama={llama_vs_llama:.4%}, "
        f"gemma_vs_llama={gemma_vs_llama:.4%}, gemma_vs_gemma={gemma_vs_gemma:.4%}"
    )
    return {
        "casting_llama_matches_llama": llama_vs_llama < gemma_vs_llama and llama_vs_llama < 1e-3,
        "casting_gemma_matches_gemma": gemma_vs_gemma < gemma_vs_llama and gemma_vs_gemma < 1e-3,
    }


def _check_native_routing_and_env_toggle() -> dict[str, bool]:
    class _DummyNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-5, with_scale: bool = True):
            super().__init__()
            self.variance_epsilon = eps
            self.with_scale = with_scale
            if with_scale:
                self.weight = nn.Parameter(torch.ones(dim))

    patched_cls = _native_rms_norm_class(_DummyNorm, casting_mode="gemma")
    norm = patched_cls(2688, eps=1e-5).to(device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)
    warm_model_rms_norm_kernels(norm)

    # Large activation (16384 x 2688 = 44.0M >= 24M threshold) routes to Blackwell Triton when enabled.
    x = torch.randn(4, 4096, 2688, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn_like(x)
    x_small = torch.randn(2, 128, 2688, device="cuda", dtype=torch.bfloat16)

    x_on = x.detach().clone().requires_grad_(True)
    prev = os.environ.get("HALO_BLACKWELL_RMS_NORM")
    try:
        os.environ["HALO_BLACKWELL_RMS_NORM"] = "1"
        enabled_on = blackwell_rms_norm_enabled()
        routes_large = should_use_fused_rms_norm(x, norm.weight)
        skips_small = not should_use_fused_rms_norm(x_small, norm.weight)
        norm.weight.grad = None
        y_on = norm(x_on)
        y_on.backward(dy)
        dw_on = norm.weight.grad.clone()

        os.environ["HALO_BLACKWELL_RMS_NORM"] = "0"
        enabled_off = blackwell_rms_norm_enabled()
        skips_when_off = not should_use_fused_rms_norm(x, norm.weight)
        x_off = x.detach().clone().requires_grad_(True)
        norm.weight.grad = None
        y_off = norm(x_off)
        y_off.backward(dy)
        dw_off = norm.weight.grad.clone()
    finally:
        if prev is None:
            os.environ.pop("HALO_BLACKWELL_RMS_NORM", None)
        else:
            os.environ["HALO_BLACKWELL_RMS_NORM"] = prev

    y_rel = _rel_l2(y_on, y_off)
    dx_rel = _rel_l2(x_on.grad, x_off.grad)
    dw_rel = _rel_l2(dw_on, dw_off)
    log(f"native_routing: y_rel={y_rel:.3e}, dx_rel={dx_rel:.3e}, dw_rel={dw_rel:.3e}")
    return {
        "env_toggle_works": enabled_on is True and enabled_off is False and skips_when_off,
        "native_routing_threshold": routes_large and skips_small,
        "native_routing_parity": max(y_rel, dx_rel, dw_rel) < 1.5e-2,
    }


def _check_empty_and_warmup() -> dict[str, bool]:
    x = torch.empty((0, 2688), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.ones(2688, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = fused_rms_norm(x, w, eps=1e-5, casting_mode="gemma")
    y.sum().backward()
    empty_ok = (
        y.shape == (0, 2688)
        and x.grad is not None
        and x.grad.shape == (0, 2688)
        and w.grad is not None
        and torch.count_nonzero(w.grad).item() == 0
    )

    warm_fused_rms_norm_kernels(2688, torch.device("cuda"), torch.bfloat16, casting_mode="gemma")
    warm_fused_rms_norm_kernels(4096, torch.device("cuda"), torch.bfloat16, casting_mode="llama")
    warm_fused_rms_norm_kernels(128, torch.device("cuda"), torch.bfloat16, has_weight=False)
    torch.cuda.synchronize()
    return {"empty_ok": empty_ok, "warmup_ok": True}


@gpu_test_main(min_world_size=1, prefix="fused_rms_norm")
def run(_ctx):
    checks = {}
    # Split-tail non-pow2 (Nemotron H=2688 = 2048 + 640) in gemma, llama, none, offset=1.0, mixed weight, frozen, weightless
    checks.update(
        _check_parity(
            "nemotron_2688_gemma_bf16",
            shape=(4096, 2688),
            act_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            casting_mode="gemma",
        )
    )
    checks.update(
        _check_parity(
            "nemotron_2688_llama_bf16",
            shape=(4096, 2688),
            act_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            casting_mode="llama",
        )
    )
    checks.update(
        _check_parity(
            "nemotron_2688_none_bf16",
            shape=(1024, 2688),
            act_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            casting_mode="none",
        )
    )
    checks.update(
        _check_parity(
            "nemotron_2688_offset1",
            shape=(1024, 2688),
            act_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            offset=1.0,
        )
    )
    checks.update(
        _check_parity(
            "nemotron_2688_w_fp32_gemma",
            shape=(1024, 2688),
            act_dtype=torch.bfloat16,
            weight_dtype=torch.float32,
            casting_mode="gemma",
        )
    )
    checks.update(
        _check_parity(
            "nemotron_2688_w_fp32_llama",
            shape=(1024, 2688),
            act_dtype=torch.bfloat16,
            weight_dtype=torch.float32,
            casting_mode="llama",
        )
    )
    checks.update(
        _check_parity(
            "nemotron_2688_frozen_w",
            shape=(2048, 2688),
            act_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            weight_requires_grad=False,
        )
    )
    checks.update(
        _check_parity("nemotron_2688_weightless", shape=(2048, 2688), act_dtype=torch.bfloat16, weight_dtype=None)
    )
    # Even split-tail (H=3072 = 2048 + 1024)
    checks.update(
        _check_parity(
            "split_even_3072_bf16", shape=(2048, 3072), act_dtype=torch.bfloat16, weight_dtype=torch.bfloat16
        )
    )
    # Single-tile pow2 (H=4096) and single-tile ragged (H=3840 Gemma 4, H=96 QK norm) + fp16 + fp32 + 3D non-contiguous
    checks.update(
        _check_parity(
            "pow2_4096_gemma_bf16", shape=(4096, 4096), act_dtype=torch.bfloat16, weight_dtype=torch.bfloat16
        )
    )
    checks.update(
        _check_parity(
            "pow2_4096_llama_fp16",
            shape=(1024, 4096),
            act_dtype=torch.float16,
            weight_dtype=torch.float16,
            casting_mode="llama",
        )
    )
    checks.update(
        _check_parity("gemma4_3840_bf16", shape=(2048, 3840), act_dtype=torch.bfloat16, weight_dtype=torch.bfloat16)
    )
    checks.update(
        _check_parity(
            "small_96_fp32",
            shape=(8, 16, 96),
            act_dtype=torch.float32,
            weight_dtype=torch.float32,
            non_contiguous=True,
        )
    )
    checks.update(_check_casting_mode_distinction())
    checks.update(_check_native_routing_and_env_toggle())
    checks.update(_check_empty_and_warmup())
    return {"checks": checks}


if __name__ == "__main__":
    run()
