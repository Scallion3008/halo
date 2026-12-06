#!/usr/bin/env python
"""GPU parity checks for the Blackwell Triton causal_conv1d channel-last backward kernel against upstream
``causal_conv1d_fn``: BF16 Lightning/long-context shapes, FP32 exactness, ``seq_idx`` document resets, optional bias,
non-multiple lengths/channels (including L <= 3), and patch dispatch/kill switch."""

from __future__ import annotations

import functools
import os

import torch
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
from causal_conv1d import causal_conv1d_fn

from halo.kernels.causal_conv1d_bwd import (
    causal_conv1d_bwd_w4_silu_triton,
    causal_conv1d_fn_triton_bwd,
    copy_last_dim_slice,
)
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

_SEED = 1234
_FP32_REL = 1e-5
_BF16_REL = 1e-3


def _make_seq_idx(batch: int, seqlen: int, device: torch.device) -> torch.Tensor:
    seq_idx = torch.zeros((batch, seqlen), device=device, dtype=torch.int32)
    for bi in range(batch):
        pos = 0
        doc = 0
        while pos < seqlen:
            step = min(seqlen - pos, 1 + (bi * 17 + doc * 53 + 11) % max(1, min(seqlen, 257)))
            seq_idx[bi, pos : pos + step] = doc
            pos += step
            doc += 1
    return seq_idx


def _check_conv1d_parity(
    device: torch.device,
    *,
    batch: int,
    seqlen: int,
    dim: int,
    dtype: torch.dtype,
    with_bias: bool,
    with_seq_idx: bool,
    tol: float,
) -> None:
    torch.manual_seed(_SEED)
    x_cl = torch.randn(batch, seqlen, dim, device=device, dtype=dtype)
    w0 = torch.randn(dim, 4, device=device, dtype=dtype) * 0.5
    b0 = torch.randn(dim, device=device, dtype=dtype) * 0.5 if with_bias else None
    dy_cl = torch.randn(batch, seqlen, dim, device=device, dtype=dtype)
    seq_idx = _make_seq_idx(batch, seqlen, device) if with_seq_idx else None

    x_ref = x_cl.clone().transpose(1, 2).requires_grad_(True)
    w_ref = w0.clone().requires_grad_(True)
    b_ref = b0.clone().requires_grad_(True) if with_bias else None
    y_ref = causal_conv1d_fn(x_ref, w_ref, b_ref, seq_idx=seq_idx, activation="silu")
    y_ref.backward(dy_cl.transpose(1, 2))

    x_tri = x_cl.clone().transpose(1, 2).requires_grad_(True)
    w_tri = w0.clone().requires_grad_(True)
    b_tri = b0.clone().requires_grad_(True) if with_bias else None
    y_tri = causal_conv1d_fn_triton_bwd(x_tri, w_tri, b_tri, seq_idx=seq_idx)
    y_tri.backward(dy_cl.transpose(1, 2))

    pairs = [
        ("out", y_tri, y_ref),
        ("dx", x_tri.grad, x_ref.grad),
        ("dweight", w_tri.grad, w_ref.grad),
    ]
    if with_bias:
        pairs.append(("dbias", b_tri.grad, b_ref.grad))

    for name, actual, expected in pairs:
        assert actual.isfinite().all(), f"{name} has non-finite values"
        rel = fro_rel_err(actual, expected)
        assert rel <= tol, f"{name} rel L2 {rel:.3e} > {tol:.3e}"


def test_strided_in_proj_and_dx_out_parity(device: torch.device) -> None:
    torch.manual_seed(_SEED)
    batch, seqlen, dim, proj_dim = 2, 4096, 6144, 10304
    proj = torch.randn(batch, seqlen, proj_dim, device=device, dtype=torch.bfloat16)
    x_strided = proj[..., 4096 : 4096 + dim].transpose(1, 2)
    w = torch.randn(dim, 4, device=device, dtype=torch.bfloat16) * 0.5
    b = torch.randn(dim, device=device, dtype=torch.bfloat16) * 0.5
    dy = torch.randn(batch, seqlen, dim, device=device, dtype=torch.bfloat16).transpose(1, 2)
    seq_idx = _make_seq_idx(batch, seqlen, device)

    x_ref = x_strided.detach().clone().requires_grad_(True)
    w_ref = w.clone().requires_grad_(True)
    b_ref = b.clone().requires_grad_(True)
    y_ref = causal_conv1d_fn(x_ref, w_ref, b_ref, seq_idx=seq_idx, activation="silu")
    y_ref.backward(dy)

    dproj = torch.full_like(proj, 7.0)
    dx_slice = dproj[..., 4096 : 4096 + dim].transpose(1, 2)
    dx_tri, dw_tri, db_tri = causal_conv1d_bwd_w4_silu_triton(x_strided, w, b, dy, seq_idx, dx_out=dx_slice)
    assert dx_tri.data_ptr() == dx_slice.data_ptr()
    assert torch.all(dproj[..., :4096] == 7.0) and torch.all(dproj[..., 4096 + dim :] == 7.0)
    for name, actual, expected in (("dx", dx_tri, x_ref.grad), ("dw", dw_tri, w_ref.grad), ("db", db_tri, b_ref.grad)):
        rel = fro_rel_err(actual, expected)
        assert rel <= _BF16_REL, f"{name} strided rel L2 {rel:.3e} > {_BF16_REL:.3e}"

    src_gate = torch.randn(batch, seqlen, 4096, device=device, dtype=torch.bfloat16)
    copy_last_dim_slice(dproj[..., :4096], src_gate)
    assert torch.equal(dproj[..., :4096], src_gate)


def test_patched_dispatch_threshold_and_kill_switch(device: torch.device) -> None:
    apply_nemotron_h_patches()
    w = torch.randn(256, 4, device=device, dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn(256, device=device, dtype=torch.bfloat16, requires_grad=True)

    # Large batch (>= 8192 tokens) dispatches to Triton backward when enabled.
    x_big = torch.randn(4, 2048, 256, device=device, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
    os.environ["HALO_NEMOTRON_TRITON_CONV1D_BWD"] = "1"
    y_triton = nemotron_modeling.causal_conv1d_fn(x_big, w, b, activation="silu")
    assert "CausalConv1dTritonBwdFunction" in type(y_triton.grad_fn).__name__, type(y_triton.grad_fn).__name__

    # Small batch (< 8192 tokens) stays on upstream CUDA backward.
    x_small = torch.randn(1, 512, 256, device=device, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
    y_small = nemotron_modeling.causal_conv1d_fn(x_small, w, b, activation="silu")
    assert "CausalConv1dTritonBwdFunction" not in type(y_small.grad_fn).__name__, type(y_small.grad_fn).__name__

    # Kill switch disables Triton backward even on large batches.
    os.environ["HALO_NEMOTRON_TRITON_CONV1D_BWD"] = "0"
    try:
        y_up = nemotron_modeling.causal_conv1d_fn(x_big, w, b, activation="silu")
        assert "CausalConv1dTritonBwdFunction" not in type(y_up.grad_fn).__name__, type(y_up.grad_fn).__name__
        assert fro_rel_err(y_triton, y_up) == 0.0
    finally:
        os.environ.pop("HALO_NEMOTRON_TRITON_CONV1D_BWD", None)


@gpu_test_main(exact_world_size=1, prefix="causal_conv1d_bwd")
def run(ctx):
    device = ctx.device
    checks: dict[str, bool] = {}
    cases = [
        ("bf16_lightning_4096x4_seq", 4, 4096, 6144, torch.bfloat16, True, True, _BF16_REL),
        ("bf16_lightning_4096x4_noseq", 4, 4096, 6144, torch.bfloat16, True, False, _BF16_REL),
        ("bf16_long_16384x2_seq", 2, 16384, 6144, torch.bfloat16, True, True, _BF16_REL),
        ("bf16_nobias_seq", 2, 513, 304, torch.bfloat16, False, True, _BF16_REL),
        ("fp32_seq_nonmult", 3, 259, 304, torch.float32, True, True, _FP32_REL),
        ("fp32_nobias_noseq", 2, 137, 256, torch.float32, False, False, _FP32_REL),
        ("fp32_tiny_L1", 2, 1, 64, torch.float32, True, True, _FP32_REL),
        ("fp32_tiny_L2", 2, 2, 64, torch.float32, True, True, _FP32_REL),
        ("fp32_tiny_L3", 2, 3, 64, torch.float32, True, True, _FP32_REL),
        ("fp32_tile_edge_129", 2, 129, 304, torch.float32, True, True, _FP32_REL),
    ]
    for name, b, seqlen, dim, dtype, with_bias, with_seq_idx, tol in cases:
        record_check(
            checks,
            name,
            functools.partial(
                _check_conv1d_parity,
                device,
                batch=b,
                seqlen=seqlen,
                dim=dim,
                dtype=dtype,
                with_bias=with_bias,
                with_seq_idx=with_seq_idx,
                tol=tol,
            ),
        )
    record_check(
        checks,
        "strided_in_proj_and_dx_out_parity",
        functools.partial(test_strided_in_proj_and_dx_out_parity, device),
    )
    record_check(
        checks,
        "patched_dispatch_threshold_and_kill_switch",
        functools.partial(test_patched_dispatch_threshold_and_kill_switch, device),
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
