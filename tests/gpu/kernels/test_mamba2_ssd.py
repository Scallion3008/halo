#!/usr/bin/env python
"""GPU parity and memory checks for the fused Triton Mamba-2 SSD kernel against Nemotron-H's grouped PyTorch scan:
FP32 exactness, BF16 Lightning parity, arbitrary lengths, initial/final states, ``seq_idx`` document isolation,
optional parameters/clamping, and activation memory savings."""

from __future__ import annotations

import functools
import os

import torch
from torch.utils.checkpoint import checkpoint

from halo.kernels import mamba2_ssd
from halo.kernels.mamba2_ssd import mamba2_ssd_chunk_scan
from halo.models.families import nemotron_h
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

_SEED = 1234
_FP32_REL = 1e-5
_BF16_REL = 1.5e-2
_CROSSED_REL = 1e-1


def _ref_scan(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    initial_states: torch.Tensor | None,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    return_final_states: bool,
    seq_idx: torch.Tensor | None = None,
):
    heads = hidden_states.shape[2]
    prev = os.environ.get("HALO_MAMBA2_SSD_KERNEL")
    os.environ["HALO_MAMBA2_SSD_KERNEL"] = "0"
    try:
        return nemotron_h._document_chunk_scan(
            hidden_states,
            dt,
            A,
            B,
            C,
            chunk_size=chunk_size,
            D=D if D is not None else torch.zeros(heads, device=hidden_states.device, dtype=hidden_states.dtype),
            dt_bias=(
                dt_bias
                if dt_bias is not None
                else torch.zeros(heads, device=hidden_states.device, dtype=hidden_states.dtype)
            ),
            initial_states=initial_states,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
            return_final_states=return_final_states,
            seq_idx=seq_idx,
        )
    finally:
        if prev is None:
            os.environ.pop("HALO_MAMBA2_SSD_KERNEL", None)
        else:
            os.environ["HALO_MAMBA2_SSD_KERNEL"] = prev


def _make_seq_idx(rows: tuple[tuple[int, ...], ...], device: torch.device) -> torch.Tensor:
    return torch.stack(
        [torch.cat([torch.full((length,), idx, device=device, dtype=torch.int32) for idx, length in enumerate(row)]) for row in rows]
    )


def _check_parity(
    device: torch.device,
    *,
    batch: int,
    length: int,
    heads: int,
    head_dim: int,
    groups: int,
    state_size: int,
    chunk_size: int,
    dtype: torch.dtype,
    tol: float,
    seq_idx: torch.Tensor | None = None,
    with_init: bool = False,
    return_final: bool = False,
    dt_softplus: bool = True,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    with_D: bool = True,
    with_bias: bool = True,
    recompute_states: bool | None = None,
) -> None:
    torch.manual_seed(_SEED)
    x0 = torch.randn(batch, length, heads, head_dim, device=device, dtype=dtype)
    dt0 = torch.randn(batch, length, heads, device=device, dtype=dtype) - 2.0
    A0 = -torch.exp(torch.randn(heads, device=device, dtype=torch.float32) * 0.5 - 1.0)
    B0 = torch.randn(batch, length, groups, state_size, device=device, dtype=dtype) * 0.5
    C0 = torch.randn(batch, length, groups, state_size, device=device, dtype=dtype) * 0.5
    D0 = torch.randn(heads, device=device, dtype=dtype) if with_D else None
    bias0 = torch.randn(heads, device=device, dtype=dtype) if with_bias else None
    init0 = torch.randn(batch, heads, head_dim, state_size, device=device, dtype=torch.float32) * 0.2 if with_init else None
    dout = torch.randn(batch, length, heads, head_dim, device=device, dtype=dtype)
    dfinal = torch.randn(batch, heads, head_dim, state_size, device=device, dtype=torch.float32) if return_final else None

    def clone_inputs():
        return (
            x0.clone().requires_grad_(True),
            dt0.clone().requires_grad_(True),
            A0.clone().requires_grad_(True),
            B0.clone().requires_grad_(True),
            C0.clone().requires_grad_(True),
            D0.clone().requires_grad_(True) if with_D else None,
            bias0.clone().requires_grad_(True) if with_bias else None,
            init0.clone().requires_grad_(True) if with_init else None,
        )

    rx, rdt, rA, rB, rC, rD, rbias, rinit = clone_inputs()
    ref_out = _ref_scan(
        rx, rdt, rA, rB, rC, chunk_size, rD, rbias, rinit, dt_softplus, dt_limit, return_final, seq_idx=seq_idx
    )
    if return_final:
        ry, rfin = ref_out
        ((ry.float() * dout.float()).sum() + (rfin.float() * dfinal.float()).sum()).backward()
    else:
        ry = ref_out
        (ry.float() * dout.float()).sum().backward()

    tx, tdt, tA, tB, tC, tD, tbias, tinit = clone_inputs()
    tri_out = mamba2_ssd_chunk_scan(
        tx,
        tdt,
        tA,
        tB,
        tC,
        chunk_size=chunk_size,
        D=tD,
        dt_bias=tbias,
        initial_states=tinit,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
        return_final_states=return_final,
        seq_idx=seq_idx,
        recompute_states=recompute_states,
    )
    if return_final:
        ty, tfin = tri_out
        ((ty.float() * dout.float()).sum() + (tfin.float() * dfinal.float()).sum()).backward()
    else:
        ty = tri_out
        (ty.float() * dout.float()).sum().backward()

    pairs = [
        ("out", ty, ry),
        ("dx", tx.grad, rx.grad),
        ("ddt", tdt.grad, rdt.grad),
        ("dA", tA.grad, rA.grad),
        ("dB", tB.grad, rB.grad),
        ("dC", tC.grad, rC.grad),
    ]
    if with_D:
        pairs.append(("dD", tD.grad, rD.grad))
    if with_bias:
        pairs.append(("ddt_bias", tbias.grad, rbias.grad))
    if with_init:
        pairs.append(("dinitial_states", tinit.grad, rinit.grad))
    if return_final:
        pairs.append(("final_state", tfin, rfin))

    for name, actual, expected in pairs:
        rel = fro_rel_err(actual, expected)
        assert actual.isfinite().all(), f"{name} has non-finite values"
        assert rel <= tol, f"{name} rel L2 {rel:.3e} > {tol:.3e}"


def test_seq_idx_isolation_has_crossing_control(device: torch.device) -> None:
    lengths = (1000, 300, 129, 71, 7, 1)
    seq_idx = _make_seq_idx((lengths,), device)
    torch.manual_seed(_SEED)
    x = torch.randn(1, sum(lengths), 32, 64, device=device, dtype=torch.bfloat16)
    dt = torch.randn(1, sum(lengths), 32, device=device, dtype=torch.bfloat16)
    A = -0.05 * torch.ones(32, device=device, dtype=torch.float32)
    B = torch.randn(1, sum(lengths), 4, 128, device=device, dtype=torch.bfloat16)
    C = torch.randn(1, sum(lengths), 4, 128, device=device, dtype=torch.bfloat16)
    D = torch.ones(32, device=device, dtype=torch.bfloat16)
    bias = torch.zeros(32, device=device, dtype=torch.bfloat16)

    with torch.no_grad():
        isolated = mamba2_ssd_chunk_scan(x, dt, A, B, C, 128, D, bias, None, True, (0.0, float("inf")), False, seq_idx)
        whole = mamba2_ssd_chunk_scan(x, dt, A, B, C, 128, D, bias, None, True, (0.0, float("inf")), False, None)
        alone = []
        pos = 0
        for length in lengths:
            alone.append(
                mamba2_ssd_chunk_scan(
                    x[:, pos : pos + length],
                    dt[:, pos : pos + length],
                    A,
                    B[:, pos : pos + length],
                    C[:, pos : pos + length],
                    128,
                    D,
                    bias,
                    None,
                    True,
                    (0.0, float("inf")),
                    False,
                    None,
                )
            )
            pos += length
        alone_cat = torch.cat(alone, dim=1)

    iso_err = fro_rel_err(isolated, alone_cat)
    cross_err = fro_rel_err(whole, alone_cat)
    log(f"  seq_idx skew isolation: isolated={iso_err:.2e}, whole_row_control={cross_err:.2e}")
    assert iso_err <= 1e-3, f"isolated err {iso_err:.3e}"
    assert cross_err >= _CROSSED_REL, f"whole-row control moved only {cross_err:.3e}"


def test_recompute_states_memory_and_exact_grads(device: torch.device) -> None:
    torch.manual_seed(_SEED)
    B, L, H, P, G, N, Q = 2, 8192, 64, 64, 8, 128, 128
    seq_idx = _make_seq_idx(((4096, 4096), (2000, 3000, 3192)), device)
    x0 = torch.randn(B, L, H, P, device=device, dtype=torch.bfloat16)
    dt0 = torch.randn(B, L, H, device=device, dtype=torch.bfloat16) - 2.0
    A0 = -torch.exp(torch.randn(H, device=device, dtype=torch.float32) * 0.5 - 1.0)
    B0 = torch.randn(B, L, G, N, device=device, dtype=torch.bfloat16) * 0.5
    C0 = torch.randn(B, L, G, N, device=device, dtype=torch.bfloat16) * 0.5
    D0 = torch.ones(H, device=device, dtype=torch.bfloat16)
    bias0 = torch.ones(H, device=device, dtype=torch.bfloat16)
    dout = torch.randn(B, L, H, P, device=device, dtype=torch.bfloat16)

    def run_mode(recompute: bool):
        xs = [t.clone().requires_grad_(True) for t in (x0, dt0, A0, B0, C0, D0, bias0)]
        torch.cuda.synchronize()
        mem_before = torch.cuda.memory_allocated(device)
        y = mamba2_ssd_chunk_scan(
            xs[0], xs[1], xs[2], xs[3], xs[4], Q, xs[5], xs[6], None, True, (0.0, float("inf")), False, seq_idx,
            recompute_states=recompute,
        )
        torch.cuda.synchronize()
        saved_bytes = torch.cuda.memory_allocated(device) - mem_before
        y.backward(dout)
        return y.detach(), [t.grad.clone() for t in xs], saved_bytes

    # Warm up both paths before measuring saved bytes.
    run_mode(False)
    run_mode(True)
    y_save, grads_save, bytes_save = run_mode(False)
    y_recomp, grads_recomp, bytes_recomp = run_mode(True)

    saved_mib = (bytes_save - bytes_recomp) / 2**20
    log(f"  recompute_states saved {saved_mib:.1f} MiB of forward activations at B={B}, L={L}")
    assert saved_mib >= 100.0, f"expected >=100 MiB saved by recompute_states, got {saved_mib:.1f} MiB"
    assert torch.equal(y_save, y_recomp)
    for idx, (gs, gr) in enumerate(zip(grads_save, grads_recomp, strict=True)):
        rel = fro_rel_err(gr, gs)
        assert rel <= 1e-5, f"recompute_states grad[{idx}] drifted by {rel:.3e}"


def test_gc_checkpoint_avoids_double_state_recompute(device: torch.device) -> None:
    """Auto recompute_states saves states & cb_ls inside GC recompute (2x calls, not 3x) for both reentrant modes
    while still recomputing on un-checkpointed large-batch layers (>= 40960 tokens)."""
    torch.manual_seed(_SEED)
    B, L, H, P, G, N, Q = 12, 4096, 64, 64, 8, 128, 128
    x0 = torch.randn(B, L, H, P, device=device, dtype=torch.bfloat16)
    dt0 = torch.randn(B, L, H, device=device, dtype=torch.bfloat16) - 2.0
    A0 = -torch.exp(torch.randn(H, device=device, dtype=torch.float32) * 0.5 - 1.0)
    B0 = torch.randn(B, L, G, N, device=device, dtype=torch.bfloat16) * 0.5
    C0 = torch.randn(B, L, G, N, device=device, dtype=torch.bfloat16) * 0.5
    D0 = torch.ones(H, device=device, dtype=torch.bfloat16)
    bias0 = torch.ones(H, device=device, dtype=torch.bfloat16)
    dout = torch.randn(B, L, H, P, device=device, dtype=torch.bfloat16)

    def run_counted(use_reentrant: bool | None):
        xs = [t.clone().requires_grad_(True) for t in (x0, dt0, A0, B0, C0, D0, bias0)]
        counts = {"fwd_state": 0, "cb_ls": 0}
        orig_fwd_state = mamba2_ssd._run_fwd_pass_state
        orig_cb_ls = mamba2_ssd._chunk_cb_ls_kernel

        def counted_fwd_state(*args, **kwargs):
            counts["fwd_state"] += 1
            return orig_fwd_state(*args, **kwargs)

        class _CountedCB:
            def __getitem__(self, grid):
                launcher = orig_cb_ls[grid]

                def _call(*args, **kwargs):
                    counts["cb_ls"] += 1
                    return launcher(*args, **kwargs)

                return _call

        def fn(x, dt, A, Bm, Cm, D, bias):
            return mamba2_ssd_chunk_scan(x, dt, A, Bm, Cm, Q, D, bias, None, True, (0.0, float("inf")), False, None)

        mamba2_ssd._run_fwd_pass_state = counted_fwd_state
        mamba2_ssd._chunk_cb_ls_kernel = _CountedCB()
        try:
            torch.cuda.synchronize()
            mem_before = torch.cuda.memory_allocated(device)
            y = fn(*xs) if use_reentrant is None else checkpoint(fn, *xs, use_reentrant=use_reentrant)
            torch.cuda.synchronize()
            saved_bytes = torch.cuda.memory_allocated(device) - mem_before
            y.backward(dout)
        finally:
            mamba2_ssd._run_fwd_pass_state = orig_fwd_state
            mamba2_ssd._chunk_cb_ls_kernel = orig_cb_ls
        return y.detach(), [t.grad.clone() for t in xs], counts, saved_bytes

    y_plain, grads_plain, counts_plain, bytes_plain = run_counted(None)
    assert counts_plain["fwd_state"] == 2, f"un-checkpointed 49k should recompute states (2x): {counts_plain}"
    assert counts_plain["cb_ls"] == 2, f"un-checkpointed 49k should recompute cb_ls (2x): {counts_plain}"
    for ur in (True, False):
        y_gc, grads_gc, counts_gc, _ = run_counted(ur)
        log(f"  GC use_reentrant={ur} at 12x4096: counts={counts_gc}")
        assert counts_gc["fwd_state"] == 2, f"GC use_reentrant={ur} ran fwd_state {counts_gc['fwd_state']}x (expected 2)"
        assert counts_gc["cb_ls"] == 2, f"GC use_reentrant={ur} ran cb_ls {counts_gc['cb_ls']}x (expected 2)"
        assert torch.equal(y_gc, y_plain)
        for idx, (gp, gg) in enumerate(zip(grads_plain, grads_gc, strict=True)):
            rel = fro_rel_err(gg, gp)
            assert rel <= 1e-5, f"GC use_reentrant={ur} grad[{idx}] drifted by {rel:.3e}"
    # Verify un-checkpointed auto recompute actually saved >= 300 MiB vs recompute_states=False.
    xs = [t.clone().requires_grad_(True) for t in (x0, dt0, A0, B0, C0, D0, bias0)]
    torch.cuda.synchronize()
    mem_before = torch.cuda.memory_allocated(device)
    y_norec = mamba2_ssd_chunk_scan(
        xs[0], xs[1], xs[2], xs[3], xs[4], Q, xs[5], xs[6], None, True, (0.0, float("inf")), False, None,
        recompute_states=False,
    )
    torch.cuda.synchronize()
    bytes_norec = torch.cuda.memory_allocated(device) - mem_before
    y_norec.backward(dout)
    saved_mib = (bytes_norec - bytes_plain) / 2**20
    log(f"  un-checkpointed 12x4096 auto recompute saved {saved_mib:.1f} MiB")
    assert saved_mib >= 300.0, f"expected >=300 MiB saved on un-checkpointed 49k layer, got {saved_mib:.1f} MiB"


def test_memory_savings_vs_reference(device: torch.device) -> None:
    torch.manual_seed(_SEED)
    B, L, H, P, G, N, Q = 1, 8192, 64, 64, 8, 128, 128
    x = torch.randn(B, L, H, P, device=device, dtype=torch.bfloat16, requires_grad=True)
    dt = (torch.randn(B, L, H, device=device, dtype=torch.bfloat16) - 2.0).detach().requires_grad_(True)
    A = -torch.ones(H, device=device, dtype=torch.float32, requires_grad=True)
    Bm = (torch.randn(B, L, G, N, device=device, dtype=torch.bfloat16) * 0.5).detach().requires_grad_(True)
    Cm = (torch.randn(B, L, G, N, device=device, dtype=torch.bfloat16) * 0.5).detach().requires_grad_(True)
    D = torch.ones(H, device=device, dtype=torch.bfloat16, requires_grad=True)
    bias = torch.ones(H, device=device, dtype=torch.bfloat16, requires_grad=True)
    dout = torch.randn(B, L, H, P, device=device, dtype=torch.bfloat16)

    # Warm up before measuring peak allocated memory.
    y = mamba2_ssd_chunk_scan(x, dt, A, Bm, Cm, Q, D, bias, None, True, (0.0, float("inf")), False, None)
    y.backward(dout)
    for t in (x, dt, A, Bm, Cm, D, bias):
        t.grad = None
    torch.cuda.synchronize()

    base = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    y = mamba2_ssd_chunk_scan(x, dt, A, Bm, Cm, Q, D, bias, None, True, (0.0, float("inf")), False, None)
    y.backward(dout)
    tri_peak = torch.cuda.max_memory_allocated(device) - base

    for t in (x, dt, A, Bm, Cm, D, bias):
        t.grad = None
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    y_ref = _ref_scan(x, dt, A, Bm, Cm, Q, D, bias, None, True, (0.0, float("inf")), False, None)
    y_ref.backward(dout.float())
    ref_peak = torch.cuda.max_memory_allocated(device) - base

    ratio = ref_peak / max(tri_peak, 1)
    log(f"  L={L} peak scan memory: triton={tri_peak / 2**20:.1f} MiB, ref={ref_peak / 2**20:.1f} MiB ({ratio:.1f}x)")
    assert ratio >= 4.0, f"expected >=4x memory reduction, got {ratio:.2f}x"


@gpu_test_main(exact_world_size=1, prefix="mamba2_ssd")
def run(ctx):
    device = ctx.device
    checks: dict[str, bool] = {}
    record_check(
        checks,
        "fp32_lightning_1024",
        functools.partial(
            _check_parity,
            device,
            batch=1,
            length=1024,
            heads=64,
            head_dim=64,
            groups=8,
            state_size=128,
            chunk_size=128,
            dtype=torch.float32,
            tol=_FP32_REL,
        ),
    )
    record_check(
        checks,
        "fp32_nonmult_init_final",
        functools.partial(
            _check_parity,
            device,
            batch=2,
            length=300,
            heads=16,
            head_dim=64,
            groups=4,
            state_size=128,
            chunk_size=128,
            dtype=torch.float32,
            tol=_FP32_REL,
            with_init=True,
            return_final=True,
        ),
    )
    record_check(
        checks,
        "fp32_tiny_q8",
        functools.partial(
            _check_parity,
            device,
            batch=2,
            length=37,
            heads=8,
            head_dim=8,
            groups=2,
            state_size=8,
            chunk_size=8,
            dtype=torch.float32,
            tol=_FP32_REL,
            with_init=True,
            return_final=True,
        ),
    )
    record_check(
        checks,
        "fp32_seq_idx_skewed",
        functools.partial(
            _check_parity,
            device,
            batch=1,
            length=1508,
            heads=32,
            head_dim=64,
            groups=4,
            state_size=128,
            chunk_size=128,
            dtype=torch.float32,
            tol=_FP32_REL,
            seq_idx=_make_seq_idx(((1000, 300, 129, 71, 7, 1),), device),
        ),
    )
    record_check(
        checks,
        "fp32_seq_idx_multirow",
        functools.partial(
            _check_parity,
            device,
            batch=3,
            length=300,
            heads=16,
            head_dim=64,
            groups=4,
            state_size=128,
            chunk_size=128,
            dtype=torch.float32,
            tol=_FP32_REL,
            seq_idx=_make_seq_idx(((130, 170), (300,), (50, 50, 200)), device),
        ),
    )
    record_check(
        checks,
        "fp32_clamp_optional_none",
        functools.partial(
            _check_parity,
            device,
            batch=1,
            length=260,
            heads=16,
            head_dim=64,
            groups=4,
            state_size=128,
            chunk_size=128,
            dtype=torch.float32,
            tol=_FP32_REL,
            dt_limit=(0.05, 0.5),
            with_D=False,
            with_bias=False,
        ),
    )
    record_check(
        checks,
        "fp32_no_softplus",
        functools.partial(
            _check_parity,
            device,
            batch=1,
            length=260,
            heads=16,
            head_dim=64,
            groups=4,
            state_size=128,
            chunk_size=128,
            dtype=torch.float32,
            tol=_FP32_REL,
            dt_softplus=False,
            dt_limit=(0.0, 2.0),
        ),
    )
    record_check(
        checks,
        "bf16_lightning_4096",
        functools.partial(
            _check_parity,
            device,
            batch=1,
            length=4096,
            heads=64,
            head_dim=64,
            groups=8,
            state_size=128,
            chunk_size=128,
            dtype=torch.bfloat16,
            tol=_BF16_REL,
        ),
    )
    record_check(
        checks,
        "bf16_seq_idx_skewed",
        functools.partial(
            _check_parity,
            device,
            batch=1,
            length=1508,
            heads=64,
            head_dim=64,
            groups=8,
            state_size=128,
            chunk_size=128,
            dtype=torch.bfloat16,
            tol=_BF16_REL,
            seq_idx=_make_seq_idx(((1000, 300, 129, 71, 7, 1),), device),
        ),
    )
    record_check(
        checks,
        "bf16_large_state_n160",
        functools.partial(
            _check_parity,
            device,
            batch=2,
            length=300,
            heads=16,
            head_dim=64,
            groups=4,
            state_size=160,
            chunk_size=128,
            dtype=torch.bfloat16,
            tol=_BF16_REL,
        ),
    )
    record_check(
        checks,
        "fp32_two_stage_8192_seq_init_final",
        functools.partial(
            _check_parity,
            device,
            batch=1,
            length=8192,
            heads=16,
            head_dim=64,
            groups=4,
            state_size=128,
            chunk_size=128,
            dtype=torch.float32,
            tol=_FP32_REL,
            with_init=True,
            return_final=True,
            recompute_states=True,
        ),
    )
    record_check(
        checks,
        "bf16_two_stage_8192_seq",
        functools.partial(
            _check_parity,
            device,
            batch=1,
            length=8192,
            heads=64,
            head_dim=64,
            groups=8,
            state_size=128,
            chunk_size=128,
            dtype=torch.bfloat16,
            tol=_BF16_REL,
            seq_idx=_make_seq_idx(((3000, 2192, 1500, 1500),), device),
        ),
    )
    record_check(
        checks,
        "recompute_states_memory_and_exact_grads",
        functools.partial(test_recompute_states_memory_and_exact_grads, device),
    )
    record_check(
        checks,
        "gc_checkpoint_avoids_double_state_recompute",
        functools.partial(test_gc_checkpoint_avoids_double_state_recompute, device),
    )
    record_check(
        checks,
        "seq_idx_isolation_control",
        functools.partial(test_seq_idx_isolation_has_crossing_control, device),
    )
    record_check(checks, "memory_savings_vs_reference", functools.partial(test_memory_savings_vs_reference, device))
    return {"checks": checks}


if __name__ == "__main__":
    run()
