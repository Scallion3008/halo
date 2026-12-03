#!/usr/bin/env python
"""CUDA numerical parity and Gemma 4 / partial RoPE microbenchmarks for Halo's fused Triton RoPE
(``halo/kernels/rotary.py``)."""

from __future__ import annotations

import torch
from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb as gemma4_rope
from transformers.models.laguna.modeling_laguna import apply_rotary_pos_emb as laguna_rope

from halo.kernels.rotary import (
    eager_apply_rotary_pos_emb,
    eager_apply_rotary_pos_emb_single,
    fused_apply_rotary_pos_emb,
    fused_apply_rotary_pos_emb_single,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err
from tests.common.rank_log import log

SEED = 42
TOL_FP32 = 2e-5
TOL_BF16 = 3e-2
BENCH_WARMUP = 10
BENCH_ITERS = 30
BENCH_SEQS = (1024, 4096, 16384)


def _tol(dtype: torch.dtype) -> float:
    return TOL_FP32 if dtype == torch.float32 else TOL_BF16


def _assert_close(label: str, actual: torch.Tensor, expected: torch.Tensor, tol: float) -> float:
    err = max_abs_rel_err(actual, expected)
    assert err < tol, f"{label}: max_abs_rel_err={err:.2e} exceeds {tol:.2e}"
    return err


def _make_rope_tables(
    b: int, s: int, rot_dim: int, device: torch.device, dtype: torch.dtype, *, asymmetric: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    if asymmetric:
        cos = torch.randn(b, s, rot_dim, device=device, dtype=torch.float32).to(dtype)
        sin = torch.randn(b, s, rot_dim, device=device, dtype=torch.float32).to(dtype)
        return cos, sin
    angles = torch.rand(b, s, rot_dim // 2, device=device, dtype=torch.float32) * 6.2831853
    return torch.cat((angles.cos(), angles.cos()), dim=-1).to(dtype), torch.cat(
        (angles.sin(), angles.sin()), dim=-1
    ).to(dtype)


def _check_rope_parity(device: torch.device) -> None:
    torch.manual_seed(SEED)

    # 1. Single-tensor RoPE against real Gemma 4 `apply_rotary_pos_emb` (sliding D=256 and global D=512, unsqueeze_dim=2,
    #    including transposed backward gradient matching Gemma4TextAttention's `.transpose(1, 2)`).
    for b, s, h, d, ud, dtype, transposed_grad in (
        (1, 4096, 16, 256, 2, torch.bfloat16, True),
        (1, 4096, 8, 256, 2, torch.bfloat16, True),
        (1, 4096, 16, 512, 2, torch.bfloat16, True),
        (1, 4096, 2, 512, 2, torch.bfloat16, True),
        (2, 512, 16, 256, 2, torch.float32, True),
        (2, 512, 16, 512, 1, torch.bfloat16, False),
    ):
        shape = (b, h, s, d) if ud == 1 else (b, s, h, d)
        x_base = torch.randn(shape, device=device, dtype=dtype)
        cos, sin = _make_rope_tables(b, s, d, device, dtype)
        if transposed_grad and ud == 2:
            grad = torch.randn((b, h, s, d), device=device, dtype=dtype).transpose(1, 2)
        else:
            grad = torch.randn(shape, device=device, dtype=dtype)

        x_ref = x_base.clone().requires_grad_(True)
        y_ref = gemma4_rope(x_ref, cos, sin, unsqueeze_dim=ud)
        y_ref.backward(grad)

        x_got = x_base.clone().requires_grad_(True)
        y_got = fused_apply_rotary_pos_emb_single(x_got, cos, sin, unsqueeze_dim=ud)
        y_got.backward(grad)

        tol = _tol(dtype)
        e_fwd = _assert_close(f"gemma4 rope fwd {shape} ud={ud}", y_got, y_ref, tol)
        e_bwd = _assert_close(f"gemma4 rope bwd {shape} ud={ud}", x_got.grad, x_ref.grad, tol)
        log(f"  gemma4 rope {shape} ud={ud} {dtype}: fwd={e_fwd:.1e} dx={e_bwd:.1e}")

    # 2. Two-tensor full and partial RoPE (GQA, BHSD + BSHD, cos batch broadcast, asymmetric cos/sin, real Laguna RoPE).
    pair_cases = [
        (2, 1024, 16, 8, 256, 256, 1, torch.bfloat16, False, False),
        (2, 1024, 16, 8, 256, 128, 1, torch.bfloat16, False, False),
        (1, 2048, 16, 2, 512, 128, 1, torch.bfloat16, False, False),
        (1, 2048, 16, 2, 512, 256, 2, torch.bfloat16, False, False),
        (2, 512, 16, 4, 128, 64, 1, torch.float32, True, False),
        (2, 256, 8, 4, 128, 64, 1, torch.float32, False, True),
    ]
    for b, s, hq, hk, d, rot_dim, ud, dtype, bcast_cos, asym in pair_cases:
        q_shape = (b, hq, s, d) if ud == 1 else (b, s, hq, d)
        k_shape = (b, hk, s, d) if ud == 1 else (b, s, hk, d)
        q_base = torch.randn(q_shape, device=device, dtype=dtype)
        k_base = torch.randn(k_shape, device=device, dtype=dtype)
        cos, sin = _make_rope_tables(1 if bcast_cos else b, s, rot_dim, device, dtype, asymmetric=asym)
        gq, gk = torch.randn_like(q_base), torch.randn_like(k_base)

        q_ref, k_ref = q_base.clone().requires_grad_(True), k_base.clone().requires_grad_(True)
        rq, rk = eager_apply_rotary_pos_emb(q_ref, k_ref, cos, sin, unsqueeze_dim=ud)
        torch.autograd.backward((rq, rk), (gq, gk))

        q_got, k_got = q_base.clone().requires_grad_(True), k_base.clone().requires_grad_(True)
        fq, fk = fused_apply_rotary_pos_emb(q_got, k_got, cos, sin, unsqueeze_dim=ud)
        torch.autograd.backward((fq, fk), (gq, gk))

        tol = _tol(dtype)
        eq = _assert_close(f"pair rope q {q_shape} rot={rot_dim}", fq, rq, tol)
        ek = _assert_close(f"pair rope k {k_shape} rot={rot_dim}", fk, rk, tol)
        edq = _assert_close(f"pair rope dq {q_shape} rot={rot_dim}", q_got.grad, q_ref.grad, tol)
        edk = _assert_close(f"pair rope dk {k_shape} rot={rot_dim}", k_got.grad, k_ref.grad, tol)
        if rot_dim < d:
            assert torch.equal(fq[..., rot_dim:], q_base[..., rot_dim:]), "q pass-through tail altered"
            assert torch.equal(fk[..., rot_dim:], k_base[..., rot_dim:]), "k pass-through tail altered"
        log(f"  pair rope D={d} rot={rot_dim} ud={ud} {dtype}: q={eq:.1e} k={ek:.1e} dq={edq:.1e} dk={edk:.1e}")

    # 3. Real Laguna partial & full RoPE parity.
    for rot_dim in (128, 64):
        q_base = torch.randn(2, 8, 256, 128, device=device, dtype=torch.bfloat16)
        k_base = torch.randn(2, 2, 256, 128, device=device, dtype=torch.bfloat16)
        cos, sin = _make_rope_tables(2, 256, rot_dim, device, torch.bfloat16)
        gq, gk = torch.randn_like(q_base), torch.randn_like(k_base)

        q1, k1 = q_base.clone().requires_grad_(True), k_base.clone().requires_grad_(True)
        rq, rk = laguna_rope(q1, k1, cos, sin)
        torch.autograd.backward((rq, rk), (gq, gk))

        q2, k2 = q_base.clone().requires_grad_(True), k_base.clone().requires_grad_(True)
        fq, fk = fused_apply_rotary_pos_emb(q2, k2, cos, sin)
        torch.autograd.backward((fq, fk), (gq, gk))

        _assert_close(f"laguna rope rot={rot_dim} q", fq, rq, TOL_BF16)
        _assert_close(f"laguna rope rot={rot_dim} k", fk, rk, TOL_BF16)
        _assert_close(f"laguna rope rot={rot_dim} dq", q2.grad, q1.grad, TOL_BF16)
        _assert_close(f"laguna rope rot={rot_dim} dk", k2.grad, k1.grad, TOL_BF16)

    # 4. Single-input grad only (k frozen) and single-tensor partial RoPE.
    q_base = torch.randn(1, 8, 256, 256, device=device, dtype=torch.bfloat16)
    k_base = torch.randn(1, 2, 256, 256, device=device, dtype=torch.bfloat16)
    cos, sin = _make_rope_tables(1, 256, 128, device, torch.bfloat16)
    gq = torch.randn_like(q_base)
    q1 = q_base.clone().requires_grad_(True)
    q2 = q_base.clone().requires_grad_(True)
    rq, _ = eager_apply_rotary_pos_emb(q1, k_base, cos, sin)
    fq, _ = fused_apply_rotary_pos_emb(q2, k_base, cos, sin)
    rq.backward(gq)
    fq.backward(gq)
    _assert_close("k-frozen dq", q2.grad, q1.grad, TOL_BF16)

    x1, x2 = q_base.clone().requires_grad_(True), q_base.clone().requires_grad_(True)
    y1 = eager_apply_rotary_pos_emb_single(x1, cos, sin)
    y2 = fused_apply_rotary_pos_emb_single(x2, cos, sin)
    y1.backward(gq)
    y2.backward(gq)
    _assert_close("single partial fwd", y2, y1, TOL_BF16)
    _assert_close("single partial dx", x2.grad, x1.grad, TOL_BF16)


def _time_ms(fn) -> float:
    for _ in range(BENCH_WARMUP):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(BENCH_ITERS):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / BENCH_ITERS


def _benchmark_gemma4_shapes(device: torch.device) -> None:
    log("\n--- Gemma 4 & Partial RoPE microbenchmark (bf16, fwd+bwd ms) ---")
    for seq in BENCH_SEQS:
        for label, h, d in (
            (f"gemma4_sliding_q({seq}x16x256)", 16, 256),
            (f"gemma4_global_q({seq}x16x512)", 16, 512),
        ):
            x = torch.randn((1, seq, h, d), device=device, dtype=torch.bfloat16)
            cos, sin = _make_rope_tables(1, seq, d, device, torch.bfloat16)
            g = torch.randn((1, h, seq, d), device=device, dtype=torch.bfloat16).transpose(1, 2)

            def _run_single(fn):
                xi = x.detach().requires_grad_(True)
                fn(xi, cos, sin, unsqueeze_dim=2).backward(g)

            ref_t = _time_ms(lambda: _run_single(gemma4_rope))
            fus_t = _time_ms(lambda: _run_single(fused_apply_rotary_pos_emb_single))
            log(f"  {label:34s} | fwd+bwd {ref_t:.3f}->{fus_t:.3f} ms ({ref_t / fus_t:.2f}x)")

        for label, hq, hk, d, rot_dim in (
            (f"partial_qk({seq},16/8,D=256,r=128)", 16, 8, 256, 128),
            (f"partial_qk({seq},16/2,D=512,r=128)", 16, 2, 512, 128),
        ):
            q = torch.randn((1, hq, seq, d), device=device, dtype=torch.bfloat16)
            k = torch.randn((1, hk, seq, d), device=device, dtype=torch.bfloat16)
            cos, sin = _make_rope_tables(1, seq, rot_dim, device, torch.bfloat16)
            gq, gk = torch.randn_like(q), torch.randn_like(k)

            def _run_qk(fn):
                qi = q.detach().requires_grad_(True)
                ki = k.detach().requires_grad_(True)
                oq, ok = fn(qi, ki, cos, sin, unsqueeze_dim=1)
                torch.autograd.backward((oq, ok), (gq, gk))

            ref_t = _time_ms(lambda: _run_qk(eager_apply_rotary_pos_emb))
            fus_t = _time_ms(lambda: _run_qk(fused_apply_rotary_pos_emb))
            log(f"  {label:34s} | fwd+bwd {ref_t:.3f}->{fus_t:.3f} ms ({ref_t / fus_t:.2f}x)")


@gpu_test_main(min_world_size=1, prefix="test_fused_rms_norm_and_rotary")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    torch.cuda.set_device(ctx.device)

    log("\n--- Fused RoPE parity ---")
    record_check(checks, "rope_parity", lambda: _check_rope_parity(ctx.device))
    _benchmark_gemma4_shapes(ctx.device)
    return {"checks": checks}


if __name__ == "__main__":
    run()
