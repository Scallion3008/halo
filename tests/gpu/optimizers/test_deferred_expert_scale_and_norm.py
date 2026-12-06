#!/usr/bin/env python
"""GPU parity and latency verification for deferred expert ``1 / dp_size`` scaling in ``AdamWBF16`` and the
multi-tensor Triton squared-L2-norm kernel in ``grad_clipping``."""

from __future__ import annotations

import math
import time

import torch
import torch.nn as nn

from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.parallelism.grad_clipping import local_grad_norm_sq
from tests.common.harness import gpu_test_main, record_check


def _make_mixed_params(device: torch.device, seed: int = 0) -> list[tuple[str, nn.Parameter]]:
    gen = torch.Generator(device=device).manual_seed(seed)
    specs = [
        ("dense.0.weight", (1024, 512), torch.bfloat16),
        ("dense.1.bias", (513,), torch.bfloat16),
        ("router.0.weight", (128, 512), torch.float32),
        ("expert.0.up_proj", (16, 256, 512), torch.bfloat16),
        ("expert.0.down_proj", (16, 512, 256), torch.bfloat16),
        ("expert.1.up_proj", (16, 256, 512), torch.bfloat16),
        ("expert.1.down_proj", (16, 512, 256), torch.bfloat16),
        ("expert.fp32.weight", (8, 64, 64), torch.float32),
    ]
    return [(name, nn.Parameter(torch.randn(shape, generator=gen, device=device, dtype=dtype))) for name, shape, dtype in specs]


def _set_grads(named: list[tuple[str, nn.Parameter]], device: torch.device, seed: int) -> None:
    gen = torch.Generator(device=device).manual_seed(seed)
    for _name, param in named:
        param.grad = (torch.randn(param.shape, generator=gen, device=device, dtype=torch.float32) * 2.5).to(param.dtype)


def verify_deferred_expert_scale_parity(device: torch.device) -> None:
    """Fused CUDA ``AdamWBF16`` with ``defer_param_grad_scale`` matches in-place ``_foreach_mul_(1/8)`` bitwise."""
    for max_grad_norm in (0.5, 0.0):
        ref_named = _make_mixed_params(device, seed=42)
        got_named = _make_mixed_params(device, seed=42)
        ref_opt = AdamWBF16(ref_named, lr=1e-3, weight_decay=0.01)
        got_opt = AdamWBF16(got_named, lr=1e-3, weight_decay=0.01)
        expert_ids = {id(p) for name, p in got_named if name.startswith("expert.")}

        for step in range(3):
            _set_grads(ref_named, device, seed=100 + step)
            _set_grads(got_named, device, seed=100 + step)

            # Reference: in-place _foreach_mul_(1/8) on experts, then clip_coef, then AdamWBF16.step().
            ref_expert_grads = [p.grad for name, p in ref_named if name.startswith("expert.")]
            torch._foreach_mul_(ref_expert_grads, 0.125)
            ref_norms = torch._foreach_norm([p.grad for _, p in ref_named], dtype=torch.float32)
            ref_norm = torch.linalg.vector_norm(torch.stack(ref_norms))
            if max_grad_norm > 0:
                ref_coef = torch.nan_to_num(max_grad_norm / (ref_norm + 1e-6), nan=1.0).clamp(max=1.0)
                ref_opt.defer_grad_scale(ref_coef)
            ref_opt.step()

            # Deferred: no _foreach_mul_; fold (1/8)^2 into expert norm^2; defer 1/8 + clip_coef to AdamWBF16.
            raw_expert_clone = [p.grad.clone() for name, p in got_named if name.startswith("expert.")]
            dense_grads = [p.grad for name, p in got_named if not name.startswith("expert.")]
            expert_grads = [p.grad for name, p in got_named if name.startswith("expert.")]
            got_norm_sq = local_grad_norm_sq(dense_grads, device=device) + local_grad_norm_sq(
                expert_grads, device=device
            ) * (0.125 * 0.125)
            got_norm = got_norm_sq.sqrt()
            got_opt.defer_param_grad_scale(expert_ids, 0.125)
            if max_grad_norm > 0:
                got_coef = torch.nan_to_num(max_grad_norm / (got_norm + 1e-6), nan=1.0).clamp(max=1.0)
                got_opt.defer_grad_scale(got_coef)
            got_opt.step()

            # Verify expert grads untouched and norm/weights/moments match.
            for cur, before in zip(expert_grads, raw_expert_clone, strict=True):
                assert torch.equal(cur, before), "deferred path mutated expert grad"
            rel_norm = abs(float(got_norm) - float(ref_norm)) / max(float(ref_norm), 1e-12)
            assert rel_norm < 1e-5, f"max_grad_norm={max_grad_norm} step={step}: rel_norm={rel_norm:.3e}"
            for (name, p_got), (_, p_ref) in zip(got_named, ref_named, strict=True):
                if max_grad_norm == 0.0:
                    assert torch.equal(p_got.detach(), p_ref.detach()), f"unclipped step {step} {name} weight mismatch"
                    assert torch.equal(got_opt.state[p_got]["exp_avg"], ref_opt.state[p_ref]["exp_avg"]), name
                    assert torch.equal(got_opt.state[p_got]["exp_avg_sq"], ref_opt.state[p_ref]["exp_avg_sq"]), name
                else:
                    torch.testing.assert_close(p_got.detach(), p_ref.detach(), rtol=1e-2, atol=1e-3)
                    torch.testing.assert_close(
                        got_opt.state[p_got]["exp_avg"], ref_opt.state[p_ref]["exp_avg"], rtol=1e-2, atol=1e-4
                    )

            ref_opt.zero_grad()
            got_opt.zero_grad()
    print("PASS: verify_deferred_expert_scale_parity")


def verify_triton_norm_sq_parity(device: torch.device) -> None:
    """Triton ``local_grad_norm_sq`` matches ``torch._foreach_norm`` on mixed dtypes, odd shapes, NaN/Inf and
    non-contiguous views, and is bitwise deterministic."""
    gen = torch.Generator(device=device).manual_seed(77)
    shards = [
        torch.randn(16, 1856, 2688, generator=gen, device=device, dtype=torch.bfloat16),
        torch.randn(4096, 1024, generator=gen, device=device, dtype=torch.bfloat16),
        torch.randn(77777, generator=gen, device=device, dtype=torch.bfloat16),
        torch.randn(1024, 512, generator=gen, device=device, dtype=torch.float32),
        torch.randn(256, 128, generator=gen, device=device, dtype=torch.bfloat16).t(),  # non-contiguous fallback
    ]
    ref = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(shards, dtype=torch.float32))).pow(2)
    got1 = local_grad_norm_sq(shards, device=device)
    got2 = local_grad_norm_sq(shards, device=device)
    assert torch.equal(got1, got2), "local_grad_norm_sq must be bitwise deterministic"
    rel = abs(float(got1) - float(ref)) / float(ref)
    assert rel < 1e-5, f"rel_err={rel:.3e} (got={float(got1)}, ref={float(ref)})"

    # NaN and Inf propagation.
    nan_t = shards[0].clone()
    nan_t[3, 10, 20] = float("nan")
    assert math.isnan(float(local_grad_norm_sq([nan_t], device=device)))
    inf_t = shards[0].clone()
    inf_t[1, 5, 7] = float("inf")
    assert math.isinf(float(local_grad_norm_sq([inf_t], device=device)))
    print(f"PASS: verify_triton_norm_sq_parity (rel_err={rel:.3e})")


def benchmark_nemotron_ep8_end_of_step(device: torch.device) -> None:
    """Benchmark Nemotron-3.5-Lightning EP8 exact grad-sync + grad-clip + AdamWBF16 step latency on B200."""
    # 46 expert tensors [16, 1856, 2688] bf16 (~7.34 GB) + 200 FSDP dense shards (~0.9 GB)
    expert_params = [
        (f"layers.{i}.moe.{'up' if j == 0 else 'down'}_proj", nn.Parameter(torch.randn(16, 1856, 2688, device=device, dtype=torch.bfloat16)))
        for i in range(23)
        for j in range(2)
    ]
    dense_params = [
        (f"layers.{i}.dense.{j}", nn.Parameter(torch.randn(1024, 2304, device=device, dtype=torch.bfloat16)))
        for i in range(50)
        for j in range(4)
    ]
    all_named = dense_params + expert_params
    expert_ids = {id(p) for _, p in expert_params}
    opt = AdamWBF16(all_named, lr=1e-5, weight_decay=0.01)
    for _, p in all_named:
        p.grad = torch.randn_like(p)
    expert_grads = [p.grad for _, p in expert_params]
    dense_grads = [p.grad for _, p in dense_params]
    all_grads = dense_grads + expert_grads

    # Warmup both paths (compiles Triton kernels & initializes optimizer moments).
    for _ in range(3):
        torch._foreach_mul_(expert_grads, 0.125)
        _ = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(all_grads, dtype=torch.float32))).pow(2)
        _ = local_grad_norm_sq(expert_grads, device=device)
        _ = local_grad_norm_sq(dense_grads, device=device)
        opt.defer_grad_scale(torch.tensor(0.5, device=device))
        opt.step()
        opt.defer_param_grad_scale(expert_ids, 0.125)
        opt.defer_grad_scale(torch.tensor(0.5, device=device))
        opt.step()
    torch.cuda.synchronize()

    def _time_ms(fn, iters: int = 10) -> float:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / iters

    def _time_interleaved_ms(fn_a, fn_b, iters: int = 8) -> tuple[float, float]:
        times_a, times_b = [], []
        for _ in range(iters):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn_a()
            e.record()
            torch.cuda.synchronize()
            times_a.append(s.elapsed_time(e))

            s2 = torch.cuda.Event(enable_timing=True)
            e2 = torch.cuda.Event(enable_timing=True)
            s2.record()
            fn_b()
            e2.record()
            torch.cuda.synchronize()
            times_b.append(s2.elapsed_time(e2))
        times_a.sort()
        times_b.sort()
        return times_a[len(times_a) // 2], times_b[len(times_b) // 2]

    t_foreach_mul = _time_ms(lambda: torch._foreach_mul_(expert_grads, 0.125))
    t_foreach_norm, t_triton_norm = _time_interleaved_ms(
        lambda: (
            torch.linalg.vector_norm(torch.stack(torch._foreach_norm(expert_grads, dtype=torch.float32))).pow(2),
            torch.linalg.vector_norm(torch.stack(torch._foreach_norm(dense_grads, dtype=torch.float32))).pow(2),
        ),
        lambda: (
            local_grad_norm_sq(expert_grads, device=device),
            local_grad_norm_sq(dense_grads, device=device),
        ),
    )
    coef_const = torch.tensor(0.5, device=device)

    def _adamw_1launch():
        opt.defer_grad_scale(coef_const)
        opt.step()

    def _adamw_2launch():
        opt.defer_param_grad_scale(expert_ids, 0.125)
        opt.defer_grad_scale(coef_const)
        opt.step()

    t_adamw_1, t_adamw_2 = _time_interleaved_ms(_adamw_1launch, _adamw_2launch)

    def _baseline_step():
        torch._foreach_mul_(expert_grads, 0.125)
        e_sq = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(expert_grads, dtype=torch.float32))).pow(2)
        d_sq = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(dense_grads, dtype=torch.float32))).pow(2)
        coef = torch.nan_to_num(1.0 / ((e_sq + d_sq).sqrt() + 1e-6), nan=1.0).clamp(max=1.0)
        opt.defer_grad_scale(coef)
        opt.step()

    def _optimized_step():
        e_sq = local_grad_norm_sq(expert_grads, device=device) * (0.125 * 0.125)
        d_sq = local_grad_norm_sq(dense_grads, device=device)
        coef = torch.nan_to_num(1.0 / ((e_sq + d_sq).sqrt() + 1e-6), nan=1.0).clamp(max=1.0)
        opt.defer_param_grad_scale(expert_ids, 0.125)
        opt.defer_grad_scale(coef)
        opt.step()

    t_base_full, t_opt_full = _time_interleaved_ms(_baseline_step, _optimized_step)
    print(f"BENCH _foreach_mul_(expert 7.34GB) : {t_foreach_mul:.3f} ms")
    print(f"BENCH _foreach_norm(all 8.2GB)     : {t_foreach_norm:.3f} ms")
    print(f"BENCH triton_norm_sq(all 8.2GB)    : {t_triton_norm:.3f} ms  (speedup={t_foreach_norm / t_triton_norm:.2f}x, saved={t_foreach_norm - t_triton_norm:.3f} ms)")
    print(f"BENCH adamw_1launch vs 2launch     : {t_adamw_1:.3f} ms vs {t_adamw_2:.3f} ms (delta={t_adamw_2 - t_adamw_1:+.3f} ms)")
    print(f"BENCH baseline (mul+norm+adamw)    : {t_base_full:.3f} ms")
    print(f"BENCH optimized (defer+tnorm+adamw): {t_opt_full:.3f} ms  (saved={t_base_full - t_opt_full:.3f} ms/step)")

    # Quick CPU microbenchmark of model.train() on a 52-layer module tree (mimicking Nemotron-H ~1000 submodules).
    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.norms = nn.ModuleList([nn.LayerNorm(4) for _ in range(4)])
            self.projs = nn.ModuleList([nn.Linear(4, 4) for _ in range(12)])

    tree = nn.ModuleList([_Block() for _ in range(52)])
    t0 = time.perf_counter()
    for _ in range(200):
        tree.train()
    dt_ms = (time.perf_counter() - t0) * 1000 / 200
    print(f"BENCH 52-layer ~900-submodule model.train(): {dt_ms:.3f} ms/call")


@gpu_test_main(exact_world_size=1)
def run() -> dict:
    device = torch.device("cuda", 0)
    print(f"GPU: {torch.cuda.get_device_name(device)}")
    checks: dict[str, dict] = {}
    record_check(checks, "deferred_expert_scale_parity", lambda: verify_deferred_expert_scale_parity(device))
    record_check(checks, "triton_norm_sq_parity", lambda: verify_triton_norm_sq_parity(device))
    record_check(checks, "benchmark_nemotron_ep8_end_of_step", lambda: benchmark_nemotron_ep8_end_of_step(device))
    return {"checks": checks}


if __name__ == "__main__":
    run()
