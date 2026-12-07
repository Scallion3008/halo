#!/usr/bin/env python
"""``local_grad_norm_sq`` on CUDA over one gpt-oss-20b ep2 rank's gradient shards, where each large shard takes its own
reduction and the rest one ``_foreach_norm``: its value against a float64 sum and against the value with every shard
through ``_foreach_norm``, and no fp32 copy of a shard. The two paths' GPU time and how far apart their values land
(bitwise, in ulps of the squared norm) are reported as metrics.
"""

import torch

from halo.trainers.parallelism.grad_clipping import PER_TENSOR_NORM_MIN_NUMEL, local_grad_norm_sq
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

HIDDEN = 2880
SEEDS = (0, 1, 2)
# An fp32 sum of ~10G squares, in any order, against a float64 sum or another order. A dropped or doubled shard, or an
# accumulation in bf16, lands orders of magnitude past it.
RTOL = 1e-5
# Above the 0-dim outputs and launch partials; an fp32 copy of the smallest shard past the cutoff is 64 MiB.
PEAK_SLACK_BYTES = 16 << 20


def _rank_grad_shapes() -> list[tuple[int, ...]]:
    """Plain expert banks of 16 of the 32 experts, FSDP2 shards of the rest split on dim 0 over two ranks."""
    shapes: list[tuple[int, ...]] = []
    for _ in range(24):
        shapes += [(16, HIDDEN, 2 * HIDDEN), (16, HIDDEN, HIDDEN), (16, 2 * HIDDEN), (16, HIDDEN)]
        shapes += [(2048, HIDDEN), (2048,), (256, HIDDEN), (256,), (256, HIDDEN), (256,), (1440, 4096), (1440,)]
        shapes += [(32,), (1440,), (1440,), (16, HIDDEN), (16,)]
    return shapes + [(100544, HIDDEN), (100544, HIDDEN), (1440,)]


def _shards(seed: int) -> list[torch.Tensor]:
    """bf16 gradients whose scales spread over five decades, as layers' gradients do; the ``(16, 2880)`` router and
    expert-bias shards in fp32, so the ``_foreach_norm`` list mixes dtypes."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    shards = []
    for shape in _rank_grad_shapes():
        dtype = torch.float32 if shape == (16, HIDDEN) else torch.bfloat16
        shard = torch.empty(shape, device="cuda", dtype=dtype).normal_(generator=gen)
        shards.append(shard.mul_(10 ** (5 * torch.rand((), device="cuda", generator=gen).item() - 4)))
    return shards


def _foreach_norm_sq(shards: list[torch.Tensor]) -> torch.Tensor:
    """Every shard through ``_foreach_norm``: the squared norm the split is held to."""
    return torch.linalg.vector_norm(torch.stack(torch._foreach_norm(shards, dtype=torch.float32))).pow(2)


def _ulps(a: torch.Tensor, b: torch.Tensor) -> int:
    """Distance of two positive fp32 values in units in the last place."""
    return abs(int(a.reshape(1).view(torch.int32)) - int(b.reshape(1).view(torch.int32)))


def _gpu_ms(fn, shards: list[torch.Tensor], reps: int = 5) -> float:
    fn(shards)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        fn(shards)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / reps


def _compare(seed: int, metrics: dict) -> tuple[float, float]:
    """``(relative distance to the float64 sum, relative distance to the all-_foreach_norm value)`` for one seed."""
    shards = _shards(seed)
    large = [shard for shard in shards if shard.numel() >= PER_TENSOR_NORM_MIN_NUMEL]
    assert large and len(large) < len(shards), "premise: the shards take both routes"
    got = local_grad_norm_sq(shards, device="cuda")
    foreach = _foreach_norm_sq(shards)
    reference = sum(float(torch.linalg.vector_norm(s, dtype=torch.float64)) ** 2 for s in shards)
    own = torch.stack([torch.linalg.vector_norm(s, dtype=torch.float32) for s in large])
    chunked = torch.stack(torch._foreach_norm(large, dtype=torch.float32))
    shard_ulps = [_ulps(a, b) for a, b in zip(own, chunked, strict=True)]
    metrics[f"seed{seed}_squared_norm_bitwise_equal"] = bool(torch.equal(got, foreach))
    metrics[f"seed{seed}_squared_norm_ulps"] = _ulps(got, foreach)
    metrics[f"seed{seed}_large_shards_bitwise_equal"] = f"{shard_ulps.count(0)}/{len(large)}"
    metrics[f"seed{seed}_large_shard_max_ulps"] = max(shard_ulps)
    if seed == SEEDS[0]:
        metrics["split_gpu_ms"] = _gpu_ms(lambda s: local_grad_norm_sq(s, device="cuda"), shards)
        metrics["foreach_gpu_ms"] = _gpu_ms(_foreach_norm_sq, shards)
    return abs(float(got) - reference) / reference, float((got - foreach).abs() / foreach)


def check_values(metrics: dict) -> None:
    for seed in SEEDS:
        to_reference, to_foreach = _compare(seed, metrics)
        torch.cuda.empty_cache()
        log(f"  seed {seed}: {to_reference:.2e} from the float64 sum, {to_foreach:.2e} from all-_foreach_norm")
        assert to_reference <= RTOL, f"seed {seed}: {to_reference:.2e} from the float64 sum"
        assert to_foreach <= RTOL, f"seed {seed}: {to_foreach:.2e} from the all-_foreach_norm value"


def check_no_shard_is_copied() -> None:
    shards = _shards(SEEDS[0])
    local_grad_norm_sq(shards, device="cuda")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    local_grad_norm_sq(shards, device="cuda")
    torch.cuda.synchronize()
    extra = torch.cuda.max_memory_allocated() - before
    assert extra <= PEAK_SLACK_BYTES, f"the norm took {extra / 2**20:.1f} MiB above its inputs: a shard was copied"


@gpu_test_main(exact_world_size=1, prefix="test_grad_norm_large_shards", partial_state=False)
def run(ctx) -> dict:
    torch.cuda.set_device(ctx.device)
    log(f"GPU: {torch.cuda.get_device_name(ctx.local_rank)}")
    checks: dict[str, bool] = {}
    metrics: dict = {}
    record_check(checks, "values_match_float64_and_foreach", lambda: check_values(metrics))
    record_check(checks, "no_shard_is_copied", check_no_shard_is_copied)
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
