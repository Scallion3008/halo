"""Layer-type-aware automatic selective activation checkpointing: heterogeneous selection across GPU VRAM budgets,
variable-length token scaling safety, multi-rank Gloo consensus, hook cleanup, and eligibility gates."""

import functools
import gc
import json
import os
import weakref
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_map
from trl import SFTConfig

from halo.callbacks.gradient_checkpointing_plan import (
    MEASURE_STEP,
    MemoryReader,
    RecomputeTimer,
    SelectiveGradientCheckpointingCallback,
    StepMemoryProbe,
    StepProbeReading,
    auto_selective_gc_enabled,
    maybe_build_auto_selective_gc_callback,
    selective_reading_across_ranks,
)
from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels.mamba2_ssd import _resolve_recompute_states
from halo.models.gradient_checkpointing import (
    enable_scoped_gradient_checkpointing,
    in_memory_probe,
    memory_probe_scope,
)
from halo.models.gradient_checkpointing_plan import (
    SELECTIVE_DENSE_BUDGET_FRACTION,
    SELECTIVE_EP_BUDGET_FRACTION,
    LayerKindStats,
    StepMemory,
    apply_checkpointing_mask,
    layer_kind,
    plan_layers,
    predict_peak_for_mask,
    resolve_selective_mask,
    scale_reading_for_max_tokens,
    selective_budget_bytes,
)
from tests.common.gloo import run_gloo_ranks
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

GIB = 2**30
MIB = 2**20

# Nemotron 3.5 Lightning 52-layer architecture: 23 mamba (linear_attention), 6 attention (full_attention), 23 moe.
NEMOTRON_52_KINDS = (
    ["linear_attention", "moe"] * 2
    + ["linear_attention", "full_attention", "moe"]
    + (["linear_attention", "moe"] * 2 + ["linear_attention", "full_attention", "moe"]) * 4
    + ["linear_attention", "moe"] * 3
    + ["linear_attention", "full_attention", "moe"]
    + ["linear_attention", "moe"] * 4
)
assert len(NEMOTRON_52_KINDS) == 52
assert NEMOTRON_52_KINDS.count("linear_attention") == 23
assert NEMOTRON_52_KINDS.count("full_attention") == 6
assert NEMOTRON_52_KINDS.count("moe") == 23


class _LiveBytes(TorchDispatchMode):
    """Exact live bytes of every op output (released by storage weakref)."""

    def __init__(self):
        super().__init__()
        self.live, self.cur, self.peak = {}, 0, 0

    def _add(self, t):
        if isinstance(t, torch.Tensor):
            storage = t.untyped_storage()
            key = storage.data_ptr()
            if key not in self.live and storage.nbytes():
                self.live[key] = storage.nbytes()
                self.cur += storage.nbytes()
                self.peak = max(self.peak, self.cur)
                weakref.finalize(storage, self._free, key)

    def _free(self, key):
        self.cur -= self.live.pop(key, 0)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        tree_map(self._add, out)
        return out

    def reset_peak(self):
        self.peak = self.cur


def _reader(tracker: _LiveBytes) -> MemoryReader:
    return MemoryReader(lambda: tracker.cur, lambda: tracker.peak, lambda: tracker.peak, tracker.reset_peak, lambda: 0)


def _synthetic_nemotron_stats(*, scale: int = 1) -> tuple[StepMemory, dict[str, LayerKindStats]]:
    """Realistic per-layer stats for Nemotron 3.5 Lightning (scale=1 ~ 4k, scale=8 ~ 32k)."""
    input_bytes = 22 * MIB * scale
    kind_stats = {
        # Mamba-2 SSD: smallest extra activation (~35 MiB @ 4k), highest compute per byte.
        "linear_attention": LayerKindStats(
            recompute_bytes=input_bytes + 35 * MIB * scale,
            input_bytes=input_bytes,
            recompute_time_ms=2.4 * scale,
        ),
        # Attention: medium extra activation (~60 MiB @ 4k), medium-high compute per byte.
        "full_attention": LayerKindStats(
            recompute_bytes=input_bytes + 60 * MIB * scale,
            input_bytes=input_bytes,
            recompute_time_ms=1.6 * scale,
        ),
        # MoE: largest extra activation (~180 MiB @ 4k), lowest compute per byte.
        "moe": LayerKindStats(
            recompute_bytes=input_bytes + 180 * MIB * scale,
            input_bytes=input_bytes,
            recompute_time_ms=1.2 * scale,
        ),
    }
    base_peak = (32 + 4 * scale) * GIB
    step = StepMemory(
        peak=base_peak,
        head_phase_peak=base_peak - 2 * GIB,
        backward_peak=base_peak,
        layer_recompute_bytes=kind_stats["moe"].recompute_bytes,
        layer_input_bytes=input_bytes,
        reserved_peak=int(base_peak * 1.05),
        non_torch_bytes=6 * GIB,
    )
    return step, kind_stats


def test_layer_kind_classifies_nemotron_h_and_hybrid_blocks():
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"])
    layers = plan_layers(model)
    kinds = [layer_kind(layer) for layer in layers]
    assert set(kinds) == {"linear_attention", "full_attention", "moe"}

    dense_layer = SimpleNamespace(mlp=torch.nn.Linear(2, 2))
    moe_layer = SimpleNamespace(mlp=torch.nn.Sequential())
    assert layer_kind(dense_layer) != layer_kind(moe_layer)
    assert layer_kind(SimpleNamespace(layer_type="sliding_attention")) == "sliding_attention"
    assert layer_kind(SimpleNamespace(attention_type="full_attention")) == "full_attention"


@pytest.mark.parametrize(
    ("gpu_name", "total_gib", "seq_scale", "frag_gib", "expect_mamba_ckpt", "expect_attn_ckpt", "expect_moe_range"),
    [
        # 80 GB H100 @ 32k (scale=8): tight budget (~61.2 GiB) vs 64 GiB full-GC peak -> keep all checkpointed!
        ("H100-80GB-32k-over", 80, 8, 3.2, 23, 6, (23, 23)),
        # 80 GB H100 @ 16k (scale=4) with realistic 14 GiB frag slack: ~48 GiB peak vs ~50.4 GiB budget ->
        # partial Mamba (+ optionally tail MoE layer 51, which is freed before backward recompute), never OOM!
        ("H100-80GB-16k-tight", 80, 4, 14.0, None, 6, (22, 23)),
        # 141 GB H200 @ 32k (scale=8) with realistic 24 GiB frag slack: ~64 GiB peak vs ~94 GiB budget -> all Mamba + Attn + partial MoE!
        ("H200-141GB-32k", 141, 8, 24.0, 0, 0, (1, 22)),
        # 180 GB B200 @ 32k (scale=8) with 21 GiB frag slack: ~64 GiB peak vs ~131 GiB budget -> all 52 un-checkpointed!
        ("B200-180GB-32k", 180, 8, 21.0, 0, 0, (0, 0)),
        # 288 GB B300 @ 32k (scale=8): ~64 GiB peak vs ~226 GiB budget -> all 52 layers un-checkpointed!
        ("B300-288GB-32k", 288, 8, 21.0, 0, 0, (0, 0)),
    ],
)
def test_heterogeneous_selection_across_gpu_vram_budgets(
    gpu_name, total_gib, seq_scale, frag_gib, expect_mamba_ckpt, expect_attn_ckpt, expect_moe_range
):
    step, kind_stats = _synthetic_nemotron_stats(scale=seq_scale)
    step = StepMemory(
        peak=step.peak,
        head_phase_peak=step.head_phase_peak,
        backward_peak=step.backward_peak,
        layer_recompute_bytes=step.layer_recompute_bytes,
        layer_input_bytes=step.layer_input_bytes,
        reserved_peak=step.peak + int(frag_gib * GIB),
        non_torch_bytes=step.non_torch_bytes,
    )
    budget = selective_budget_bytes(step, total_gib * GIB, ep_group_size=8)
    mask, predicted = resolve_selective_mask(step, NEMOTRON_52_KINDS, kind_stats, budget)
    assert len(mask) == 52
    if step.peak <= budget:
        assert predicted <= budget, (gpu_name, predicted / GIB, budget / GIB)
    else:
        assert all(mask) and predicted == step.peak

    by_kind = {
        k: sum(1 for lk, ckpt in zip(NEMOTRON_52_KINDS, mask, strict=True) if lk == k and ckpt)
        for k in ("linear_attention", "full_attention", "moe")
    }
    if expect_mamba_ckpt is not None:
        assert by_kind["linear_attention"] == expect_mamba_ckpt, (gpu_name, by_kind)
    else:
        assert 0 <= by_kind["linear_attention"] < 23, (gpu_name, by_kind)
    assert by_kind["full_attention"] == expect_attn_ckpt, (gpu_name, by_kind)
    lo, hi = expect_moe_range
    assert lo <= by_kind["moe"] <= hi, (gpu_name, by_kind)


def test_greedy_priority_orders_by_compute_per_byte_and_spaces_partial_layers_evenly():
    step, kind_stats = _synthetic_nemotron_stats(scale=8)
    # Match head_phase_peak to backward_peak so total extra (including tail layer 51) governs head_phase.
    step = StepMemory(
        peak=step.peak,
        head_phase_peak=step.backward_peak,
        backward_peak=step.backward_peak,
        layer_recompute_bytes=step.layer_recompute_bytes,
        layer_input_bytes=step.layer_input_bytes,
        reserved_peak=step.reserved_peak,
        non_torch_bytes=step.non_torch_bytes,
    )
    # Give headroom for all 23 Mamba (6.44 GiB) + all 6 Attn (2.88 GiB) + exactly 5 of 23 MoE (7.20 GiB).
    headroom = 23 * kind_stats["linear_attention"].extra_bytes + 6 * kind_stats["full_attention"].extra_bytes + int(
        5.5 * kind_stats["moe"].extra_bytes
    )
    budget = step.backward_peak + headroom
    mask, predicted = resolve_selective_mask(step, NEMOTRON_52_KINDS, kind_stats, budget)
    assert predicted <= budget
    mamba_ckpt = [i for i, (k, c) in enumerate(zip(NEMOTRON_52_KINDS, mask, strict=True)) if k == "linear_attention" and c]
    attn_ckpt = [i for i, (k, c) in enumerate(zip(NEMOTRON_52_KINDS, mask, strict=True)) if k == "full_attention" and c]
    moe_indices = [i for i, k in enumerate(NEMOTRON_52_KINDS) if k == "moe"]
    moe_unckpt = [i for i in moe_indices if not mask[i]]
    assert mamba_ckpt == []
    assert attn_ckpt == []
    assert len(moe_unckpt) == 5
    # Evenly spaced across the 23 MoE layers, anchored at the last MoE layer (freed first in backward).
    assert moe_unckpt[-1] == moe_indices[-1]
    assert moe_unckpt[0] < moe_indices[len(moe_indices) // 2] < moe_unckpt[-1]

    # Flipping compute/byte so full_attention beats linear_attention reverses priority when budget fits only 6 Attn.
    flipped = {
        **kind_stats,
        "full_attention": LayerKindStats(
            recompute_bytes=kind_stats["full_attention"].recompute_bytes,
            input_bytes=kind_stats["full_attention"].input_bytes,
            recompute_time_ms=100.0,
        ),
    }
    tight_budget = step.backward_peak + 6 * flipped["full_attention"].extra_bytes + 100 * MIB
    mask_flipped, _ = resolve_selective_mask(step, NEMOTRON_52_KINDS, flipped, tight_budget)
    assert all(not mask_flipped[i] for i, k in enumerate(NEMOTRON_52_KINDS) if k == "full_attention")
    assert all(mask_flipped[i] for i, k in enumerate(NEMOTRON_52_KINDS) if k == "linear_attention")


def test_predict_peak_for_mask_frees_tail_layer_during_backward():
    """Un-checkpointing the final layer (index N-1) raises head_phase_peak by its extra bytes, but does not add it
    on top of backward_peak because layer N-1's saved activations replace its own recompute and are freed before any
    earlier layer runs backward."""
    step, kind_stats = _synthetic_nemotron_stats(scale=8)
    # Full-GC backward_peak exceeds head_phase_peak by 2 GiB; layer 51 is moe (1.406 GiB extra).
    mask_tail_only = [True] * 51 + [False]
    pred_tail = predict_peak_for_mask(step, NEMOTRON_52_KINDS, kind_stats, mask_tail_only)
    assert pred_tail == step.backward_peak  # head_phase + 1.406 GiB < backward_peak, and backward adds 0!

    # Un-checkpointing an earlier MoE layer (layer 1) DOES add its extra bytes during backward.
    mask_early = [True] * 52
    mask_early[1] = False
    pred_early = predict_peak_for_mask(step, NEMOTRON_52_KINDS, kind_stats, mask_early)
    assert pred_early == step.backward_peak + kind_stats["moe"].extra_bytes


def test_selective_budget_uses_additive_fragmentation_slack_and_stays_safe_on_tight_gpus():
    # Zero fragmentation: budget equals total * fraction.
    step = StepMemory(
        peak=100,
        head_phase_peak=90,
        backward_peak=100,
        layer_recompute_bytes=11,
        layer_input_bytes=1,
        reserved_peak=100,
        non_torch_bytes=0,
    )
    assert selective_budget_bytes(step, 1000, ep_group_size=1) == int(1000 * SELECTIVE_DENSE_BUDGET_FRACTION)
    assert selective_budget_bytes(step, 1000, ep_group_size=8) == int(1000 * SELECTIVE_EP_BUDGET_FRACTION)

    # Round-2 B200 (178.4 GiB) 4096x12 profile: additive frag avoids the multiplicative double-tax while keeping
    # predicted reserved + non_torch <= 88% of device HBM.
    total_b200 = int(178.4 * GIB)
    b200_4k = StepMemory(
        peak=int(83.1 * GIB),
        head_phase_peak=int(76.0 * GIB),
        backward_peak=int(83.1 * GIB),
        layer_recompute_bytes=int(4.5 * GIB),
        layer_input_bytes=252 * MIB,
        reserved_peak=int(104.3 * GIB),
        non_torch_bytes=int(6.1 * GIB),
    )
    budget_4k = selective_budget_bytes(b200_4k, total_b200, ep_group_size=8)
    assert 128 * GIB <= budget_4k <= 132 * GIB
    assert budget_4k + (b200_4k.reserved_peak - b200_4k.peak) + b200_4k.non_torch_bytes <= int(
        total_b200 * SELECTIVE_EP_BUDGET_FRACTION
    )

    # Round-2 B200 16384x2 profile: plenty of safe headroom.
    b200_16k = StepMemory(
        peak=int(65.0 * GIB),
        head_phase_peak=int(60.0 * GIB),
        backward_peak=int(65.0 * GIB),
        layer_recompute_bytes=int(3.0 * GIB),
        layer_input_bytes=168 * MIB,
        reserved_peak=int(81.0 * GIB),
        non_torch_bytes=int(5.0 * GIB),
    )
    budget_16k = selective_budget_bytes(b200_16k, total_b200, ep_group_size=8)
    assert 134 * GIB <= budget_16k <= 138 * GIB

    # Tight H100 80 GiB case (62 GiB peak, 72 GiB reserved, 4 GiB non_torch): strictly <= peak -> 0 un-checkpointed!
    h100_tight = StepMemory(
        peak=62 * GIB,
        head_phase_peak=60 * GIB,
        backward_peak=62 * GIB,
        layer_recompute_bytes=2 * GIB,
        layer_input_bytes=128 * MIB,
        reserved_peak=72 * GIB,
        non_torch_bytes=4 * GIB,
    )
    budget_h100 = selective_budget_bytes(h100_tight, 80 * GIB, ep_group_size=8)
    assert budget_h100 < h100_tight.peak
    mask_h100, _ = resolve_selective_mask(h100_tight, NEMOTRON_52_KINDS, _synthetic_nemotron_stats(scale=4)[1], budget_h100)
    assert all(mask_h100)

    # Tight B300 Super-VL 32k case (219 GiB peak, 263.6 GiB reserved, 6 GiB non_torch): strictly <= peak -> 0 un-checkpointed!
    b300_tight = StepMemory(
        peak=219 * GIB,
        head_phase_peak=210 * GIB,
        backward_peak=219 * GIB,
        layer_recompute_bytes=4 * GIB,
        layer_input_bytes=256 * MIB,
        reserved_peak=int(263.6 * GIB),
        non_torch_bytes=6 * GIB,
    )
    assert selective_budget_bytes(b300_tight, int(267.7 * GIB), ep_group_size=8) < b300_tight.peak


def test_token_scaling_passes_full_batches_unchanged_and_clamps_short_unpacked_batches():
    step, kind_stats = _synthetic_nemotron_stats(scale=1)
    # Fixed-length / packed (>= 95% of max_possible_tokens): untouched.
    same_step, same_kinds = scale_reading_for_max_tokens(
        step, NEMOTRON_52_KINDS, kind_stats, probed_tokens=3900, max_possible_tokens=4096
    )
    assert same_step == step and same_kinds == kind_stats

    # Short unpacked batch (512 tokens out of max 4096 -> 8x scale): extra_bytes and baseline grow 8x.
    scaled_step, scaled_kinds = scale_reading_for_max_tokens(
        step, NEMOTRON_52_KINDS, kind_stats, probed_tokens=512, max_possible_tokens=4096
    )
    for k in kind_stats:
        assert scaled_kinds[k].extra_bytes == 8 * kind_stats[k].extra_bytes
        assert scaled_kinds[k].input_bytes == 8 * kind_stats[k].input_bytes
    assert scaled_step.head_phase_peak > step.head_phase_peak
    assert scaled_step.backward_peak > step.backward_peak
    # A budget that would fit all 52 layers at 512 tokens safely clamps when scaled to 4096 tokens.
    unscaled_mask, _ = resolve_selective_mask(step, NEMOTRON_52_KINDS, kind_stats, 55 * GIB)
    scaled_mask, scaled_pred = resolve_selective_mask(scaled_step, NEMOTRON_52_KINDS, scaled_kinds, 55 * GIB)
    assert not any(unscaled_mask)
    assert sum(scaled_mask) > 0 and scaled_pred <= 55 * GIB


def _tiny_nemotron_enabled():
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"]).train()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    model.enable_input_require_grads()
    return model


def _drive_nemotron_steps(callback, tracker, steps: int, *, seq: int = 128, max_steps: int = 10):
    gc.collect()
    model = _tiny_nemotron_enabled()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, foreach=True)
    vocab = model.config.vocab_size
    args = SimpleNamespace(output_dir="/tmp/unused")
    state = SimpleNamespace(global_step=0, max_steps=max_steps)
    orig_funcs = [layer._gradient_checkpointing_func for layer in plan_layers(model)]

    losses = []
    peaks = []
    callback.on_train_begin(args, state, None, model=model)
    for step_idx in range(steps):
        callback.on_step_begin(args, state, None, model=model)
        if step_idx != MEASURE_STEP - 1:
            tracker.reset_peak()
        with tracker:
            gen = torch.Generator().manual_seed(100 + step_idx)
            ids = torch.randint(0, vocab, (1, seq), generator=gen)
            loss = model(input_ids=ids, labels=ids).loss
            loss.backward()
            callback.on_pre_optimizer_step(args, state, None, model=model)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        losses.append(loss.item())
        peaks.append(tracker.peak)
        state.global_step += 1
        callback.on_step_end(args, state, None, model=model)
        # Immediately after step 2, every probe wrapper is gone and scoped functions are preserved.
        if step_idx >= MEASURE_STEP - 1:
            layers = plan_layers(model)
            assert [l._gradient_checkpointing_func for l in layers] == orig_funcs
            assert all(getattr(l._gradient_checkpointing_func, "_ep_scoped", False) for l in layers)
    return model, losses, peaks


def test_selective_callback_on_tiny_nemotron_matches_full_gc_numerics_and_removes_hooks():
    # Reference full-GC run (6 steps).
    ref_tracker = _LiveBytes()
    ref_cb = SelectiveGradientCheckpointingCallback(
        ep_group_size=1, max_possible_tokens=128, total_device_bytes=1, reader=_reader(ref_tracker), timer=None
    )
    _, ref_losses, ref_peaks = _drive_nemotron_steps(ref_cb, ref_tracker, steps=5, seq=128, max_steps=5)
    assert all(ref_cb.checkpointed_mask)  # 1-byte budget keeps all layers checkpointed

    # Roomy selective run: un-checkpoints all 6 layers after step 2 with identical losses.
    roomy_tracker = _LiveBytes()
    counter = iter(range(1000))
    wall_timer = RecomputeTimer(
        start=lambda: next(counter),
        stop=lambda s: s + 1,
        finish=lambda: None,
        elapsed_ms=lambda s, e: float(e - s),
    )
    roomy_cb = SelectiveGradientCheckpointingCallback(
        ep_group_size=1,
        max_possible_tokens=128,
        total_device_bytes=2**40,
        reader=_reader(roomy_tracker),
        timer=wall_timer,
    )
    model, roomy_losses, roomy_peaks = _drive_nemotron_steps(roomy_cb, roomy_tracker, steps=5, seq=128, max_steps=5)
    assert roomy_cb._done and roomy_cb._probe is None
    assert roomy_cb.checkpointed_mask == [False] * len(plan_layers(model))
    assert not any(layer.gradient_checkpointing for layer in plan_layers(model))
    assert roomy_peaks[2] > ref_peaks[2]  # activations actually kept on steps 3..5
    assert roomy_peaks[2] <= roomy_cb.predicted_peak_bytes * 1.02
    assert roomy_losses == pytest.approx(ref_losses, rel=1e-6, abs=1e-6)

    # Smoke run with max_steps <= 2 skips probing completely.
    tiny_tracker = _LiveBytes()
    tiny_cb = SelectiveGradientCheckpointingCallback(
        ep_group_size=1, max_possible_tokens=128, total_device_bytes=2**40, reader=_reader(tiny_tracker), timer=None
    )
    model_tiny, _, _ = _drive_nemotron_steps(tiny_cb, tiny_tracker, steps=2, seq=128, max_steps=2)
    assert tiny_cb.checkpointed_mask is None and tiny_cb._done
    assert all(layer.gradient_checkpointing for layer in plan_layers(model_tiny))


def _gloo_selective_worker(rank: int, out_dir: str):
    step, kind_stats = _synthetic_nemotron_stats(scale=8)
    # Skew across ranks: rank 1 has higher memory, smaller device, and shorter probed batch.
    if rank == 1:
        step = StepMemory(
            peak=step.peak + 4 * GIB,
            head_phase_peak=step.head_phase_peak + 4 * GIB,
            backward_peak=step.backward_peak + 4 * GIB,
            layer_recompute_bytes=step.layer_recompute_bytes + 10 * MIB,
            layer_input_bytes=step.layer_input_bytes,
            reserved_peak=int((step.peak + 4 * GIB) * 1.08),
            non_torch_bytes=step.non_torch_bytes + 1 * GIB,
        )
    reading = StepProbeReading(
        step=step,
        layer_kinds=list(NEMOTRON_52_KINDS),
        kind_stats=kind_stats,
        probed_tokens=32768 if rank == 0 else 32000,  # >= 95% of 32768
    )
    local_total = (180 - 2 * rank) * GIB
    world_step, world_kinds, world_total = selective_reading_across_ranks(
        reading,
        NEMOTRON_52_KINDS,
        local_total_device_bytes=local_total,
        max_possible_tokens=32768,
    )
    budget = selective_budget_bytes(world_step, world_total, ep_group_size=8)
    mask, predicted = resolve_selective_mask(world_step, NEMOTRON_52_KINDS, world_kinds, budget)
    with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
        json.dump(
            {
                "world_total": world_total,
                "world_peak": world_step.peak,
                "world_reserved": world_step.reserved_peak,
                "budget": budget,
                "predicted": predicted,
                "mask": mask,
            },
            f,
        )


def test_selective_world_reduction_agrees_identically_across_ranks(tmp_path):
    run_gloo_ranks(_gloo_selective_worker, 2, str(tmp_path))
    r0 = json.loads((tmp_path / "rank0.json").read_text())
    r1 = json.loads((tmp_path / "rank1.json").read_text())
    assert r0 == r1
    assert r0["world_total"] == 178 * GIB  # MIN across ranks
    assert r0["world_reserved"] >= r0["world_peak"]
    assert r0["predicted"] <= r0["budget"]


def _gloo_additive_frag_worker(rank: int, out_dir: str):
    # Rank 0 is hotter (peak=80, reserved=96 -> frag=16, ratio=1.20);
    # Rank 1 is cooler with slightly higher frag (peak=60, reserved=78 -> frag=18, ratio=1.30).
    peak = (80 - 20 * rank) * GIB
    frag = (16 + 2 * rank) * GIB
    step = StepMemory(
        peak=peak,
        head_phase_peak=peak - 4 * GIB,
        backward_peak=peak,
        layer_recompute_bytes=2 * GIB,
        layer_input_bytes=128 * MIB,
        reserved_peak=peak + frag,
        non_torch_bytes=5 * GIB,
    )
    kind_stats = {"moe": LayerKindStats(recompute_bytes=2 * GIB, input_bytes=128 * MIB, recompute_time_ms=5.0)}
    reading = StepProbeReading(step=step, layer_kinds=["moe"] * 4, kind_stats=kind_stats, probed_tokens=4096)
    world_step, _, _ = selective_reading_across_ranks(
        reading, ["moe"] * 4, local_total_device_bytes=180 * GIB, max_possible_tokens=4096
    )
    with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
        json.dump({"peak": world_step.peak, "reserved": world_step.reserved_peak}, f)


def test_selective_world_reduction_uses_additive_fragmentation_slack(tmp_path):
    """Additive world frag_slack bounds every rank's reserved_peak without multiplying a cooler rank's higher
    reserved/peak ratio onto the hottest rank's peak."""
    run_gloo_ranks(_gloo_additive_frag_worker, 2, str(tmp_path))
    r0 = json.loads((tmp_path / "rank0.json").read_text())
    r1 = json.loads((tmp_path / "rank1.json").read_text())
    assert r0 == r1
    assert r0["peak"] == 80 * GIB
    # Additive: 80 + max(16, 18) = 98 GiB (bounds both 96 GiB and 78 GiB), vs multiplicative 80 * 1.30 = 104 GiB.
    assert r0["reserved"] == 98 * GIB


def test_auto_selective_gc_eligibility_gate(tmp_path, monkeypatch):
    model = _tiny_nemotron_enabled()
    sft = functools.partial(
        SFTConfig, output_dir=str(tmp_path), bf16=False, use_cpu=True, gradient_checkpointing=True, max_length=4096
    )

    sft_default = sft()
    sft_compile = sft(torch_compile=True)
    sft_auto_bs = sft(auto_find_batch_size=True)
    sft_no_max_len = sft(max_length=None)
    looped_model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])

    def build(cfg=None, **overrides):
        params = {
            "training_config": sft_default if cfg is None else cfg,
            "model": model,
            "parallelism_config": ParallelismConfig(),
            "gradient_checkpointing": True,
            "gradient_checkpointing_kwargs": {"use_reentrant": True},
            "multimodal_rows": False,
            "has_explicit_plan_callback": False,
            "trains_on_generated_rollouts": False,
        }
        params.update(overrides)
        return maybe_build_auto_selective_gc_callback(**params)

    with mock.patch.object(torch.cuda, "is_available", return_value=True):
        monkeypatch.delenv("HALO_AUTO_SELECTIVE_GC", raising=False)
        assert auto_selective_gc_enabled()
        cb = build()
        assert isinstance(cb, SelectiveGradientCheckpointingCallback)
        assert cb.max_possible_tokens == 4096 * sft_default.per_device_train_batch_size

        # CP shards sequence tokens across CP ranks.
        cp_cb = build(parallelism_config=ParallelismConfig(cp_size=4, world_size=4, gpus_per_node=4))
        assert cp_cb is not None and cp_cb.max_possible_tokens == 4096 * sft_default.per_device_train_batch_size // 4

        # Env flag opt-out.
        monkeypatch.setenv("HALO_AUTO_SELECTIVE_GC", "0")
        assert not auto_selective_gc_enabled()
        assert build() is None
        monkeypatch.setenv("HALO_AUTO_SELECTIVE_GC", "1")

        # Every guard disables automatic selective GC cleanly.
        assert build(has_explicit_plan_callback=True) is None
        assert build(gradient_checkpointing=False) is None
        assert build(gradient_checkpointing_kwargs={"every_n_layers": 2}) is None
        assert build(gradient_checkpointing_kwargs={"offload": True}) is None
        assert build(parallelism_config=ParallelismConfig(pp_size=2, world_size=4, gpus_per_node=2)) is None
        assert build(cfg=sft_compile) is None
        assert build(cfg=sft_auto_bs) is None
        assert build(multimodal_rows=True) is None
        assert build(trains_on_generated_rollouts=True) is None
        assert build(cfg=sft_no_max_len) is None
        assert build(model=looped_model) is None

    with mock.patch.object(torch.cuda, "is_available", return_value=False):
        assert build() is None


def test_apply_checkpointing_mask_validates_length_and_preserves_scoped_checkpoint():
    model = _tiny_nemotron_enabled()
    layers = plan_layers(model)
    mask = [i % 2 == 0 for i in range(len(layers))]
    assert apply_checkpointing_mask(model, mask) == sum(mask)
    assert [l.gradient_checkpointing for l in layers] == mask
    assert all(getattr(l._gradient_checkpointing_func, "_ep_scoped", False) for l in layers)
    with pytest.raises(ValueError, match="entries"):
        apply_checkpointing_mask(model, [True])
    with pytest.raises(ValueError, match="entries"):
        predict_peak_for_mask(_synthetic_nemotron_stats()[0], NEMOTRON_52_KINDS, {}, [True])


def test_probe_uses_per_kind_mean_recompute_bytes_and_preserves_step_max():
    """Per-kind stats average across layers of the same kind (preventing one skewed EP MoE layer from inflating
    all layers of that kind), while StepMemory.layer_recompute_bytes retains the max for explicit plan: auto."""
    model = _tiny_nemotron_enabled()
    tracker = _LiveBytes()
    probe = StepMemoryProbe(model, _reader(tracker))
    # Simulate 4 MoE layers with one skewed hot layer (400 vs 200, 200, 200 -> mean=250, max=400).
    probe._recompute = [200, 200, 400, 200]
    probe._kind_recompute["moe"] = [200, 200, 400, 200]
    probe._kind_inputs["moe"] = 50
    probe._layer_input = 50
    reading = probe.close_detailed()
    assert reading is not None
    assert reading.step.layer_recompute_bytes == 400
    assert reading.kind_stats["moe"].recompute_bytes == 250
    assert reading.kind_stats["moe"].extra_bytes == 200


def test_memory_probe_scope_disables_checkpoint_state_save_for_accurate_mamba_estimate():
    """StepMemoryProbe measures what an un-checkpointed layer will hold persistently; Mamba-2 SSD must not save
    transient checkpoint-recompute states during the probe or the planner overestimates linear_attention by +480 MiB."""
    assert not in_memory_probe()
    with mock.patch("halo.kernels.mamba2_ssd._in_checkpoint_recompute_or_hook", return_value=True):
        # Normal checkpoint recompute (steps 3..N): saves states/cb_ls so backward never recomputes them twice.
        assert _resolve_recompute_states(12, 4096, None, allow_checkpoint_save=not in_memory_probe()) is False
        # Step-2 StepMemoryProbe recompute: reflects the un-checkpointed persistent footprint (recompute_states=True).
        with memory_probe_scope():
            assert in_memory_probe()
            assert _resolve_recompute_states(12, 4096, None, allow_checkpoint_save=not in_memory_probe()) is True
            # Smaller batches (< 40960 tokens) still keep states saved even un-checkpointed.
            assert _resolve_recompute_states(2, 16384, None, allow_checkpoint_save=not in_memory_probe()) is False
        assert not in_memory_probe()

    # Verify StepMemoryProbe._measure activates in_memory_probe() only during backward recompute.
    model = _tiny_nemotron_enabled()
    tracker = _LiveBytes()
    seen_probe_flags: list[tuple[bool, bool]] = []
    layers = plan_layers(model)
    hook = layers[0].mixer.register_forward_pre_hook(
        lambda _mod, _inp: seen_probe_flags.append((torch._C._current_graph_task_id() != -1, in_memory_probe()))
    )
    probe = StepMemoryProbe(model, _reader(tracker))
    try:
        input_ids = torch.randint(0, model.config.vocab_size, (2, 16))
        out = model(input_ids=input_ids, labels=input_ids)
        out.loss.backward()
    finally:
        hook.remove()
        probe.close_detailed()
    assert not in_memory_probe()
    assert any((not in_bwd) and (not probing) for in_bwd, probing in seen_probe_flags)
    assert any(in_bwd and probing for in_bwd, probing in seen_probe_flags)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
