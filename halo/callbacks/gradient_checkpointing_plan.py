"""``gradient_checkpointing_plan: auto``: measure one fully checkpointed step, agree a lighter policy across the world,
apply it from the next step, and record it in ``output_dir``, whose unfinished plan floors the next run's."""

from __future__ import annotations

import functools
import json
import logging
import os
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from typing import Any

import torch
import torch.utils.checkpoint
import transformers
from transformers import TrainerCallback

from halo.checkpoint.atomic import staged_file
from halo.checkpoint.format import RUN_PLAN_FILE
from halo.distributed.parallelism_config import ParallelismConfig
from halo.env import env_flag
from halo.hardware import detect_gpu_model
from halo.models.gradient_checkpointing import in_backward_pass, memory_probe_scope
from halo.models.gradient_checkpointing_plan import (
    PLAN_OFF_REMEDY,
    RUN_PLAN_VERSION,
    GradientCheckpointingPlan,
    LayerKindStats,
    PlanContext,
    StepMemory,
    apply_checkpointing_mask,
    apply_checkpointing_policy,
    candidate_policies,
    fingerprint_mismatches,
    layer_kind,
    plan_budget_bytes,
    plan_layers,
    recompute_floor_index,
    reject_unplannable_run,
    resolve_policy,
    resolve_selective_mask,
    scale_reading_for_max_tokens,
    selective_budget_bytes,
)
from halo.models.introspection.loops import is_looped
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.consensus import (
    DeferredRankFailure,
    barrier_on_exit,
    rank_max,
    rank_min,
    reject_across_ranks,
    reject_divergent_settings,
)
from halo.runtime.filesystem import is_fs_save_rank
from halo.runtime.ranks import get_global_world_size, is_global_main_process

logger = logging.getLogger(__name__)

# The process step measured: the first allocates optimizer moments lazily and runs every JIT warm-up, so the second is
# the first at the steady-state footprint (a resume counts from its own start).
MEASURE_STEP = 2
# Fixed-point scale of a rank's reserved-to-allocated ratio in the int64 world reduction.
RESERVED_RATIO_SCALE = 10**6
# Fixed-point scale (microseconds per ms) for recompute latency in the int64 world reduction.
TIME_US_SCALE = 1000


def auto_selective_gc_enabled() -> bool:
    """Whether automatic layer-type-aware selective checkpointing is enabled for SFT runs."""
    return env_flag("HALO_AUTO_SELECTIVE_GC", True)


@dataclass(frozen=True)
class RecomputeTimer:
    """Recompute-pass timer: ``start`` and ``stop`` bracket each layer recompute with no mid-step sync, ``finish``
    synchronizes once at probe close, and ``elapsed_ms`` reads each sample in milliseconds."""

    start: Callable[[], Any]
    stop: Callable[[Any], Any]
    finish: Callable[[], None]
    elapsed_ms: Callable[[Any, Any], float]


def _cuda_record_event() -> torch.cuda.Event:
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


CUDA_TIMER = RecomputeTimer(
    start=_cuda_record_event,
    stop=lambda _start: _cuda_record_event(),
    finish=torch.cuda.synchronize,
    elapsed_ms=lambda start, end: float(start.elapsed_time(end)),
)


@dataclass(frozen=True)
class StepProbeReading:
    """Detailed step-2 probe output: overall :class:`StepMemory`, per-layer kinds, per-kind recompute statistics, and
    the largest micro-batch token count observed during the step."""

    step: StepMemory
    layer_kinds: list[str]
    kind_stats: dict[str, LayerKindStats]
    probed_tokens: int


@dataclass(frozen=True)
class MemoryReader:
    """The probe's readings: host-side allocator stats on CUDA (no device sync), and once per plan the device
    bytes outside the allocator."""

    allocated: Callable[[], int]
    peak: Callable[[], int]
    reserved_peak: Callable[[], int]
    reset_peak: Callable[[], None]
    non_torch: Callable[[], int]


def _cuda_non_torch_bytes() -> int:
    free, total = torch.cuda.mem_get_info()
    return (total - free) - torch.cuda.memory_reserved()


CUDA_MEMORY = MemoryReader(
    torch.cuda.memory_allocated,
    torch.cuda.max_memory_allocated,
    torch.cuda.max_memory_reserved,
    torch.cuda.reset_peak_memory_stats,
    _cuda_non_torch_bytes,
)


class StepMemoryProbe:
    """One step's :class:`~halo.models.gradient_checkpointing_plan.StepMemory`, from a wrapper on every plan layer's
    checkpoint function, inside the recompute scope it installs: the peak at each micro-step's first backward
    recompute, each recompute's allocation delta, a checkpoint's input size and the peak before the optimizer step.
    transformers checkpoints a layer's ``forward``, inside its module hooks, so only the checkpointed function runs again
    in the recompute. Early stop is off for the step, so a non-reentrant recompute runs to its layer's end."""

    def __init__(self, model, reader: MemoryReader, *, timer: RecomputeTimer | None = None):
        self._reader = reader
        self._timer = timer
        self._head_phase_peak = 0
        self._backward_peak: int | None = None
        self._recompute: list[int] = []
        self._kind_recompute: dict[str, list[int]] = defaultdict(list)
        self._kind_inputs: dict[str, int] = {}
        self._timing_samples: list[tuple[str, Any, Any]] = []
        self._layer_input = 0
        self._max_tokens = 0
        self._in_backward_recompute = False
        layers = plan_layers(model)
        self._layer_kinds = [layer_kind(layer) for layer in layers]
        self._checkpoint_funcs: dict[torch.nn.Module, Callable] = {}
        for layer, kind in zip(layers, self._layer_kinds, strict=True):
            checkpoint = getattr(layer, "_gradient_checkpointing_func", None)
            if checkpoint is None or not getattr(layer, "gradient_checkpointing", False):
                continue
            self._checkpoint_funcs[layer] = checkpoint
            layer._gradient_checkpointing_func = self._measuring(checkpoint, kind)
        self._early_stop = torch.utils.checkpoint.set_checkpoint_early_stop(False)
        self._early_stop.__enter__()
        reader.reset_peak()

    def mark_backward_end(self) -> None:
        """Take the peak of the step's forwards and backwards, before the optimizer step allocates its own."""
        self._backward_peak = self._reader.peak()

    def close_detailed(self) -> StepProbeReading | None:
        """Restore the checkpoint functions and return the detailed per-kind reading, or None when no layer
        recomputed."""
        try:
            for layer, checkpoint in self._checkpoint_funcs.items():
                layer._gradient_checkpointing_func = checkpoint
            self._checkpoint_funcs.clear()
        finally:
            self._early_stop.__exit__(None, None, None)
        if not self._recompute:
            return None
        kind_times: dict[str, list[float]] = defaultdict(list)
        if self._timer is not None and self._timing_samples:
            self._timer.finish()
            for kind, start_tok, end_tok in self._timing_samples:
                kind_times[kind].append(max(float(self._timer.elapsed_ms(start_tok, end_tok)), 0.0))
        kind_stats = {
            kind: LayerKindStats(
                # Mean across layers of the same kind on this rank (matching recompute_time_ms), so one
                # skewed EP MoE layer does not inflate the predicted sum across all layers of that kind;
                # world reduction still takes rank_max across ranks so the hottest rank's mean governs.
                recompute_bytes=-(-sum(deltas) // len(deltas)),
                input_bytes=self._kind_inputs.get(kind, self._layer_input),
                recompute_time_ms=(sum(kind_times[kind]) / len(kind_times[kind])) if kind_times[kind] else 0.0,
            )
            for kind, deltas in self._kind_recompute.items()
        }
        peak = self._reader.peak()
        step = StepMemory(
            peak=peak,
            head_phase_peak=self._head_phase_peak,
            backward_peak=peak if self._backward_peak is None else self._backward_peak,
            layer_recompute_bytes=max(self._recompute),
            layer_input_bytes=self._layer_input,
            reserved_peak=self._reader.reserved_peak(),
            non_torch_bytes=self._reader.non_torch(),
        )
        return StepProbeReading(
            step=step,
            layer_kinds=list(self._layer_kinds),
            kind_stats=kind_stats,
            probed_tokens=self._max_tokens,
        )

    def close(self) -> StepMemory | None:
        """Restore the checkpoint functions; the step's reading, or None when no layer recomputed (nothing
        checkpointed)."""
        detailed = self.close_detailed()
        return None if detailed is None else detailed.step

    def _measuring(self, checkpoint: Callable, kind: str) -> Callable:
        """``functools.wraps`` keeps the scoped marker and the ``__wrapped__`` chain to the installed ``partial``."""

        @functools.wraps(checkpoint)
        def measuring(function: Callable, *args, **kwargs):
            return checkpoint(functools.partial(self._measure, kind, function), *args, **kwargs)

        return measuring

    def _measure(self, kind: str, function: Callable, *args, **kwargs):
        if not in_backward_pass():
            self._in_backward_recompute = False
            first = args[0] if args and isinstance(args[0], torch.Tensor) else kwargs.get("hidden_states")
            if isinstance(first, torch.Tensor):
                nbytes = first.untyped_storage().nbytes()
                self._layer_input = nbytes
                prev = self._kind_inputs.get(kind)
                self._kind_inputs[kind] = nbytes if prev is None else min(prev, nbytes)
                if first.ndim >= 2:
                    tokens = first.numel() // first.shape[-1]
                    if tokens > self._max_tokens:
                        self._max_tokens = tokens
            return function(*args, **kwargs)
        if not self._in_backward_recompute:
            self._head_phase_peak = max(self._head_phase_peak, self._reader.peak())
            self._in_backward_recompute = True
        start = self._reader.allocated()
        start_tok = self._timer.start() if self._timer is not None else None
        with memory_probe_scope():
            output = function(*args, **kwargs)
        if start_tok is not None:
            self._timing_samples.append((kind, start_tok, self._timer.stop(start_tok)))
        delta = self._reader.allocated() - start
        self._recompute.append(delta)
        self._kind_recompute[kind].append(max(delta, 0))
        return output


def step_memory_across_ranks(local: StepMemory) -> StepMemory:
    """COLLECTIVE, one all-reduce: the input takes the world MIN and the rest the MAX, since the prediction shrinks
    with the input and grows with the peaks and recompute bytes, and the budget shrinks with non-torch bytes and the
    reserved ratio. The ratio is each rank's own; the world's reserved peak is the world peak at the largest."""
    ratio = -(-local.reserved_peak * RESERVED_RATIO_SCALE // max(local.peak, 1))
    peak, head, backward, recompute, neg_input, world_ratio, non_torch = rank_max(
        [
            local.peak,
            local.head_phase_peak,
            local.backward_peak,
            local.layer_recompute_bytes,
            -local.layer_input_bytes,
            ratio,
            local.non_torch_bytes,
        ]
    )
    reserved = -(-peak * world_ratio // RESERVED_RATIO_SCALE)
    return StepMemory(peak, head, backward, recompute, -neg_input, reserved, non_torch)


def agree_plan(plan: GradientCheckpointingPlan) -> None:
    """COLLECTIVE: raise on every rank when any rank resolved a different plan: inputs are world-reduced, so it is a
    resolver bug, and under FSDP it would hang, as checkpointed and plain layers gather at different times."""
    reject_divergent_settings(
        asdict(plan), "The resolved gradient-checkpointing plan", f"{PLAN_OFF_REMEDY} to bypass the plan."
    )


def save_gradient_checkpointing_plan(directory: str, plan: GradientCheckpointingPlan) -> None:
    """COLLECTIVE: publish ``plan`` as ``directory/RUN_PLAN_FILE`` from the FS-aware save rank(s); a write failure
    raises on every rank."""
    with barrier_on_exit(f"Writing {RUN_PLAN_FILE} to {directory}"):
        if is_fs_save_rank():
            os.makedirs(directory, exist_ok=True)
            with staged_file(directory, RUN_PLAN_FILE) as staged:
                staged.write_text(json.dumps(asdict(plan), indent=1, sort_keys=True))


def _read_gradient_checkpointing_plan(path: str) -> GradientCheckpointingPlan | None:
    """The record at ``path``, or None when there is none or another record version wrote it (no floor)."""
    if not os.path.isfile(path):
        return None
    with open(path) as handle:
        raw = json.load(handle)
    if raw.get("version") != RUN_PLAN_VERSION:
        if is_global_main_process():
            logger.warning(
                f"{path} has record version {raw.get('version')!r}, not {RUN_PLAN_VERSION}: it sets no floor here."
            )
        return None
    return GradientCheckpointingPlan(**raw)


def restore_recompute_floor(output_dir: str, fingerprint: dict, num_layers: int) -> int:
    """COLLECTIVE: the floor index a previous run's record sets on this run's plan. Each rank reads its own node's copy
    and the world takes the highest floor; an unreadable copy raises on every rank."""
    path = os.path.join(output_dir, RUN_PLAN_FILE)
    guard = DeferredRankFailure(f"Reading {path} (delete it on every node to plan without its floor)", ValueError)
    record = guard.run(lambda: _read_gradient_checkpointing_plan(path))
    floor = guard.run(lambda: recompute_floor_index(record, fingerprint, num_layers))
    guard.reject()
    world_floor = rank_max([floor])[0]
    if is_global_main_process():
        mismatches = fingerprint_mismatches(record.fingerprint, fingerprint) if record is not None else []
        if world_floor:
            logger.warning(
                f"A run that left {path} ended before it finished training on its checkpointing plan (an OOM, a "
                f"crash or a preemption), so this run checkpoints at least one step more: every_n_layers="
                f"{candidate_policies(num_layers)[world_floor]} or tighter (0 = off, 1 = every layer). Delete the "
                f"file on every node to plan without that floor."
            )
        elif mismatches:
            logger.warning(f"{path} was made for other inputs ({'; '.join(mismatches)}): it sets no floor here.")
    return world_floor


def build_plan_context(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    packed_rows: bool,
    multimodal_rows: bool,
) -> PlanContext:
    """The refusal facts of this run, ``packed_rows`` and ``multimodal_rows`` as its collator builds them."""
    gc_kwargs = training_config.gradient_checkpointing_kwargs or {}
    return PlanContext(
        num_layers=len(plan_layers(model)),
        gradient_checkpointing=bool(training_config.gradient_checkpointing),
        every_n_layers_configured="every_n_layers" in gc_kwargs,
        offload=bool(gc_kwargs.get("offload", False)),
        pp_size=parallelism_config.pp_size,
        torch_compile=bool(training_config.torch_compile),
        trains_on_generated_rollouts=trainer_cls.SYNCS_TO_EXTERNAL_GENERATOR,
        auto_find_batch_size=bool(training_config.auto_find_batch_size),
        packed_rows=packed_rows,
        multimodal_rows=multimodal_rows,
        ep_group_size=parallelism_config.ep_group_size,
        looped_layers=is_looped(model.config),
    )


def build_plan_fingerprint(
    training_config, model, parallelism_config: ParallelismConfig, *, num_layers: int, total_device_bytes: int
) -> dict:
    """The run inputs an unfinished plan's record must match to floor this run's: model shape, row shape, parallel
    layout, device, attention backend, and the torch and transformers versions."""
    text_config = model.config.get_text_config()
    return {
        "model_type": text_config.model_type,
        "num_layers": num_layers,
        "hidden_size": text_config.hidden_size,
        "vocab_size": text_config.vocab_size,
        "attn_implementation": model.config._attn_implementation,
        "max_length": getattr(training_config, "max_length", None),
        "per_device_train_batch_size": training_config.per_device_train_batch_size,
        "gradient_accumulation_steps": training_config.gradient_accumulation_steps,
        "world_size": get_global_world_size(),
        "parallel_mode": parallelism_config.mode_string or "standard",
        "ep_size": parallelism_config.ep_size,
        "cp_size": parallelism_config.cp_size,
        "tp_size": parallelism_config.tp_size,
        "expert_tp_size": parallelism_config.expert_tp_size,
        "gpu_model": detect_gpu_model(),
        "total_device_bytes": total_device_bytes,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }


class GradientCheckpointingPlanCallback(TrainerCallback):
    """Measure this process's step :data:`MEASURE_STEP` fully checkpointed and checkpoint only what the budget needs
    from the next step on, never below ``floor_index``. The record is written unfinished and train end marks it
    finished, so the next run knows whether this one survived its plan."""

    def __init__(
        self,
        context: PlanContext,
        *,
        total_device_bytes: int,
        floor_index: int = 0,
        reader: MemoryReader = CUDA_MEMORY,
    ):
        self.context = context
        self.total_device_bytes = total_device_bytes
        self.floor_index = floor_index
        self.reader = reader
        self.plan: GradientCheckpointingPlan | None = None
        self._steps_begun = 0
        self._probe: StepMemoryProbe | None = None

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        self._steps_begun += 1
        if self.plan is None and self._steps_begun == MEASURE_STEP:
            self._probe = StepMemoryProbe(model, self.reader)

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self._probe is not None:
            self._probe.mark_backward_end()

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self._probe is None:
            return
        reading, self._probe = self._probe.close(), None
        # Joined before the reduce: a rank raising alone would strand its peers in it.
        reject_across_ranks(
            None if reading is not None else "no checkpointed layer recomputed in the measured step",
            "The checkpointing plan's measurement",
        )
        world = step_memory_across_ranks(reading)
        budget = plan_budget_bytes(world, self.total_device_bytes, self.context.ep_group_size)
        every_n, predicted = resolve_policy(world, self.context.num_layers, budget, self.floor_index)
        self.plan = GradientCheckpointingPlan(every_n_layers=every_n, fingerprint=self.context.fingerprint)
        agree_plan(self.plan)
        apply_checkpointing_policy(model, every_n)
        save_gradient_checkpointing_plan(args.output_dir, self.plan)
        if is_global_main_process():
            gib = 2**30
            floor = (
                f", floored at every_n_layers={candidate_policies(self.context.num_layers)[self.floor_index]}"
                if self.floor_index
                else ""
            )
            logger.info(
                f"Checkpointing plan at step {state.global_step}: every_n_layers={every_n} (0 = off{floor}), "
                f"predicted peak {predicted / gib:.2f} GiB allocated against a {budget / gib:.2f} GiB budget (fully "
                f"checkpointed: peak {world.peak / gib:.2f} GiB, reserved {world.reserved_peak / gib:.2f} GiB, one "
                f"layer's activations {world.layer_recompute_bytes / gib:.3f} GiB)."
            )

    def on_train_end(self, args, state, control, **kwargs):
        if self.plan is not None:
            save_gradient_checkpointing_plan(args.output_dir, replace(self.plan, finished=True))


def build_gradient_checkpointing_plan_callback(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    packed_rows: bool,
    multimodal_rows: bool,
) -> GradientCheckpointingPlanCallback:
    """COLLECTIVE: the callback, floored by the record in ``output_dir`` and budgeted on the world's smallest device.
    Raises ``ValueError`` with every reason the run cannot take a plan, and on every rank when fingerprints differ."""
    if not torch.cuda.is_available():
        raise ValueError("gradient_checkpointing_plan: auto measures CUDA allocator readings and needs a GPU.")
    context = build_plan_context(
        training_config,
        model,
        parallelism_config,
        trainer_cls,
        packed_rows=packed_rows,
        multimodal_rows=multimodal_rows,
    )
    reject_unplannable_run(context)
    # The world MIN: one GPU model can report different totals (ECC mode, driver reservations).
    total_device_bytes = rank_min([torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory])[0]
    fingerprint = build_plan_fingerprint(
        training_config,
        model,
        parallelism_config,
        num_layers=context.num_layers,
        total_device_bytes=total_device_bytes,
    )
    context = replace(context, fingerprint=fingerprint)
    reject_divergent_settings(
        fingerprint,
        "The gradient-checkpointing plan's inputs",
        "gradient_checkpointing_plan: auto plans one policy for every rank; set it to off on a mixed cluster.",
    )
    floor_index = restore_recompute_floor(training_config.output_dir, fingerprint, context.num_layers)
    return GradientCheckpointingPlanCallback(context, total_device_bytes=total_device_bytes, floor_index=floor_index)


def selective_reading_across_ranks(
    reading: StepProbeReading | None,
    layer_kinds: list[str],
    *,
    local_total_device_bytes: int,
    max_possible_tokens: int | None,
) -> tuple[StepMemory, dict[str, LayerKindStats], int] | None:
    """COLLECTIVE, one all-reduce: scale each rank's reading to ``max_possible_tokens`` locally, then reduce step
    peaks, per-kind recompute costs and device memory across the world. Returns ``None`` on every rank if any rank
    lacked a complete reading."""
    sorted_kinds = sorted(set(layer_kinds))
    complete = reading is not None and all(k in reading.kind_stats for k in sorted_kinds)
    if complete:
        scaled_step, scaled_kinds = scale_reading_for_max_tokens(
            reading.step,
            layer_kinds,
            reading.kind_stats,
            probed_tokens=reading.probed_tokens,
            max_possible_tokens=max_possible_tokens,
        )
        frag_slack = max(scaled_step.reserved_peak - scaled_step.peak, 0)
        payload = [
            0,
            scaled_step.peak,
            scaled_step.head_phase_peak,
            scaled_step.backward_peak,
            scaled_step.layer_recompute_bytes,
            -scaled_step.layer_input_bytes,
            frag_slack,
            scaled_step.non_torch_bytes,
            -local_total_device_bytes,
        ]
        for kind in sorted_kinds:
            stats = scaled_kinds[kind]
            payload.extend(
                (stats.recompute_bytes, -stats.input_bytes, int(round(stats.recompute_time_ms * TIME_US_SCALE)))
            )
    else:
        payload = [1] + [0] * (8 + 3 * len(sorted_kinds))

    reduced = rank_max(payload)
    if reduced[0] > 0:
        return None
    peak, head, backward, recompute, neg_input, world_frag, non_torch, neg_total = reduced[1:9]
    reserved = peak + world_frag
    world_step = StepMemory(peak, head, backward, recompute, -neg_input, reserved, non_torch)
    world_kinds: dict[str, LayerKindStats] = {}
    offset = 9
    for kind in sorted_kinds:
        k_recompute, k_neg_input, k_time_us = reduced[offset : offset + 3]
        world_kinds[kind] = LayerKindStats(
            recompute_bytes=k_recompute,
            input_bytes=-k_neg_input,
            recompute_time_ms=k_time_us / TIME_US_SCALE,
        )
        offset += 3
    return world_step, world_kinds, -neg_total


class SelectiveGradientCheckpointingCallback(TrainerCallback):
    """Automatic layer-type-aware selective activation checkpointing: probes step :data:`MEASURE_STEP` fully
    checkpointed, ranks layer kinds by compute saved per byte, agrees a deterministic per-layer mask across all ranks,
    and removes all probe hooks before step 3."""

    def __init__(
        self,
        *,
        ep_group_size: int,
        max_possible_tokens: int | None,
        total_device_bytes: int | None = None,
        reader: MemoryReader = CUDA_MEMORY,
        timer: RecomputeTimer | None = CUDA_TIMER,
    ):
        self.ep_group_size = ep_group_size
        self.max_possible_tokens = max_possible_tokens
        self.total_device_bytes = total_device_bytes
        self.reader = reader
        self.timer = timer
        self.checkpointed_mask: list[bool] | None = None
        self.predicted_peak_bytes: int | None = None
        self.budget_bytes: int | None = None
        self.world_kind_stats: dict[str, LayerKindStats] | None = None
        self._steps_begun = 0
        self._probe: StepMemoryProbe | None = None
        self._done = False

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        if self._done:
            return
        self._steps_begun += 1
        max_steps = getattr(state, "max_steps", 0) or 0
        if 0 < max_steps <= MEASURE_STEP:
            self._done = True
            return
        if self._steps_begun == MEASURE_STEP:
            layers = plan_layers(model) if model is not None else []
            if not layers or not any(getattr(layer, "gradient_checkpointing", False) for layer in layers):
                self._done = True
                return
            self._probe = StepMemoryProbe(model, self.reader, timer=self.timer)

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self._probe is not None:
            self._probe.mark_backward_end()

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self._probe is None:
            return
        reading, self._probe = self._probe.close_detailed(), None
        self._done = True
        layers = plan_layers(model) if model is not None else []
        if not layers:
            return
        layer_kinds = [layer_kind(layer) for layer in layers]
        local_total = (
            self.total_device_bytes
            if self.total_device_bytes is not None
            else torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
        )
        reduced = selective_reading_across_ranks(
            reading,
            layer_kinds,
            local_total_device_bytes=local_total,
            max_possible_tokens=self.max_possible_tokens,
        )
        if reduced is None:
            if is_global_main_process():
                logger.info(
                    "Automatic selective checkpointing skipped at step %d: incomplete layer recompute reading.",
                    state.global_step,
                )
            return
        world_step, world_kinds, world_total = reduced
        budget = selective_budget_bytes(world_step, world_total, self.ep_group_size)
        mask, predicted = resolve_selective_mask(world_step, layer_kinds, world_kinds, budget)
        reject_divergent_settings(
            {"checkpointed_mask": mask},
            "The selective gradient-checkpointing mask",
            "Set HALO_AUTO_SELECTIVE_GC=0 to disable automatic selective checkpointing.",
        )
        checkpointed = apply_checkpointing_mask(model, mask)
        self.checkpointed_mask = mask
        self.predicted_peak_bytes = predicted
        self.budget_bytes = budget
        self.world_kind_stats = world_kinds
        if is_global_main_process():
            gib, mib = 2**30, 2**20
            by_kind = []
            for kind in sorted(set(layer_kinds)):
                total_k = sum(1 for lk in layer_kinds if lk == kind)
                kept_k = sum(1 for lk, ckpt in zip(layer_kinds, mask, strict=True) if lk == kind and ckpt)
                stats = world_kinds[kind]
                by_kind.append(
                    f"{kind}={kept_k}/{total_k} ckpt ({stats.extra_bytes / mib:.1f} MiB, {stats.recompute_time_ms:.2f} ms)"
                )
            logger.info(
                f"Selective checkpointing at step {state.global_step}: {checkpointed}/{len(mask)} layers checkpointed "
                f"[{', '.join(by_kind)}]; predicted peak {predicted / gib:.2f} GiB vs {budget / gib:.2f} GiB budget "
                f"(full-GC peak {world_step.peak / gib:.2f} GiB, reserved {world_step.reserved_peak / gib:.2f} GiB)."
            )


def maybe_build_auto_selective_gc_callback(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    *,
    gradient_checkpointing: bool,
    gradient_checkpointing_kwargs: dict | None,
    multimodal_rows: bool,
    has_explicit_plan_callback: bool,
    trains_on_generated_rollouts: bool = False,
) -> SelectiveGradientCheckpointingCallback | None:
    """Return a :class:`SelectiveGradientCheckpointingCallback` when automatic selective GC applies to this SFT run,
    else ``None``. Runs no collective."""
    if not auto_selective_gc_enabled() or not torch.cuda.is_available():
        return None
    if has_explicit_plan_callback or not gradient_checkpointing or trains_on_generated_rollouts:
        return None
    gc_kwargs = gradient_checkpointing_kwargs or {}
    if "every_n_layers" in gc_kwargs or bool(gc_kwargs.get("offload", False)):
        return None
    if parallelism_config.pp_size > 1:
        return None
    if bool(getattr(training_config, "torch_compile", False)) or bool(
        getattr(training_config, "auto_find_batch_size", False)
    ):
        return None
    if multimodal_rows:
        return None
    base_model = base_transformers_model(model)
    if base_model is None or is_looped(getattr(base_model, "config", None)):
        return None
    if not plan_layers(model):
        return None
    max_length = getattr(training_config, "max_length", None)
    if not max_length or max_length <= 0:
        return None
    batch_size = max(int(getattr(training_config, "per_device_train_batch_size", 1)), 1)
    max_possible_tokens = int(max_length) * batch_size // max(parallelism_config.cp_size, 1)
    return SelectiveGradientCheckpointingCallback(
        ep_group_size=parallelism_config.ep_group_size,
        max_possible_tokens=max_possible_tokens,
    )
