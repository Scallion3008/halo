"""The gradient-checkpointing plan: which text decoder layers a run checkpoints, chosen from one fully checkpointed
step. Policies replay the same forward, so losses and gradients match full checkpointing on deterministic kernels."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model

RUN_PLAN_VERSION = 1
CHECKPOINTING_OFF = 0
# Device share a prediction may fill. Dropless EP routing moves the hot rank's receive count from step to
# step, so an EP group plans with more headroom than its measured step showed.
DENSE_BUDGET_FRACTION = 0.85
EP_BUDGET_FRACTION = 0.75
# Target total device-memory share (allocated + caching-allocator fragmentation slack + non-torch buffers)
# for automatic layer-type-aware selective checkpointing (enabled by default under gradient_checkpointing=True).
# Fragmentation slack (reserved_peak - peak) is subtracted additively rather than multiplied across the entire
# budget, because un-checkpointed activations are long-lived LIFO buffers; the remaining 10% (dense) / 12% (EP)
# of device HBM stays free for step-to-step dropless EP routing skew and allocator reserve drift.
SELECTIVE_DENSE_BUDGET_FRACTION = 0.90
SELECTIVE_EP_BUDGET_FRACTION = 0.88
# Probed-to-max token ratio above which fixed-length and packed runs need no length-scaling inflation.
PROBED_TOKEN_FULL_RATIO = 0.95
PLAN_OFF_REMEDY = (
    "Set gradient_checkpointing_plan: off (with gradient_checkpointing_kwargs.every_n_layers for a fixed policy)"
)


@dataclass(frozen=True)
class StepMemory:
    """Bytes. ``head_phase_peak`` is the peak before the first backward recompute, ``backward_peak`` before the
    optimizer step; ``layer_recompute_bytes`` is what one layer's recompute leaves allocated (its uncheckpointed saved
    set) and ``non_torch_bytes`` the memory outside the allocator (CUDA context, DeepEP and NCCL buffers)."""

    peak: int
    head_phase_peak: int
    backward_peak: int
    layer_recompute_bytes: int
    layer_input_bytes: int
    reserved_peak: int
    non_torch_bytes: int


@dataclass(frozen=True)
class LayerKindStats:
    """Per-layer-kind recompute measurement from one fully checkpointed step: ``recompute_bytes`` is the live delta
    left by one layer's recompute, ``input_bytes`` its checkpoint input size, and ``recompute_time_ms`` its mean
    recompute duration in milliseconds."""

    recompute_bytes: int
    input_bytes: int
    recompute_time_ms: float

    @property
    def extra_bytes(self) -> int:
        return max(self.recompute_bytes - self.input_bytes, 0)


@dataclass(frozen=True)
class PlanContext:
    """The rank-uniform facts the refusal rules read, and the fingerprint a recorded plan is valid for."""

    num_layers: int
    gradient_checkpointing: bool
    every_n_layers_configured: bool
    offload: bool
    pp_size: int
    torch_compile: bool
    trains_on_generated_rollouts: bool
    auto_find_batch_size: bool
    packed_rows: bool
    multimodal_rows: bool
    ep_group_size: int
    looped_layers: bool
    fingerprint: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GradientCheckpointingPlan:
    every_n_layers: int
    fingerprint: dict[str, Any]
    finished: bool = False
    version: int = RUN_PLAN_VERSION


def refusal_reasons(ctx: PlanContext) -> list[str]:
    reasons = []
    if not ctx.gradient_checkpointing:
        reasons.append("gradient_checkpointing is off: there is no recompute to relax")
    if ctx.num_layers == 0:
        reasons.append(
            "the text decoder layers are not GradientCheckpointingLayer (the model checkpoints at the model level), "
            "so no per-layer policy applies"
        )
    if ctx.every_n_layers_configured:
        reasons.append("gradient_checkpointing_kwargs sets every_n_layers: an explicit policy is never overridden")
    if ctx.offload:
        reasons.append("activation offload holds the checkpoints on the host, so device readings do not price them")
    if ctx.pp_size > 1:
        reasons.append(
            "pipeline parallelism: a stage holds one activation set per in-flight microbatch, so one step's "
            "reading prices no schedule position, and the stage builder owns its checkpointing"
        )
    if ctx.torch_compile:
        reasons.append("torch_compile: flipping a layer's checkpointing retraces its graph on every rank")
    if ctx.trains_on_generated_rollouts:
        reasons.append(
            "the trainer re-enables checkpointing around each generation (TRL), which resets every layer's flag"
        )
    if ctx.auto_find_batch_size:
        reasons.append(
            "auto_find_batch_size answers an OOM by halving the batch mid-run, under a plan measured for the full one"
        )
    if not ctx.packed_rows:
        reasons.append(
            "the collator does not pack the rows, so micro-batches vary in token count and the measured step need "
            "not be the largest (SFT packs them under packing: true or from a corpus pre-processed packed)"
        )
    if ctx.multimodal_rows:
        reasons.append("multimodal rows: vision activations do not scale with the measured text shape")
    if ctx.looped_layers:
        reasons.append(
            "the model loops some of its layers (Inkling-2-Mini): an unchecked looped layer keeps one activation set "
            "per pass, where the plan prices one per layer"
        )
    return reasons


def reject_unplannable_run(ctx: PlanContext) -> None:
    reasons = refusal_reasons(ctx)
    if reasons:
        raise ValueError(
            f"gradient_checkpointing_plan: auto is refused for this run: {'; '.join(reasons)}. {PLAN_OFF_REMEDY}, "
            "or change what a reason names."
        )


def checkpointed_layer_count(num_layers: int, every_n_layers: int) -> int:
    """Under transformers' ``index % k == 0`` rule; 0 for off."""
    if every_n_layers == CHECKPOINTING_OFF:
        return 0
    return -(-num_layers // every_n_layers)


def predict_peak(step: StepMemory, num_layers: int, every_n_layers: int) -> int:
    """A layer that stops being checkpointed holds ``layer_recompute_bytes - layer_input_bytes`` more through the
    forward and the backward, and with no layer checkpointed the backward loses its recompute; the optimizer phase,
    after the activations are freed, is the same under every policy."""
    checkpointed = checkpointed_layer_count(num_layers, every_n_layers)
    extra = (num_layers - checkpointed) * (step.layer_recompute_bytes - step.layer_input_bytes)
    head_phase = step.head_phase_peak + extra
    backward = step.backward_peak + extra - (step.layer_recompute_bytes if checkpointed == 0 else 0)
    return max(head_phase, backward, step.peak)


def candidate_policies(num_layers: int) -> list[int]:
    """From least to most recompute. Every step checkpoints more layers than the last, so a restart whose floor rises
    one step (:func:`recompute_floor_index`) always moves activations into recompute."""
    policies, checkpointed = [CHECKPOINTING_OFF], 0
    for k in (8, 4, 3, 2):
        count = checkpointed_layer_count(num_layers, k)
        if k <= num_layers and count > checkpointed:
            policies.append(k)
            checkpointed = count
    return [*policies, 1]


def plan_budget_bytes(step: StepMemory, total_device_bytes: int, ep_group_size: int) -> int:
    """The budget fraction net of the memory outside the allocator, scaled by the measured allocated-to-reserved ratio,
    since the device holds what the allocator reserves, fragmentation included."""
    fraction = EP_BUDGET_FRACTION if ep_group_size > 1 else DENSE_BUDGET_FRACTION
    device_share = int(total_device_bytes * fraction) - step.non_torch_bytes
    return device_share * step.peak // max(step.reserved_peak, step.peak)


def resolve_policy(step: StepMemory, num_layers: int, budget_bytes: int, floor_index: int = 0) -> tuple[int, int]:
    """The least-recompute policy from ``floor_index`` on whose predicted peak fits, with that prediction."""
    for k in candidate_policies(num_layers)[floor_index:]:
        predicted = predict_peak(step, num_layers, k)
        if predicted <= budget_bytes or k == 1:
            return k, predicted
    raise AssertionError("unreachable: full checkpointing is always a candidate")


def fingerprint_mismatches(saved: dict[str, Any], live: dict[str, Any]) -> list[str]:
    return [
        f"{key}: saved={saved.get(key, '<absent>')!r} live={live.get(key, '<absent>')!r}"
        for key in sorted(set(saved) | set(live))
        if saved.get(key) != live.get(key)
    ]


def recompute_floor_index(
    record: GradientCheckpointingPlan | None, fingerprint: dict[str, Any], num_layers: int
) -> int:
    """One step more recompute than a plan the previous run ended before finishing on (an OOM, a crash or a
    preemption), so a plan never replays into the same OOM. 0 without a record for these inputs or a finished run."""
    if record is None or record.finished or fingerprint_mismatches(record.fingerprint, fingerprint):
        return 0
    policies = candidate_policies(num_layers)
    if record.every_n_layers not in policies:
        raise ValueError(
            f"The checkpointing plan record names every_n_layers={record.every_n_layers}, not one of the policies "
            f"{policies} the plan chooses from for {num_layers} layers."
        )
    return min(policies.index(record.every_n_layers) + 1, len(policies) - 1)


def plan_layers(model: torch.nn.Module) -> list[GradientCheckpointingLayer]:
    """The text decoder list, or none when its layers are not all ``GradientCheckpointingLayer``. A multimodal
    checkpoint's vision blocks keep their flags, as a text run never calls them."""
    backbone = backbone_with_layers(base_transformers_model(model))
    layers = list(decoder_layers(backbone)) if backbone is not None else []
    return layers if all(isinstance(layer, GradientCheckpointingLayer) for layer in layers) else []


def apply_checkpointing_policy(model: torch.nn.Module, every_n_layers: int) -> int:
    """Only the flags move, as ``gradient_checkpointing_disable``/``enable`` would replace the installed scoped
    checkpoint function. Returns the count checkpointed."""
    layers = plan_layers(model)
    if not layers:
        raise RuntimeError(
            f"{type(model).__name__} has no text decoder GradientCheckpointingLayer to set a policy on."
        )
    mask = [every_n_layers != CHECKPOINTING_OFF and index % every_n_layers == 0 for index in range(len(layers))]
    return apply_checkpointing_mask(model, mask)


def layer_kind(layer: torch.nn.Module) -> str:
    """Architectural block kind of a text decoder layer: reads ``block_type``, ``layer_type`` or ``attention_type``
    when present (e.g. ``linear_attention``/``full_attention``/``moe`` on Nemotron-H), falling back to the layer and
    MLP class names so dense-first/MoE-rest backbones stay distinct."""
    for attr in ("block_type", "layer_type", "attention_type"):
        kind = getattr(layer, attr, None)
        if isinstance(kind, str) and kind:
            return kind
    mlp = getattr(layer, "mlp", None)
    if mlp is not None:
        return f"{type(layer).__name__}:{type(mlp).__name__}"
    return type(layer).__name__


def selective_budget_bytes(step: StepMemory, total_device_bytes: int, ep_group_size: int) -> int:
    """Allocated-memory budget for automatic selective checkpointing.

    Subtracts ``non_torch_bytes`` and observed caching-allocator fragmentation slack (``reserved_peak - peak``)
    additively from ``total_device_bytes * fraction`` so long-lived un-checkpointed activations are not
    double-taxed by the full-GC ``peak / reserved_peak`` ratio while guaranteeing
    ``step.reserved_peak + non_torch_bytes >= total_device_bytes * fraction`` leaves zero headroom.
    """
    fraction = SELECTIVE_EP_BUDGET_FRACTION if ep_group_size > 1 else SELECTIVE_DENSE_BUDGET_FRACTION
    reserved_budget = int(total_device_bytes * fraction) - step.non_torch_bytes
    frag_slack = max(step.reserved_peak - step.peak, 0)
    return max(reserved_budget - frag_slack, 0)


def scale_reading_for_max_tokens(
    step: StepMemory,
    layer_kinds: list[str],
    kind_stats: dict[str, LayerKindStats],
    *,
    probed_tokens: int,
    max_possible_tokens: int | None,
) -> tuple[StepMemory, dict[str, LayerKindStats]]:
    """Scale activation readings up when the probed micro-batch was shorter than the config's ``max_possible_tokens``.
    Fixed-length and packed runs at or above :data:`PROBED_TOKEN_FULL_RATIO` pass through untouched."""
    if not max_possible_tokens or probed_tokens <= 0:
        return step, kind_stats
    if probed_tokens >= PROBED_TOKEN_FULL_RATIO * max_possible_tokens:
        return step, kind_stats
    scale = max_possible_tokens / probed_tokens
    scaled_kinds = {
        kind: LayerKindStats(
            recompute_bytes=math.ceil(stats.input_bytes * scale) + math.ceil(stats.extra_bytes * scale),
            input_bytes=math.ceil(stats.input_bytes * scale),
            recompute_time_ms=stats.recompute_time_ms * scale,
        )
        for kind, stats in kind_stats.items()
    }
    total_inputs = sum(kind_stats[k].input_bytes for k in layer_kinds if k in kind_stats)
    baseline_growth = math.ceil((scale - 1.0) * (total_inputs + step.layer_recompute_bytes))
    head = step.head_phase_peak + baseline_growth
    backward = step.backward_peak + baseline_growth
    peak = max(step.peak, head, backward)
    reserved = math.ceil(peak * step.reserved_peak / max(step.peak, 1))
    scaled_step = StepMemory(
        peak=peak,
        head_phase_peak=head,
        backward_peak=backward,
        layer_recompute_bytes=max((s.recompute_bytes for s in scaled_kinds.values()), default=step.layer_recompute_bytes),
        layer_input_bytes=min((s.input_bytes for s in scaled_kinds.values()), default=step.layer_input_bytes),
        reserved_peak=max(reserved, peak),
        non_torch_bytes=step.non_torch_bytes,
    )
    return scaled_step, scaled_kinds


def predict_peak_for_mask(
    step: StepMemory,
    layer_kinds: list[str],
    kind_stats: dict[str, LayerKindStats],
    checkpointed_mask: list[bool],
) -> int:
    """Predicted peak allocated bytes when layers with ``checkpointed_mask[i]`` stay checkpointed."""
    if len(checkpointed_mask) != len(layer_kinds):
        raise ValueError(
            f"checkpointed_mask has {len(checkpointed_mask)} entries for {len(layer_kinds)} layers."
        )
    extra_all = sum(
        kind_stats[kind].extra_bytes
        for kind, is_ckpt in zip(layer_kinds, checkpointed_mask, strict=True)
        if not is_ckpt and kind in kind_stats
    )
    head_phase = step.head_phase_peak + extra_all
    # At any layer i in backward (checkpointed or un-checkpointed), layers k > i have already freed their saved
    # activations and layer i's own activations match its full-GC recompute set, so net extra live activations at
    # layer i are at most sum(extra[k] for k < i if not ckpt[k]), maximized at i = len(layer_kinds) - 1.
    extra_below_last = sum(
        kind_stats[kind].extra_bytes
        for kind, is_ckpt in zip(layer_kinds[:-1], checkpointed_mask[:-1], strict=True)
        if not is_ckpt and kind in kind_stats
    )
    backward = step.backward_peak + extra_below_last
    return max(head_phase, backward, step.peak)


def _evenly_spaced_indices(indices: list[int], count: int) -> list[int]:
    """Pick ``count`` evenly spaced entries from ``indices``, anchored at the tail so freed-first layers are chosen."""
    total = len(indices)
    if count <= 0:
        return []
    if count >= total:
        return list(indices)
    return sorted(indices[total - 1 - (j * total) // count] for j in range(count))


def resolve_selective_mask(
    step: StepMemory,
    layer_kinds: list[str],
    kind_stats: dict[str, LayerKindStats],
    budget_bytes: int,
) -> tuple[list[bool], int]:
    """Greedy compute-per-byte selection of layers to un-checkpoint within ``budget_bytes``.
    Returns ``(checkpointed_mask, predicted_peak)`` where ``True`` keeps a layer checkpointed."""
    num_layers = len(layer_kinds)
    if num_layers == 0 or step.peak > budget_bytes:
        return [True] * num_layers, step.peak
    measured_kinds = sorted({k for k in layer_kinds if k in kind_stats})
    if not measured_kinds:
        return [True] * num_layers, step.peak
    if len(measured_kinds) == len(set(layer_kinds)):
        all_off = [False] * num_layers
        pred_off = predict_peak_for_mask(step, layer_kinds, kind_stats, all_off)
        if pred_off <= budget_bytes:
            return all_off, pred_off

    ordered_kinds = sorted(
        measured_kinds,
        key=lambda k: (
            kind_stats[k].recompute_time_ms / max(kind_stats[k].extra_bytes, 1),
            -kind_stats[k].extra_bytes,
            k,
        ),
        reverse=True,
    )
    mask = [True] * num_layers
    for kind in ordered_kinds:
        indices = [i for i, lk in enumerate(layer_kinds) if lk == kind]
        for count in range(len(indices), 0, -1):
            trial = list(mask)
            for idx in _evenly_spaced_indices(indices, count):
                trial[idx] = False
            if predict_peak_for_mask(step, layer_kinds, kind_stats, trial) <= budget_bytes:
                mask = trial
                break
    return mask, predict_peak_for_mask(step, layer_kinds, kind_stats, mask)


def apply_checkpointing_mask(model: torch.nn.Module, checkpointed_mask: list[bool]) -> int:
    """Only the per-layer ``gradient_checkpointing`` flags move, preserving the installed scoped checkpoint function.
    Returns the count left checkpointed."""
    layers = plan_layers(model)
    if not layers:
        raise RuntimeError(
            f"{type(model).__name__} has no text decoder GradientCheckpointingLayer to set a policy on."
        )
    if len(checkpointed_mask) != len(layers):
        raise ValueError(
            f"Checkpointing mask has {len(checkpointed_mask)} entries for {len(layers)} text decoder layers."
        )
    for layer, checkpointed in zip(layers, checkpointed_mask, strict=True):
        layer.gradient_checkpointing = bool(checkpointed)
    return sum(layer.gradient_checkpointing for layer in layers)
