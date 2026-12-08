"""MoE load-distribution metrics (``moe/*``). A forward hook counts each router's own selection, since a balancing bias
or group-limited routing moves it away from ``topk(router_logits)``. Asking for metrics does not turn
``output_router_logits`` on by itself: that also couples the aux loss into the loss."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from functools import partial

import torch
import torch.distributed as dist
from transformers import TrainerCallback

from halo.checkpoint.format import MOE_EXPERT_TOKEN_COUNTS_FILE
from halo.hardware import current_device
from halo.kernels.histogram import accumulate_bincount, bincount_into, bincount_rows_into, sync_free_bincount
from halo.log import warn_once
from halo.models.gradient_checkpointing import counts_toward_expert_load
from halo.models.introspection.config_access import (
    get_config_field,
    set_config_field_run_scoped,
)
from halo.models.introspection.loops import module_calls
from halo.models.moe.balancing import resolve_expert_load_weights
from halo.models.moe.router_logits import ROUTER_LOGITS_KEY, DeclaredRouter, declared_routers, router_logits_forced_off
from halo.runtime.collectives import combine_across_ranks
from halo.runtime.consensus import rank_max
from halo.runtime.ranks import get_global_world_size, has_process_group, is_global_main_process

logger = logging.getLogger(__name__)

# The schema of MOE_EXPERT_TOKEN_COUNTS_FILE, raised on any change a reader has to branch on.
RUN_COUNTS_FORMAT = 1


def compute_moe_load_metrics(
    counts: torch.Tensor,
    exclude_last_slot: bool = False,
) -> dict[str, float]:
    """Summarize ``[num_layers, num_experts]`` token totals, already all-reduced if distributed; ``exclude_last_slot``
    drops a router's trailing discard slot (Zaya)."""
    return _load_metrics(_load_metric_values(counts, exclude_last_slot).tolist(), counts.shape[0])


def _load_metric_values(counts: torch.Tensor, exclude_last_slot: bool) -> torch.Tensor:
    """:func:`compute_moe_load_metrics`' six scalars as one device tensor, in :func:`_load_metrics`' order."""
    if exclude_last_slot and counts.shape[-1] > 1:
        counts = counts[:, :-1]

    counts = counts.to(torch.float32)
    per_layer_totals = counts.sum(dim=-1, keepdim=True).clamp(min=1.0)
    load_fracs = counts / per_layer_totals
    e_eff = load_fracs.shape[-1]
    uniform = 1.0 / max(e_eff, 1)

    per_layer_max = load_fracs.max(dim=-1).values / uniform
    per_layer_min = load_fracs.min(dim=-1).values / uniform
    per_layer_mean = load_fracs.mean(dim=-1)
    per_layer_std = load_fracs.std(dim=-1, unbiased=False)
    per_layer_cv = per_layer_std / per_layer_mean.clamp(min=1e-9)
    per_layer_dead = (counts == 0).float().mean(dim=-1)

    # One device-to-host read for all six scalars.
    return torch.stack(
        (
            per_layer_max.mean(),
            per_layer_min.mean(),
            per_layer_cv.mean(),
            per_layer_dead.mean(),
            per_layer_max[0],
            per_layer_max[-1],
        )
    )


def _load_metrics(values: Sequence[float], num_layers: int) -> dict[str, float]:
    load_max, load_min, load_cv, dead_frac, load_max_first, load_max_last = values
    return {
        "moe/load_max": load_max,
        "moe/load_min": load_min,
        "moe/load_cv": load_cv,
        "moe/dead_frac": dead_frac,
        "moe/load_max_first": load_max_first,
        "moe/load_max_last": load_max_last,
        "moe/num_layers": float(num_layers),
    }


def _extract_router_logits(output) -> tuple[torch.Tensor, ...] | None:
    router_logits = getattr(output, ROUTER_LOGITS_KEY, None)
    if router_logits is None and isinstance(output, dict):
        router_logits = output.get(ROUTER_LOGITS_KEY)
    if router_logits is None:
        return None
    if isinstance(router_logits, torch.Tensor):
        return (router_logits,)
    out = tuple(t for t in router_logits if isinstance(t, torch.Tensor) and t.ndim >= 2)
    return out if out else None


def _selected_experts(router_output, logits_index: int) -> torch.Tensor | None:
    """The expert ids a router selected, or None if it returns logits alone: the integer tensor sharing the logits'
    token dimensions with a narrower trailing one (``[*tokens, top_k]``), at any position."""
    if not isinstance(router_output, (tuple, list)) or not 0 <= logits_index < len(router_output):
        return None
    logits = router_output[logits_index]
    if not isinstance(logits, torch.Tensor):
        return None
    for position, item in enumerate(router_output):
        if position == logits_index or not isinstance(item, torch.Tensor):
            continue
        if item.dtype.is_floating_point or item.dtype == torch.bool or item.dtype.is_complex:
            continue
        if item.ndim == logits.ndim and item.shape[:-1] == logits.shape[:-1] and item.shape[-1] <= logits.shape[-1]:
            return item
    return None


def merge_stage_counts(
    stages: list[list[list[int]] | None], *, token_replicas: int, resumed: list[list[int]] | None
) -> list[list[int]]:
    """Every PP stage's reduced ``[num_layers, num_experts]`` totals, gathered in rank order and so in stage order, as
    one list of layers. A stage's sum holds each token once per rank that routed it, ``token_replicas`` times, which is
    divided out. ``resumed`` adds the totals a resumed checkpoint carried."""
    layers = [layer for stage in stages if stage is not None for layer in stage]
    if token_replicas > 1:
        uneven = sum(count % token_replicas != 0 for layer in layers for count in layer)
        if uneven:
            # Partners routing the same tokens should pick the same experts; a tie broken differently shows here.
            logger.warning(
                f"{uneven} per-expert totals are not a multiple of the {token_replicas} ranks routing each token, so "
                f"partner ranks routed the same tokens differently; {MOE_EXPERT_TOKEN_COUNTS_FILE} rounds them."
            )
        layers = [[(count + token_replicas // 2) // token_replicas for count in layer] for layer in layers]
    if resumed is None:
        return layers
    if not layers:
        return [list(layer) for layer in resumed]
    if [len(layer) for layer in layers] != [len(layer) for layer in resumed]:
        raise RuntimeError(
            f"The resumed {MOE_EXPERT_TOKEN_COUNTS_FILE} holds {len(resumed)} layers of "
            f"{sorted({len(layer) for layer in resumed})} experts, but this run routes {len(layers)} layers of "
            f"{sorted({len(layer) for layer in layers})}: the counts came from another model. Delete the file from "
            f"the checkpoint to count from the resume instead."
        )
    return [
        [new + old for new, old in zip(layer, prior, strict=True)]
        for layer, prior in zip(layers, resumed, strict=False)
    ]


def read_run_counts(path: str) -> dict:
    """Parse a saved ``moe_expert_token_counts.json`` and refuse a format this release does not read. The resume runs
    it inside its joined read, so a copy one node cannot read fails every rank, like a torn file."""
    with open(path) as handle:
        record = json.load(handle)
    version = record.get("format_version") if isinstance(record, dict) else None
    if version != RUN_COUNTS_FORMAT or not isinstance(record.get("counts"), list):
        raise ValueError(
            f"{MOE_EXPERT_TOKEN_COUNTS_FILE} has format_version {version!r}, and this release reads {RUN_COUNTS_FORMAT}."
        )
    return record


class MoELoadMetricsBase(TrainerCallback):
    """Base for callbacks deriving ``moe/*`` from per-expert load counters; a summary waits in ``_pending`` until the
    next ``on_log``. ``reduce_group`` (``None`` = world) narrows to the stage under PP, where a world reduce would
    blend stages holding different routers.

    Every step's counts also add into this rank's running int64 totals before the counters are zeroed, logged step or
    not. Those are reduced only when read (:meth:`run_counts_record`), which the trainer does at each checkpoint."""

    def __init__(self, exclude_last_slot: bool = False, log_every_n_steps: int = 1, top_k: int | None = None):
        if log_every_n_steps < 1:
            raise ValueError(f"log_every_n_steps must be >= 1, got {log_every_n_steps}")
        self.exclude_last_slot = bool(exclude_last_slot)
        self.log_every_n_steps = int(log_every_n_steps)
        self.top_k = top_k
        self.reduce_group: dist.ProcessGroup | None = None
        self._first_log = True
        self._pending: dict[str, float] = {}
        # This rank's routed slots per layer since the first counted step, and the record a resume carried.
        self._run_counts: list[torch.Tensor | None] = []
        # The int64 matrix whose rows ``_run_counts`` are, where every layer counted at once (``_count_step``'s matrix).
        self._run_matrix: torch.Tensor | None = None
        self._first_counted_step: int | None = None
        self._resumed: dict | None = None
        # Each counted layer's calls per forward where a looped model calls one more than once, else None.
        self._layer_passes: list[int] | None = None

    def _record_layer_passes(self, model, modules) -> None:
        """A looped layer's router runs once per pass and its counts add every pass, so the record names the passes
        beside them (``passes_per_layer``) rather than divide them out."""
        calls = module_calls(model)
        passes = [calls.get(id(module), 1) for module in modules]
        self._layer_passes = passes if any(count > 1 for count in passes) else None

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None and self._pending:
            logs.update(self._pending)
            self._pending = {}

    def _count_step(
        self, global_step: int, per_layer: Sequence[torch.Tensor | None], matrix: torch.Tensor | None = None
    ) -> None:
        """Add a step's counts into the running totals. Local and int64: a step adds no collective, and a long run's
        totals stay exact. ``matrix``, where given, holds every entry of ``per_layer`` as its rows, none ``None``: the
        same rounding and adds then run over the whole matrix in three launches instead of three per layer."""
        if self._first_counted_step is None:
            self._first_counted_step = int(global_step)
        if len(self._run_counts) < len(per_layer):
            self._run_counts.extend([None] * (len(per_layer) - len(self._run_counts)))
        if matrix is not None and self._count_matrix_step(matrix):
            return
        for position, counts in enumerate(per_layer):
            if counts is None:
                continue
            # Integer-valued: a tree-packed row's token weights are example counts.
            counts = counts.detach().round().to(torch.int64)
            total = self._run_counts[position]
            self._run_counts[position] = counts if total is None else total.add_(counts)

    def _count_matrix_step(self, matrix: torch.Tensor) -> bool:
        """:meth:`_count_step` over a whole ``[layers, experts]`` matrix; False, counting nothing, where the totals are
        not all the rows of one matrix of its shape or all still ``None``."""
        run = self._run_matrix
        if len(self._run_counts) != matrix.shape[0]:
            return False
        if run is not None and run.shape == matrix.shape:
            run.add_(matrix.detach().round().to(torch.int64))
            return True
        if any(total is not None for total in self._run_counts):
            return False
        self._run_matrix = matrix.detach().round().to(torch.int64)
        self._run_counts = list(self._run_matrix.unbind(0))
        return True

    def _leads_reduce_group(self) -> bool:
        if not has_process_group():
            return True
        group = self.reduce_group
        members = dist.get_process_group_ranks(group) if group is not None else range(dist.get_world_size())
        return dist.get_rank() == min(members)

    @torch.no_grad()
    def run_counts_record(self, global_step: int, token_replicas: int) -> dict | None:
        """COLLECTIVE (world). The whole model's routed token slots per layer and expert since the first counted step,
        a resumed checkpoint's included, the same on every rank; ``None`` where no rank counted any. Under PP each stage
        reduces its own layers, and one rank of each sends them to rank 0."""
        active = [counts for counts in self._run_counts if counts is not None]
        device = active[0].device if active else current_device()
        num_layers, width = rank_max(
            [len(self._run_counts), max((counts.numel() for counts in active), default=0)], group=self.reduce_group
        )
        totals = torch.zeros(num_layers, width, dtype=torch.int64, device=device)
        for position, counts in enumerate(self._run_counts):
            if counts is not None:
                totals[position, : counts.numel()] = counts
        # num_layers and width are agreed across the group, so every member skips or joins the reduce.
        if get_global_world_size() > 1 and totals.numel():
            dist.all_reduce(totals, op=dist.ReduceOp.SUM, group=self.reduce_group)
        payload = totals.tolist() if totals.numel() and self._leads_reduce_group() else None
        resumed = None if self._resumed is None else self._resumed["counts"]
        layers = combine_across_ranks(
            payload,
            partial(merge_stage_counts, token_replicas=token_replicas, resumed=resumed),
            what=MOE_EXPERT_TOKEN_COUNTS_FILE,
        )
        if not layers:
            return None
        first_step = self._resumed["first_step"] if self._resumed is not None else self._first_counted_step
        record = {
            "format_version": RUN_COUNTS_FORMAT,
            "first_step": first_step,
            "last_step": int(global_step),
            "top_k": self.top_k,
            "discard_slot_last": self.exclude_last_slot,
            "counts": layers,
        }
        if self._layer_passes is not None and len(self._layer_passes) == len(layers):
            # A looped layer's row holds tokens x top_k x its passes.
            record["passes_per_layer"] = list(self._layer_passes)
        return record

    def restore_run_counts(self, record: dict | None) -> None:
        """Continue from a resumed checkpoint's record, as :func:`read_run_counts` checked it, or, where it holds none,
        count from the first step after the resume."""
        self._resumed = record
        self._run_counts = []
        self._run_matrix = None
        self._first_counted_step = None


class MoEMetricsCallback(MoELoadMetricsBase):
    """Expert-load metrics off the routers' forward hooks. ``topk`` is used only where a router exposes no selection
    and its logits must be re-ranked. Pass ``enable_router_logits`` only from a balancing mode that requires them: it
    costs a ``[B*S, num_experts]`` tensor per layer per forward and couples the aux loss into the loss."""

    def __init__(
        self,
        topk: int = 1,
        exclude_last_slot: bool = False,
        log_every_n_steps: int = 1,
        enable_router_logits: bool = False,
    ):
        if topk < 1:
            raise ValueError(f"topk must be >= 1, got {topk}")
        super().__init__(exclude_last_slot=exclude_last_slot, log_every_n_steps=log_every_n_steps, top_k=topk)
        self.topk = int(topk)
        self.enable_router_logits = bool(enable_router_logits)

        self._counters: list[torch.Tensor | None] = []
        # The routers' counters as rows of one fp32 ``[routers, experts]`` matrix, which the step end reads, reduces and
        # zeroes whole. ``_rows`` are the positions whose counter is its row; a router of another width keeps its own.
        self._count_matrix: torch.Tensor | None = None
        self._rows: set[int] = set()
        # Rows counted since the counters were last zeroed: a row's first count of a step scatters straight into it.
        self._counted: set[int] = set()
        # Matrix-row selections the hooks hand to the step's close, which scatters a whole forward's in one launch.
        self._deferred: list[tuple[int, torch.Tensor]] = []
        # The ``[routers, experts]`` count matrix every rank was found to hold, every router a row of it. From then on
        # the step closes behind the optimizer's kernels (``on_optimizer_step``) with no dims agreement, and its
        # summary, ``_pending_values``, is read only at the log.
        self._agreed_shape: tuple[int, int] | None = None
        self._closed_step: int | None = None
        self._pending_values: torch.Tensor | None = None
        self._hook_handles: list = []
        self._model_type: str | None = None
        self._warned_logits_only: set = set()
        self._warned_empty = False

    def on_train_begin(self, args, state, control, **kwargs):
        model = kwargs.get("model")
        if model is None:
            return
        cfg = getattr(model, "config", None)
        if cfg is None:
            if is_global_main_process():
                logger.warning("MoEMetricsCallback: model has no config; skipping wiring.")
            return
        if router_logits_forced_off(cfg):
            # Re-enabling here would undo the balancing strategy's decision to leave it off.
            if is_global_main_process():
                logger.warning(
                    "MoEMetricsCallback: output_router_logits is forced off by the moe_balancing "
                    "strategy for this model; skipping wiring (no moe/* metrics from this callback). "
                    "Use moe_balancing=bias_update for load metrics via BalancingBiasCallback."
                )
            return
        if not get_config_field(cfg, "output_router_logits", False):
            if not self.enable_router_logits:
                if is_global_main_process():
                    logger.info(
                        "MoEMetricsCallback: output_router_logits is off and no balancing mode requires "
                        "it, so no moe/* metrics are emitted (collecting them would add a "
                        "[B*S, num_experts] tensor per MoE layer per forward and feed the router aux "
                        "loss into the total loss). Set output_router_logits=true in model_init_kwargs "
                        "to opt in, or moe_balancing=aux_loss/bias_update for balancing plus metrics."
                    )
                return
            set_config_field_run_scoped(cfg, "output_router_logits", True)

        self._model_type = getattr(cfg, "model_type", type(cfg).__name__)
        # A second train() on the same callback would stack another hook per router and double every count.
        self._remove_hooks()
        routers = declared_routers(model)
        self._count_matrix, self._rows, self._counted = None, set(), set()
        self._deferred, self._agreed_shape, self._closed_step, self._pending_values = [], None, None, None
        if routers:
            self._counters = [None] * len(routers)
            self._record_layer_passes(model, [router.module for router in routers])
            self._hook_handles = [
                router.module.register_forward_hook(partial(self._router_hook, position, router))
                for position, router in enumerate(routers)
            ]
        else:
            self._hook_handles = [model.register_forward_hook(self._model_output_hook)]
        if is_global_main_process():
            source = f"{len(routers)} routers" if routers else "the model output's router_logits"
            logger.info(
                f"MoEMetricsCallback wired on {type(model).__name__} via {source} "
                f"(topk={self.topk}, exclude_last_slot={self.exclude_last_slot}, "
                f"log_every={self.log_every_n_steps})"
            )

    @torch.no_grad()
    def on_optimizer_step(self, args, state, control, **kwargs):
        """Close the step, once the count matrix is agreed, while the device still runs the optimizer: the reduce and
        the summary are launched behind its kernels, and nothing reads the device before the log."""
        if self._agreed_shape is None:
            return
        # transformers counts the step only after this event.
        step = state.global_step + 1
        self._close_counts(step)
        if step % self.log_every_n_steps == 0:
            matrix = self._count_matrix
            if get_global_world_size() > 1:
                dist.all_reduce(matrix, op=dist.ReduceOp.SUM, group=self.reduce_group)
            self._pending_values = _load_metric_values(matrix, self.exclude_last_slot)
        self._reset_counters()
        self._closed_step = step

    @torch.no_grad()
    def on_step_end(self, args, state, control, **kwargs):
        if self._closed_step == state.global_step:
            return
        counters = self._counters
        matrix = self._close_counts(state.global_step)
        # The gate reads rank-uniform trainer state, so no rank can skip the collective below.
        if state.global_step % self.log_every_n_steps != 0:
            self._reset_counters()
            return

        # Rank-uniform: a rank whose hook captured nothing still joins with the same shape or its peers hang, and on
        # its CUDA device since NCCL rejects CPU tensors. The negated entries give each rank's matrix shape and whether
        # every router is a row of it, at the group's minimum.
        active = [c for c in counters if c is not None]
        device = active[0].device if active else current_device()
        every_row = self._count_matrix is not None and len(self._rows) == len(counters) == self._count_matrix.shape[0]
        rows, width = tuple(self._count_matrix.shape) if every_row else (0, 0)
        num_layers, max_e, min_rows, min_width, all_rows = rank_max(
            [len(counters), max((c.shape[0] for c in active), default=0), -rows, -width, -int(every_row)],
            group=self.reduce_group,
        )
        if all_rows == -1 and (-min_rows, -min_width) == (num_layers, max_e) and num_layers and max_e:
            self._agreed_shape = (num_layers, max_e)

        if num_layers == 0 or max_e == 0:
            # Where wiring was declined the reason was logged at train begin, so this warning would misname the cause.
            if not self._warned_empty and state.global_step >= 1 and self._hook_handles:
                self._warned_empty = True
                if is_global_main_process():
                    logger.warning(
                        "MoEMetricsCallback captured no routing over the first optimizer step — "
                        "emitting no moe/* metrics. Likely because the routing bypasses the HF router "
                        "module (Expert Parallelism) or the trainer computes log-probs from the "
                        "backbone only (GRPO). For MoE load metrics in those cases use "
                        "moe_balancing=bias_update (metrics come from BalancingBiasCallback)."
                    )
            return

        if matrix is not None and matrix.shape == (num_layers, max_e):
            # The counters themselves, a router that never counted a zero row: reduced in place, as the reset below
            # zeroes them.
            stacked = matrix
        else:
            stacked = torch.zeros(num_layers, max_e, device=device, dtype=torch.float32)
            for i, c in enumerate(counters):
                if c is not None:
                    stacked[i, : c.shape[0]] = c

        if get_global_world_size() > 1:
            dist.all_reduce(stacked, op=dist.ReduceOp.SUM, group=self.reduce_group)

        self._pending = compute_moe_load_metrics(stacked, exclude_last_slot=self.exclude_last_slot)

        if self._first_log and is_global_main_process():
            logger.info(f"MoEMetricsCallback first metrics: L={num_layers}, {self._pending}")
        self._first_log = False
        self._reset_counters()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if self._pending_values is not None:
            self._pending = _load_metrics(self._pending_values.tolist(), self._agreed_shape[0])
            self._pending_values = None
        super().on_log(args, state, control, logs=logs, **kwargs)

    def on_train_end(self, args, state, control, **kwargs):
        self._remove_hooks()

    def _router_hook(self, position: int, router: DeclaredRouter, module, inputs, output):
        """Re-rank logits only if the router returns no selection. A checkpoint recompute re-runs the router, and the
        running totals are raw counts, so only the pass :func:`counts_toward_expert_load` names counts. A tree-packed
        row's shared token counts once per example holding it, as the bias path's load recorder counts it."""
        if not module.training or not counts_toward_expert_load():
            return
        with torch.no_grad():
            logits = output[router.logits_index] if isinstance(output, (tuple, list)) else output
            if not isinstance(logits, torch.Tensor):
                return
            indices = None if router.folds_discard_slot else _selected_experts(output, router.logits_index)
            if indices is None and not router.folds_discard_slot:
                warn_once(
                    logger,
                    self._warned_logits_only,
                    type(module),
                    "MoEMetricsCallback: %s (%s, model_type=%s) returns router logits but no selected "
                    "expert ids, so moe/* counts topk(router_logits). That is the model's routing only "
                    "while the router adds no balancing bias and limits no expert groups before its "
                    "own top-k; otherwise the logged load approximates it.",
                    router.name,
                    type(module).__name__,
                    self._model_type,
                )
            if indices is None:
                indices = torch.topk(logits, self.topk, dim=-1).indices
            weights = resolve_expert_load_weights(indices)
            if weights is None and self._agreed_shape is not None:
                self._deferred.append((position, indices))
                return
            self._count(position, indices, logits.shape[-1], weights)

    def _flush_deferred(self) -> None:
        """Scatter the deferred selections: a forward that ran every router once, in order and on one token count, in
        one launch, any other selection on its own. Each row takes the same integer adds as a scatter per router."""
        deferred, self._deferred = self._deferred, []
        routers, start = len(self._counters), 0
        while start < len(deferred):
            window = deferred[start : start + routers]
            if (
                len(window) == routers
                and all(position == expected for expected, (position, _) in enumerate(window))
                and len({indices.shape for _, indices in window}) == 1
            ):
                bincount_rows_into(self._count_matrix, torch.stack([indices.reshape(-1) for _, indices in window]))
                start += routers
            else:
                position, indices = deferred[start]
                bincount_into(self._counters[position], indices)
                start += 1
        self._counted.update(position for position, _ in deferred)

    def _close_counts(self, global_step: int) -> torch.Tensor | None:
        """Add the step's counts into the run totals; the count matrix, or None where the counters are not its rows."""
        self._flush_deferred()
        matrix = self._counters_matrix()
        whole = matrix is not None and all(counter is not None for counter in self._counters)
        self._count_step(global_step, self._counters, matrix if whole else None)
        return matrix

    def _count(self, position: int, indices: torch.Tensor, size: int, weights: torch.Tensor | None) -> None:
        """:func:`accumulate_bincount` into this router's counter, which is its row of the count matrix where the
        widths agree. A row's first count since the zeroing is the histogram scattered into the zero row, the same adds
        as the fresh histogram the counter would take; a later one adds a histogram as ``accumulate_bincount`` does."""
        counter = self._counters[position]
        if counter is None:
            counter = self._claim_row(position, size, indices.device)
            if counter is None:
                self._counters[position] = accumulate_bincount(None, indices, size, weights=weights)
                return
            self._counters[position] = counter
        elif position not in self._rows:
            self._counters[position] = accumulate_bincount(counter, indices, size, weights=weights)
            return
        if position in self._counted:
            counter.add_(sync_free_bincount(indices, size, weights=weights))
        else:
            bincount_into(counter, indices, weights=weights)
            self._counted.add(position)

    def _claim_row(self, position: int, size: int, device: torch.device) -> torch.Tensor | None:
        """Router ``position``'s zero row of the count matrix, built at the first router's width; None for another."""
        if self._count_matrix is None:
            self._count_matrix = torch.zeros(len(self._counters), size, dtype=torch.float32, device=device)
        if self._count_matrix.shape[1] != size or self._count_matrix.device != device:
            return None
        self._rows.add(position)
        return self._count_matrix[position]

    def _counters_matrix(self) -> torch.Tensor | None:
        """The count matrix where every counter is its row or ``None`` (a zero row), else None."""
        matrix = self._count_matrix
        if matrix is None or len(self._counters) != matrix.shape[0]:
            return None
        if any(counter is not None and position not in self._rows for position, counter in enumerate(self._counters)):
            return None
        return matrix

    def _model_output_hook(self, module, inputs, output):
        """Fallback: per-layer logits off the model output, for a modeling declaring no router."""
        if not module.training or not counts_toward_expert_load():
            return
        router_logits = _extract_router_logits(output)
        if router_logits is None:
            return
        with torch.no_grad():
            if len(self._counters) != len(router_logits):
                self._counters = [None] * len(router_logits)
            for i, logits in enumerate(router_logits):
                _, top_idx = torch.topk(logits, self.topk, dim=-1)
                self._counters[i] = accumulate_bincount(
                    self._counters[i], top_idx, logits.shape[-1], weights=resolve_expert_load_weights(top_idx)
                )

    def _remove_hooks(self) -> None:
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles = []

    def _reset_counters(self) -> None:
        """Done each optimizer step, logged or not, so each metric covers one."""
        if self._count_matrix is not None:
            self._count_matrix.zero_()
        for position, counter in enumerate(self._counters):
            if counter is not None and position not in self._rows:
                counter.zero_()
        self._counted.clear()
