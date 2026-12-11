"""Gradient clipping: the ``clip_grad_norm_`` each parallel mode installs, the true global L2 norm they reduce across
EP/TP/FSDP/PP shards, and the primitives every clip path shares."""

from __future__ import annotations

import math
from collections.abc import Callable
from itertools import chain
from operator import attrgetter

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.tensor import DTensor
from transformers.utils import is_sagemaker_mp_enabled

from halo.distributed.mesh import MeshDim, dp_group, mesh_dim_names, tp_group
from halo.hardware import current_device
from halo.kernels.grad_norm import multi_tensor_l2_norm_sq
from halo.trainers.parallelism.ep_layers import require_ep_config
from halo.trainers.parallelism.parameter_memos import ParameterMemoMixin

_get_grad = attrgetter("grad")


def require_l2(norm_type, path: str) -> None:
    """Every distributed clip sums squared L2 shard norms across ranks, so any other norm would come back silently
    wrong."""
    if norm_type != 2:
        raise ValueError(
            f"{path} gradient clipping sums squared L2 norms across shards and supports norm_type=2 only, "
            f"got {norm_type}."
        )


def trainable_clip_params(parameters) -> list[nn.Parameter]:
    """``parameters`` may be a module or a one-shot iterable. Returns empty rather than short-circuit: the distributed
    clips issue collectives, so the caller answers with a zero norm."""
    if hasattr(parameters, "parameters"):
        parameters = parameters.parameters()
    return [p for p in parameters if p.requires_grad]


def is_clipping_enabled(max_norm) -> bool:
    """``max_grad_norm <= 0`` or unset disables clipping (HF's convention), where scaling by ``0 / norm`` would zero
    every gradient. transformers' infinite threshold at ``<= 0`` clips nothing either, so it skips the pass."""
    return bool(max_norm) and 0 < max_norm < math.inf


def local_grad_shards(params) -> list[torch.Tensor]:
    """``_foreach`` ops refuse DTensors and plain tensors together."""
    return [g.to_local() if isinstance(g, DTensor) else g for g in (p.grad for p in params) if g is not None]


def local_grad_norm_sq(shards: list[torch.Tensor], *, device) -> torch.Tensor:
    """This rank's summed squared L2 norms, 0-dim on ``device``, accumulated in fp32 rather than the shard's bf16. An
    empty list returns a zero, since every caller reduces the result across ranks."""
    return multi_tensor_l2_norm_sq(shards, device=device)


def clip_coefficient(max_norm: float | torch.Tensor, total_norm: torch.Tensor) -> torch.Tensor:
    """``min(1, max_norm / total_norm)``, device-resident. ``nan_to_num`` before the clamp leaves gradients untouched
    on a NaN norm; the epsilon guards an all-zero step, as torch's own clip does."""
    return torch.nan_to_num(max_norm / (total_norm + 1e-6), nan=1.0).clamp(max=1.0)


def scale_shards_to_max_norm_(
    shards: list[torch.Tensor], max_norm: float | torch.Tensor, total_norm: torch.Tensor
) -> None:
    """Scale unconditionally, so no path pays a host sync to decide whether to clip; ``max_norm`` is taken as given for
    the same reason."""
    if shards:
        torch._foreach_mul_(shards, clip_coefficient(max_norm, total_norm))


def optimizer_param_ids(trainer, optimizer) -> frozenset[int]:
    """Cached ``frozenset`` of ``id(p)`` across ``optimizer.param_groups``, validated in C against list swaps or
    mutations so defer-eligibility checks do not rebuild a parameter-id set every step."""
    groups = optimizer.param_groups
    cached = getattr(trainer, "_optimizer_param_ids_cache", None)
    if cached is not None:
        c_opt, c_lists, c_ids_list, c_ids_set = cached
        if (
            c_opt is optimizer
            and len(groups) == len(c_lists)
            and all(g["params"] is gl for g, gl in zip(groups, c_lists, strict=True))
            and list(map(id, chain.from_iterable(c_lists))) == c_ids_list
        ):
            return c_ids_set
    group_lists = [g["params"] for g in groups]
    ids_list = list(map(id, chain.from_iterable(group_lists)))
    ids_set = frozenset(ids_list)
    trainer._optimizer_param_ids_cache = (optimizer, group_lists, ids_list, ids_set)
    return ids_set


def _same_rank_group(a: dist.ProcessGroup | None, b: dist.ProcessGroup | None) -> bool:
    """Whether ``a`` and ``b`` reduce over the exact same global rank list (identical object, or two real
    ``ProcessGroup``s spanning the same ranks, such as FSDP's world mesh and single-group EP's split group)."""
    if a is b:
        return True
    if a is None or b is None:
        return False
    if isinstance(a, dist.ProcessGroup) and isinstance(b, dist.ProcessGroup):
        return dist.get_process_group_ranks(a) == dist.get_process_group_ranks(b)
    return False


def _resolve_fsdp_norm_group(trainer, ep_cfg) -> tuple[dist.ProcessGroup | None, bool]:
    """The FSDP shard group for non-expert DTensors and whether it matches ``ep_cfg.dispatch_ep_group``, memoized so
    the clip does not walk ``model.parameters()`` or query process-group rank lists every step."""
    model = trainer._top_level_model()
    dispatch_group = ep_cfg.dispatch_ep_group if ep_cfg is not None else None
    stage_group = trainer._pp_stage_group
    cached = getattr(trainer, "_fsdp_norm_group_cache", None)
    if cached is not None:
        c_model, c_dispatch, c_stage, c_sharded, c_group, c_pack = cached
        if (
            c_model is model
            and c_dispatch is dispatch_group
            and c_stage is stage_group
            and isinstance(c_sharded, DTensor)
        ):
            return c_group, c_pack
    # Off the first non-expert DTensor *parameter*, which exists in identical order on every rank
    # (unlike the first non-None grad); without one, the stage group, never a cross-stage reduce.
    expert_ids = trainer._get_sharded_expert_param_ids()
    sharded = next(
        (p for p in model.parameters() if id(p) not in expert_ids and isinstance(p, DTensor)),
        None,
    )
    group = stage_group if sharded is None else trainer._fsdp_shard_group(sharded.device_mesh)
    pack = dispatch_group is not None and _same_rank_group(group, dispatch_group)
    if sharded is not None:
        trainer._fsdp_norm_group_cache = (model, dispatch_group, stage_group, sharded, group, pack)
    return group, pack


def pp_clip_grad_norm(parameters, max_norm, norm_type=2) -> torch.Tensor:
    """For a stage whose every parameter is a DTensor, each sharded across exactly one stage's DP group, so the world
    sum of local squared norms is the global one."""
    require_l2(norm_type, "Pipeline-parallel")
    shards = local_grad_shards(trainable_clip_params(parameters))
    local = local_grad_norm_sq(shards, device=current_device())
    dist.all_reduce(local, op=dist.ReduceOp.SUM)
    total_norm = local.sqrt()
    if is_clipping_enabled(max_norm):
        scale_shards_to_max_norm_(shards, max_norm, total_norm)
    return total_norm


class GradientClippingMixin(ParameterMemoMixin):
    def _install_ep_clip(self) -> None:
        """A model without EP layers here skipped EP patching and its experts would drift apart silently, so it raises
        at install, as does a missing EP config."""
        if not self._ep_layers():
            raise RuntimeError(
                "EP gradient clipping is being installed on a model with no EP-patched layers, so expert "
                "gradient synchronization will not work and experts on different ranks would silently "
                "diverge. Load the model with EP patching (via load_distributed_model), or drop "
                "expert_parallel_size for a dense model."
            )
        require_ep_config(self._ep_config)

        def sync(params: list) -> None:
            # Before the norm, so the clip runs on fully-synced grads and matches on every rank.
            self._allow_deferred_expert_divide = True
            self._clip_step_params = params
            try:
                self._run_deferred_grad_sweep()
            finally:
                self._allow_deferred_expert_divide = False
                self._clip_step_params = None
            # EP+TP: TP-average replicated grads first, else norms / the shared expert drift across the TP axis.
            if self.parallelism_config.is_tp_mode:
                self._sync_tp_replicated_grads(self._non_expert_params(params))

        self.accelerator.clip_grad_norm_ = self._global_norm_clip("Expert-parallel", sync, defer_to_optimizer=True)

    def _install_tp_clip(self) -> None:
        """TP mixes DTensor params with plain replicated ones, which accelerate's ``torch._foreach_norm`` refuses
        together. Replicated grads are TP-averaged first, else the weights and the norm diverge across the TP group."""
        self.accelerator.clip_grad_norm_ = self._global_norm_clip(
            "Tensor-parallel", self._sync_tp_replicated_grads, defer_to_optimizer=False
        )

    def _install_qlora_clip(self) -> None:
        """Run the QLoRA DP average, a post-backward sweep, ahead of the norm, so every rank clips by the
        same coefficient instead of its own local one."""
        base_clip = self.accelerator.clip_grad_norm_

        def qlora_clip_grad_norm_(parameters, max_norm, norm_type=2):
            self._sync_qlora_grads()
            return base_clip(parameters, max_norm, norm_type)

        self.accelerator.clip_grad_norm_ = qlora_clip_grad_norm_

    def _global_norm_clip(self, path: str, sync: Callable[[list], None], *, defer_to_optimizer: bool):
        """A ``clip_grad_norm_`` that runs ``sync``, then clips to the global L2 norm; with ``defer_to_optimizer`` the
        coefficient goes to :meth:`_grad_scale_deferring_optimizer` instead of a pass over the grads."""

        def clip_grad_norm_(parameters, max_norm, norm_type=2) -> torch.Tensor:
            require_l2(norm_type, path)
            validated = getattr(self, "_validated_clip_params", None)
            if validated is not None and parameters is validated:
                cached = getattr(self, "_clip_trainable_cache", None)
                if cached is not None and cached[0] is validated:
                    params = cached[1]
                else:
                    params = [p for p in validated if p.requires_grad]
                    self._clip_trainable_cache = (validated, params, frozenset(map(id, params)))
                    self._clip_bucket_split_cache = None
            else:
                params = trainable_clip_params(parameters)
            # Structural, never grad-presence: the sync and the norm issue collectives.
            if not params:
                return torch.tensor(0.0, device=current_device())
            sync(params)
            global_norm = self._compute_global_grad_norm(params)
            # Device-resident: reading the norm back stalls the launch queue.
            if not is_clipping_enabled(max_norm):
                return global_norm
            deferred = self._grad_scale_deferring_optimizer(params) if defer_to_optimizer else None
            if deferred is not None:
                deferred.defer_grad_scale(clip_coefficient(float(max_norm), global_norm))
            else:
                scale_shards_to_max_norm_(local_grad_shards(params), float(max_norm), global_norm)
            return global_norm

        return clip_grad_norm_

    def _grad_scale_deferring_optimizer(self, params: list):
        """Only an optimizer exposing ``defer_grad_scale`` (AdamWBF16) whose parameters with gradients are exactly the
        clipped ones qualifies; any other set would leave a clipped parameter unclipped or scale one the clip did not
        select."""
        optimizer = getattr(self, "optimizer", None)
        optimizer = getattr(optimizer, "optimizer", optimizer)  # accelerate's AcceleratedOptimizer wrapper
        if optimizer is None or not hasattr(optimizer, "defer_grad_scale"):
            return None
        opt_ids = optimizer_param_ids(self, optimizer)
        # When clipped params and optimizer params are the exact same parameter objects, their grad-bearing subsets
        # are guaranteed identical without inspecting p.grad on every parameter.
        if len(params) == len(opt_ids):
            cached = getattr(self, "_clip_trainable_cache", None)
            param_ids = cached[2] if cached is not None and cached[1] is params else frozenset(map(id, params))
            if param_ids == opt_ids:
                return optimizer
        clipped = {id(p) for p in params if p.grad is not None}
        stepped = {id(p) for group in optimizer.param_groups for p in group["params"] if p.grad is not None}
        return optimizer if clipped == stepped else None

    def _compute_global_grad_norm(self, params: list[nn.Parameter]) -> torch.Tensor:
        """COLLECTIVE. Each bucket reduces over the group that tiles its shards once. Every reduce is gated on config,
        never on which grads exist; under PP each is stage-scoped and the chain sum adds the disjoint stages."""
        device = current_device()
        buckets = self._bucket_grad_shards(params)
        other_shards = buckets["other"]
        total_norm_sq = local_grad_norm_sq(other_shards, device=device) if other_shards else None
        # The EP config holds the expert groups; a dense TP run has none and no expert bucket.
        ep_cfg = self._ep_config
        expert_norm_sq = local_grad_norm_sq(buckets["expert"], device=device) if ep_cfg is not None else None
        if expert_norm_sq is not None:
            deferred_div = getattr(self, "_deferred_expert_divisor", None)
            if deferred_div is not None:
                state = getattr(self, "state", None)
                if state is not None and deferred_div[0] is state and deferred_div[1] == state.global_step:
                    inv_div = 1.0 / deferred_div[2]
                    expert_norm_sq = expert_norm_sq * (inv_div * inv_div)
        if ep_cfg is not None and ep_cfg.expert_tp_size > 1 and ep_cfg.expert_tp_group is not None:
            dist.all_reduce(expert_norm_sq, op=dist.ReduceOp.SUM, group=ep_cfg.expert_tp_group)

        expert_reduced = False
        if self._device_mesh is not None:
            mesh_norm_sq = self._reduce_shard_norm_buckets(
                local_grad_norm_sq(buckets["tp1d"], device=device),
                local_grad_norm_sq(buckets["tp2d"], device=device),
                local_grad_norm_sq(buckets["dp"], device=device),
            )
            total_norm_sq = mesh_norm_sq if total_norm_sq is None else total_norm_sq + mesh_norm_sq
        elif self._fsdp_wrapped:
            fsdp_norm_sq = local_grad_norm_sq(buckets["fsdp_full"], device=device)
            group, pack_with_ep = _resolve_fsdp_norm_group(self, ep_cfg)
            if pack_with_ep:
                packed = torch.stack((fsdp_norm_sq, expert_norm_sq))
                dist.all_reduce(packed, op=dist.ReduceOp.SUM, group=group)
                total_norm_sq = (
                    packed[0] + packed[1] if total_norm_sq is None else total_norm_sq + packed[0] + packed[1]
                )
                expert_reduced = True
            else:
                dist.all_reduce(fsdp_norm_sq, op=dist.ReduceOp.SUM, group=group)
                total_norm_sq = fsdp_norm_sq if total_norm_sq is None else total_norm_sq + fsdp_norm_sq

        if ep_cfg is not None and not expert_reduced:
            if ep_cfg.dispatch_ep_group is not None:
                dist.all_reduce(expert_norm_sq, op=dist.ReduceOp.SUM, group=ep_cfg.dispatch_ep_group)
            total_norm_sq = expert_norm_sq if total_norm_sq is None else total_norm_sq + expert_norm_sq

        if total_norm_sq is None:
            total_norm_sq = torch.zeros((), device=device, dtype=torch.float32)

        if self._pp_chain_group is not None:
            dist.all_reduce(total_norm_sq, op=dist.ReduceOp.SUM, group=self._pp_chain_group)
        return total_norm_sq.sqrt()

    def _bucket_grad_shards(self, params: list[nn.Parameter]) -> dict[str, list[torch.Tensor]]:
        """Every bucket is declared so an empty one still joins its reduce: ``expert`` (EP/ETP-distributed shards),
        ``fsdp_full`` (EP-only / EP+CP FSDP2, no device mesh), the TP buckets, ``other`` (replicated)."""
        expert_ids = self._get_sharded_expert_param_ids()
        expert_shards: list[torch.Tensor] = []
        fsdp_shards: list[torch.Tensor] = []
        tp1d_shards: list[torch.Tensor] = []
        tp2d_shards: list[torch.Tensor] = []
        dp_shards: list[torch.Tensor] = []
        other_shards: list[torch.Tensor] = []
        shards: dict[str, list[torch.Tensor]] = {
            "expert": expert_shards,
            "fsdp_full": fsdp_shards,
            "tp1d": tp1d_shards,
            "tp2d": tp2d_shards,
            "dp": dp_shards,
            "other": other_shards,
        }
        if self._device_mesh is None:
            _tensor_cls = torch.Tensor
            _dtensor_cls = DTensor
            trainable_cache = getattr(self, "_clip_trainable_cache", None)
            if trainable_cache is not None and trainable_cache[1] is params:
                split_cache = getattr(self, "_clip_bucket_split_cache", None)
                if (
                    split_cache is not None
                    and split_cache[0] is params
                    and split_cache[1] is expert_ids
                    and split_cache[2] == len(expert_ids)
                ):
                    expert_params, non_expert_params = split_cache[3], split_cache[4]
                else:
                    expert_params = [p for p in params if id(p) in expert_ids]
                    non_expert_params = [p for p in params if id(p) not in expert_ids]
                    self._clip_bucket_split_cache = (
                        params,
                        expert_ids,
                        len(expert_ids),
                        expert_params,
                        non_expert_params,
                    )
                for grad in map(_get_grad, expert_params):
                    if grad is None:
                        continue
                    t = type(grad)
                    if t is _tensor_cls:
                        expert_shards.append(grad)
                    elif t is _dtensor_cls or isinstance(grad, _dtensor_cls):
                        expert_shards.append(grad._local_tensor)
                    else:
                        expert_shards.append(grad)
                for grad in map(_get_grad, non_expert_params):
                    if grad is None:
                        continue
                    t = type(grad)
                    if t is _dtensor_cls:
                        fsdp_shards.append(grad._local_tensor)
                    elif t is _tensor_cls:
                        other_shards.append(grad)
                    elif isinstance(grad, _dtensor_cls):
                        fsdp_shards.append(grad._local_tensor)
                    else:
                        other_shards.append(grad)
                return shards
            for param in params:
                grad = param.grad
                if grad is None:
                    continue
                t = type(grad)
                is_dtensor = t is _dtensor_cls or (t is not _tensor_cls and isinstance(grad, _dtensor_cls))
                local = grad._local_tensor if is_dtensor else grad
                if id(param) in expert_ids:
                    expert_shards.append(local)
                elif is_dtensor:
                    fsdp_shards.append(local)
                else:
                    other_shards.append(local)
            return shards

        # Plain tensors the TP plan sharded by hand (GptOss sinks): disjoint slices, not replicas.
        tp_sharded_plain_ids = self._tp_sharded_plain_param_ids()
        for param in params:
            grad = param.grad
            if grad is None:
                continue
            is_dtensor = isinstance(grad, DTensor)
            tp_disjoint = id(param) in tp_sharded_plain_ids
            if id(param) in expert_ids:
                bucket = "expert"
            elif is_dtensor or tp_disjoint:
                bucket = self._sharded_grad_bucket(grad, tp_disjoint)
            else:
                bucket = "other"
            shards[bucket].append(grad._local_tensor if is_dtensor else grad)
        return shards

    @staticmethod
    def _sharded_grad_bucket(grad: torch.Tensor, tp_disjoint: bool) -> str:
        """``"tp1d"`` (1D ``tp`` mesh, or a plain TP-disjoint slice under pure TP), ``"tp2d"`` (2D ``(dp, tp)`` mesh,
        or a hand-sliced sink FSDP-sharded over ``dp``), ``"dp"`` (a 1D ``dp`` shard replicated across TP);
        ``tp_disjoint`` separates the last two."""
        dims = mesh_dim_names(getattr(grad, "device_mesh", None))
        if MeshDim.TP in dims:
            return "tp2d" if len(dims) > 1 else "tp1d"
        if tp_disjoint:
            return "tp2d" if dims else "tp1d"
        return "dp"

    def _reduce_shard_norm_buckets(
        self, tp1d_sq: torch.Tensor, tp2d_sq: torch.Tensor, dp_sq: torch.Tensor
    ) -> torch.Tensor:
        """COLLECTIVE. Each bucket summed over the ranks that tile it, and their total: ``tp1d`` over TP, ``dp`` over
        DP, ``tp2d`` over the ``(dp, tp)`` plane, which is the pipeline stage since other stages hold other layers."""
        if (group := tp_group(self._device_mesh)) is not None:
            dist.all_reduce(tp1d_sq, op=dist.ReduceOp.SUM, group=group)
        if (group := dp_group(self._device_mesh)) is not None:
            dist.all_reduce(tp2d_sq, op=dist.ReduceOp.SUM, group=self._pp_stage_group)
            dist.all_reduce(dp_sq, op=dist.ReduceOp.SUM, group=group)
        return tp1d_sq + tp2d_sq + dp_sq

    @staticmethod
    def _fsdp_shard_group(mesh) -> dist.ProcessGroup:
        """The DP group of a 1D full-shard mesh, the ``dp_shard`` sub-group of a 2D HSDP mesh. Any other shape raises
        rather than fall back to the world group, which under PP spans every stage."""
        if mesh.ndim == 1:
            return mesh.get_group()
        dim_names = mesh_dim_names(mesh)
        if MeshDim.DP_SHARD in dim_names:
            return mesh[MeshDim.DP_SHARD].get_group()
        raise RuntimeError(
            f"Cannot pick an FSDP shard group from a {mesh.ndim}D mesh with dims {dim_names}: "
            f"expected a 1D full-shard mesh or a 2D HSDP mesh carrying {MeshDim.DP_SHARD!r}."
        )

    def _clip_grad_norm(self, model):
        """transformers' clip, handed ``model``'s parameters as a list kept per parameter set rather than a fresh walk
        of the module tree each step; Halo turns off its mixed-mesh branch, and SageMaker fp16 keeps the base."""
        if is_sagemaker_mp_enabled() and self.args.fp16:
            return super()._clip_grad_norm(model)
        params = self._memoized_over_parameters("clip_params", model, lambda: list(model.parameters()))
        state = getattr(self, "state", None)
        if state is not None:
            self._zero_grad_params_token = (model, state.global_step, params)
        self._validated_clip_params = params
        try:
            return self.accelerator.clip_grad_norm_(params, self.args.max_grad_norm)
        finally:
            self._validated_clip_params = None

    def _has_mixed_mesh_grads(self, model) -> bool:
        """Always ``False``: HF would send mixed DTensor/plain gradients to its own per-mesh norm, bypassing the
        EP/TP/QLoRA clips that carry the global norm and the grad sweeps."""
        return False
