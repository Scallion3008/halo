"""Gradient sync for EP MoE layers: post-accumulate hooks on the FSDP-ignored router and replicated params. A hook
firing in a backward hands its gradient to that backward's end, which all-reduces every gradient handed to it in one
bucket per dtype. Expert grads take no hook; their divide and cross-replica sum run once per optimizer step in the
trainer's post-backward sweep, which every rank enters."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import NamedTuple

import torch
import torch.distributed as dist
from accelerate.state import GradientState

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.grad_reduce import reduce_grad, reduce_grads_bucketed
from halo.models.gradient_checkpointing import current_graph_task


def should_sync_gradients() -> bool:
    """True on the final accumulation step; also True when GradientState is uninitialized (no Accelerator)."""
    return GradientState().sync_gradients


class _Average(NamedTuple):
    """One DP average: ``all_reduce(SUM)`` over ``group``, then a divide by ``divisor``."""

    divisor: int
    group: dist.ProcessGroup | None
    fp32: bool


class _BackwardEndAverages:
    """The gradients each backward's router hooks handed over, keyed by autograd graph task, which that backward's end
    reduces together: an all-reduce per hook would stall the compute stream once per parameter. A reentrant
    checkpoint's nested backward ends before the one around it, so it averages its own gradients first."""

    def __init__(self) -> None:
        self._pending: dict[int, list[tuple[torch.nn.Parameter, _Average]]] = {}

    def defer(self, task: int, param: torch.nn.Parameter, average: _Average) -> None:
        pending = self._pending.get(task)
        if pending is None:
            pending = self._pending[task] = []
            torch.autograd.Variable._execution_engine.queue_callback(functools.partial(self._average, task))
        pending.append((param, average))

    def _average(self, task: int) -> None:
        """Every rank's hooks fire in the same order, so the buckets line up across the group."""
        buckets: dict[tuple, tuple[_Average, list[torch.Tensor]]] = {}
        for param, average in self._pending.pop(task):
            if param.grad is None:
                raise RuntimeError(
                    f"A router hook handed over a gradient of shape {tuple(param.shape)} that was cleared before its "
                    f"backward ended; its peers would all-reduce a bucket this rank no longer holds."
                )
            key = (average.divisor, id(average.group), average.fp32)
            buckets.setdefault(key, (average, []))[1].append(param.grad)
        for average, grads in buckets.values():
            reduce_grads_bucketed(
                grads, op=dist.ReduceOp.SUM, divisor=average.divisor, group=average.group, fp32=average.fp32
            )


_backward_end = _BackwardEndAverages()


def build_dp_average_grad_hook(ep_config: EPConfig) -> Callable[[torch.Tensor], None]:
    """Router-param hook: ``all_reduce(SUM)`` over the DP-scope group (under PP this stage's rank block),
    divided by its size ``stage_world_size``, at the end of the backward it fires in. A call outside a backward has no
    end to wait for and reduces at once."""
    average = _Average(ep_config.stage_world_size, ep_config.dp_scope_group, ep_config.fp32_grad_reduce)

    def router_grad_hook(param):
        if param.grad is None or not should_sync_gradients():
            return
        task = current_graph_task()
        if task == -1:
            reduce_grad(
                param.grad, op=dist.ReduceOp.SUM, divisor=average.divisor, group=average.group, fp32=average.fp32
            )
        else:
            _backward_end.defer(task, param, average)

    return router_grad_hook


class EPGradSyncMixin:
    """The layer's grad-sync hooks, mixed into :class:`EPMoELayerBase`."""

    ep_config: EPConfig
    _grad_sync_hooks: list

    def reattach_dp_average_grad_hooks(self) -> int:
        """Hook the trainable router/replicated params again for PEFT ``modules_to_save``, which trains a copy the
        construction hooks never saw; returns how many."""
        return self._hook_dp_averaged_params()

    def synced_trainable_param_ids(self) -> set:
        """Ids of the trainable params this layer keeps DP/EP-consistent: all under the FSDP-sharded or deferred sweep,
        else the experts and adapters (the sweep's divide), router and replicated submodules (the router hook)."""
        trainable = {id(p) for p in self.parameters() if p.requires_grad}
        if not self.ep_config.uses_backward_grad_hooks:
            return trainable
        ids = {id(p) for _n, p in self.expert_named_params() if p.requires_grad}
        ids |= {id(p) for _n, p in self._dp_averaged_named_params() if p.requires_grad}
        return ids

    def _install_gradient_sync_hooks(self) -> None:
        self._hook_dp_averaged_params()

    def _hook_dp_averaged_params(self) -> int:
        # FSDP reduce-scatters fully replicated experts (ep_group_size==1, not pure ETP), and the deferred
        # sweep owns every cross-replica topology and PP rank block: a hook would double-sync or race it.
        if not (self.ep_config.uses_backward_grad_hooks and self.ep_config.has_grad_sync_peers):
            return 0
        dp_hook = build_dp_average_grad_hook(self.ep_config)
        trainable = [param for _, param in self._dp_averaged_named_params() if param.requires_grad]
        for param in trainable:
            self._grad_sync_hooks.append(param.register_post_accumulate_grad_hook(dp_hook))
        return len(trainable)

    def _dp_averaged_named_params(self) -> list:
        """What the router hook DP-averages: the live router, ``modules_to_save`` copy included, and replicas."""
        router = self._live_router_module()
        router_params = list(router.named_parameters()) if router is not None else []
        return router_params + self.replicated_named_params()
