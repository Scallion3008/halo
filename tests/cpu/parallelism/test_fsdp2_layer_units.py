#!/usr/bin/env python
"""FSDP2 shard groups of several decoder layers train bit for bit like one-layer groups on gloo ranks, and save the
same checkpoint, with hooks at the unit's two ends (``_install_unit_hooks``)."""

import contextlib
import dataclasses
import datetime
import functools
import hashlib
import itertools
import json
import math
import re
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard
from torch.distributed.fsdp._fully_shard import _fsdp_param_group, _fsdp_state
from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState, is_bw
from torch.distributed.tensor import DTensor
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module
from transformers.utils.output_capturing import _CAN_RECORD_REGISTRY

from halo.checkpoint.format import optimizer_shard_filename
from halo.checkpoint.parallel.optimizer import OptimizerShardStore
from halo.checkpoint.parallel.resume_weights import load_resume_weights
from halo.checkpoint.parallel.save import save_fsdp2_checkpoint
from halo.distributed import fsdp
from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.fsdp import IdentityParamSet, apply_fsdp2_per_layer, fsdp2_modules, mixed_precision_policy
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.checkpoint_io import load_context, safetensors_state_dict, save_context, shard_store_context
from tests.common.gloo import run_gloo_ranks
from tests.common.parallelism import make_parallelism_config
from tests.common.tiny_models import TINY_DENSE_FAMILIES, TINY_MOE_FAMILIES, tiny_family_model

WORLD = 2
MESH_4 = (2, 2)
PG_TIMEOUT = datetime.timedelta(seconds=120)
VOCAB = 128
STEPS = 2
LR = 0.05
UNIT_SIZES = (2, 3)
MICROBATCHES = 2
FAMILIES = {
    "dense": (TINY_DENSE_FAMILIES["qwen3"], {}),
    # Units span both layer types.
    "hybrid": (TINY_DENSE_FAMILIES["qwen3_5"], {}),
    "moe": (TINY_MOE_FAMILIES["qwen3_moe"], {"num_experts": 4, "moe_intermediate_size": 32}),
}
LORA_TARGETS = ["q_proj", "v_proj"]


@dataclasses.dataclass(frozen=True)
class Case:
    family: str = "dense"
    # "" | "nested" (each MLP in float64) | "odd_layer" (layer 1 in float64) | "lora" | "ep_sharded" / "ep_ignored" |
    # "fp32_rope" (fp32 position embeddings each group's pre-forward casts)
    variant: str = ""
    layers: int = 4
    gc: str = "reentrant"
    every_n_layers: int = 1
    raf: bool = False
    rows: int = 1  # Forwards per backward.
    window: str = ""  # "defer": no reduce before the window's last backward. "keep": no reshard.
    pipeline: bool = False  # The FSDP calls torch's pipeline stage makes around its microbatches.
    # "forward": transformers checkpoints the layer's forward, inside its FSDP2 hooks. "call": the decoder loop
    # checkpoints the layer's __call__, as remote code does (Ling, Nemotron-H), so the hooks run in the recompute.
    placement: str = "forward"

    @property
    def name(self) -> str:
        changed = {key: value for key, value in dataclasses.asdict(self).items() if value != getattr(Case, key)}
        return "-".join(f"{key}={value}" for key, value in changed.items()) or "base"


DENSE_CASES = [
    Case(layers=layers, gc=gc, raf=raf)
    for layers in (3, 4)
    for gc in ("off", "nonreentrant", "reentrant")
    for raf in (False, True)
] + [
    Case(layers=layers, raf=raf, rows=rows, placement=placement)
    for layers in (3, 4)
    for raf in (False, True)
    for rows, placement in ((3, "forward"), (1, "call"), (3, "call"))
]
PARTIAL_GC_CASES = [
    Case(layers=layers, gc=gc, every_n_layers=2, placement=placement)
    for layers in (3, 4)
    for gc, placement in (("nonreentrant", "forward"), ("reentrant", "forward"), ("reentrant", "call"))
]
SHAPE_CASES = [
    Case(window="defer"),
    Case(window="keep"),
    Case(layers=3, gc="nonreentrant", pipeline=True),
    Case(variant="nested", layers=3),
    Case(variant="odd_layer"),
    Case(variant="fp32_rope"),
    Case(variant="fp32_rope", gc="off"),
    Case(variant="lora", layers=3, gc="nonreentrant"),
    Case(variant="lora", layers=3),
    Case(family="hybrid", layers=5, gc="nonreentrant"),
    Case(family="moe", variant="ep_sharded", layers=3),
    Case(family="moe", variant="ep_ignored", layers=3),
]
CASES = DENSE_CASES + PARTIAL_GC_CASES + SHAPE_CASES
PREFETCH_CASES = [case for case in CASES if not case.raf]
# ZeRO-2 cases whose root holds the untied head alone; a PEFT wrapper is no transformers model.
HEAD_LAST_CASES = [case for case in PREFETCH_CASES if case.variant != "lora"]
MESH_4_CASES = [Case(layers=3, gc=gc) for gc in ("nonreentrant", "reentrant")]


def _rows(case: Case, step: int, micro: int, rank: int) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(10_000 * step + 100 * micro + rank)
    return [torch.randint(0, VOCAB, (1, 6 + 3 * i), generator=generator) for i in range(case.rows)]


def _loss(model: nn.Module, rows: list[torch.Tensor]) -> torch.Tensor:
    loss = 0.0
    for ids in rows:
        logits = model(input_ids=ids).logits.float()
        loss = loss + F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), ids[:, 1:].reshape(-1))
    return loss


def _digest(tensor: torch.Tensor) -> str:
    """This rank's shard, bit for bit."""
    local = (tensor.to_local() if isinstance(tensor, DTensor) else tensor).detach().contiguous().reshape(-1)
    return hashlib.sha256(local.view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


def _ep1_config(experts_fsdp_managed: bool) -> EPConfig:
    """COLLECTIVE: ep1 over the world."""
    return EPConfig(
        ep_size=1,
        stage_world_size=dist.get_world_size(),
        nvlink_domain_size=dist.get_world_size(),
        use_grouped_gemm=False,
        experts_fsdp_managed=experts_fsdp_managed,
    )


def _tensor_parallel(model: nn.Module, tp_mesh) -> None:
    """Megatron-style TP: column-parallel in, row-parallel out."""
    plan = {f"self_attn.{name}": ColwiseParallel() for name in ("q_proj", "k_proj", "v_proj")}
    plan |= {f"mlp.{name}": ColwiseParallel() for name in ("gate_proj", "up_proj")}
    plan |= {"self_attn.o_proj": RowwiseParallel(), "mlp.down_proj": RowwiseParallel()}
    for layer in model.model.layers:
        parallelize_module(layer, tp_mesh, plan)


def _checkpoint_layer_calls(layers: nn.ModuleList) -> None:
    """The ``call`` placement on each checkpointed layer, by a subclass whose ``__call__`` checkpoints the stock one,
    hooks included; ``fully_shard`` subclasses it in turn."""
    for layer in layers:
        if not layer.gradient_checkpointing:
            continue
        layer.gradient_checkpointing = False
        base = type(layer)

        def checkpointed_call(self, *args, _base=base, **kwargs):
            return self._gradient_checkpointing_func(functools.partial(_base.__call__, self, **kwargs), *args)

        layer.__class__ = type(base.__name__, (base,), {"__call__": checkpointed_call})


def _build(case: Case, tp_mesh) -> tuple[nn.Module, list[nn.Parameter]]:
    family, overrides = FAMILIES[case.family]
    torch.manual_seed(0)
    model = tiny_family_model(family, overrides={**overrides, "num_hidden_layers": case.layers, "vocab_size": VOCAB})
    ignored: list[nn.Parameter] = []
    if case.variant.startswith("ep_"):
        apply_ep_layers(model, _ep1_config(experts_fsdp_managed=case.variant == "ep_sharded"))
        if case.variant == "ep_ignored":
            # No FSDP2 cast reaches the ignored experts.
            model.to(torch.bfloat16)
            ignored = [p for _, layer in named_ep_layers(model) for p in layer.parameters()]
    elif case.variant == "nested":
        for layer in model.model.layers:
            layer.mlp.to(torch.float64)
    elif case.variant == "odd_layer":
        model.model.layers[1].to(torch.float64)
    elif case.variant == "fp32_rope":
        model.model.rotary_emb.register_forward_hook(lambda _module, _args, output: tuple(t.float() for t in output))
    if tp_mesh is not None:
        _tensor_parallel(model, tp_mesh)
    model.train()
    if case.gc != "off":
        kwargs = {"use_reentrant": case.gc == "reentrant", "every_n_layers": case.every_n_layers}
        enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs=kwargs)
        if case.placement == "call":
            _checkpoint_layer_calls(model.model.layers)
    if case.variant == "lora":
        torch.manual_seed(1)
        config = LoraConfig(r=4, lora_alpha=8, target_modules=LORA_TARGETS, init_lora_weights=False)
        model = get_peft_model(model, config)
    return model, ignored


def _wrap(case: Case, unit: int | None, mesh, tp_mesh=None) -> tuple[nn.Module, int]:
    model, ignored = _build(case, tp_mesh)
    policy = mixed_precision_policy(torch.bfloat16, fp32_reduce=True, cast_forward_inputs=True)
    groups = apply_fsdp2_per_layer(model, mesh, policy, case.raf, IdentityParamSet(ignored), layers_per_unit=unit)
    return model, groups


def _layout(model: nn.Module) -> list[list]:
    return [
        [key, list(value.shape), str(value.placements), list(value.to_local().shape)]
        if isinstance(value, DTensor)
        else [key, list(value.shape), None, list(value.shape)]
        for key, value in model.state_dict().items()
    ]


def _is_head(fqn: str) -> bool:
    return fqn.startswith("lm_head.")


def _layer_index(fqn: str) -> int | None:
    match = re.search(r"\blayers\.(\d+)\.", fqn)
    return int(match[1]) if match else None


class _CollectiveLog:
    """A step's reduce-scatters and all-gathers, and where each decoder layer starts computing. A reduce issued after the
    backward comes from the final callback or the trainer's completion, so nothing overlaps it."""

    def __init__(self):
        self.reduces: list[tuple[bool, bool]] = []
        # Per reduce of the output head's group: whether it ran after the backward.
        self.head_reduces: list[bool] = []
        # ("gather" | "compute", decoder layer index or None, in backward)
        self.events: list[tuple[str, int | None, bool]] = []
        self.completed = 0
        self._after_backward = False

    def watch_layers(self, model: nn.Module) -> None:
        for name, module in model.named_modules():
            if match := re.search(r"\blayers\.(\d+)\.input_layernorm$", name):
                module.register_forward_pre_hook(functools.partial(self._computes, int(match[1])))

    def _computes(self, index: int, _module: nn.Module, _args: tuple) -> None:
        self.events.append(("compute", index, is_bw()))

    @contextlib.contextmanager
    def after_backward(self):
        self._after_backward = True
        try:
            yield
        finally:
            self._after_backward = False

    @contextlib.contextmanager
    def watch(self):
        real_reduce = _fsdp_param_group.foreach_reduce
        real_gather = _fsdp_param_group.foreach_all_gather
        real_callback = _fsdp_state.FSDPState._root_post_backward_final_callback

        def foreach_reduce(fsdp_params, *args, **kwargs):
            self.reduces.append((self._after_backward, ".layers." in fsdp_params[0]._param_fqn))
            if _is_head(fsdp_params[0]._param_fqn):
                self.head_reduces.append(self._after_backward)
            return real_reduce(fsdp_params, *args, **kwargs)

        def foreach_all_gather(fsdp_params, *args, **kwargs):
            fqn = fsdp_params[0]._param_fqn
            self.events.append(("gather", "head" if _is_head(fqn) else _layer_index(fqn), is_bw()))
            return real_gather(fsdp_params, *args, **kwargs)

        def callback(state):
            with self.after_backward():
                return real_callback(state)

        with (
            patch.object(_fsdp_param_group, "foreach_reduce", foreach_reduce),
            patch.object(_fsdp_param_group, "foreach_all_gather", foreach_all_gather),
            patch.object(_fsdp_state.FSDPState, "_root_post_backward_final_callback", callback),
        ):
            yield

    def take(self) -> tuple[int, int, int, list[int], list[list], list[bool]]:
        """Reduces, layer reduces after the backward, completions, [forward, backward] gathers, the forward's events,
        and whether each of the head's reduces came after the backward."""
        gathers = [sum(kind == "gather" and in_bw == bw for kind, _, in_bw in self.events) for bw in (False, True)]
        order = [[kind, index] for kind, index, in_bw in self.events if not in_bw]
        counts = (len(self.reduces), sum(after and layer for after, layer in self.reduces), self.completed)
        head_reduces = list(self.head_reduces)
        self.reduces.clear()
        self.head_reduces.clear()
        self.events.clear()
        self.completed = 0
        return (*counts, gathers, order, head_reduces)


def _set_window_end(model: nn.Module, case: Case, is_last: bool) -> None:
    for module in fsdp2_modules(model):
        if case.window == "keep":
            module.set_reshard_after_backward(is_last, recurse=False)
        elif case.window == "defer":
            module.set_requires_gradient_sync(is_last, recurse=False)


def _pipeline_backward(model: nn.Module, losses: list[torch.Tensor]) -> None:
    """torch 2.11's pipeline stage around an FSDP2 stage: reduce, reshard and finalization off per microbatch, then
    ``perform_reduce_grad``'s post-backward."""
    for loss in losses:
        model.set_is_last_backward(False)
        model.set_reshard_after_backward(False)
        model.set_requires_gradient_sync(False)
        loss.backward()
    model.set_is_last_backward(True)
    model.set_reshard_after_backward(True)
    model.set_requires_gradient_sync(True)
    state = fully_shard.state(model)
    for each in state._state_ctx.all_states:
        if each._fsdp_param_group:
            each._fsdp_param_group.post_backward()
    state._root_post_backward_final_callback()


def _step(case: Case, model: nn.Module, step: int, log: _CollectiveLog) -> float:
    rank = dist.get_rank()
    groups = fsdp.fsdp2_param_groups(model)
    with log.watch():
        if case.pipeline:
            losses = [_loss(model, _rows(case, step, micro, rank)) for micro in range(MICROBATCHES)]
            _pipeline_backward(model, losses)
            return sum(float(loss) for loss in losses)
        microsteps = MICROBATCHES if case.window else 1
        total = 0.0
        for micro in range(microsteps):
            _set_window_end(model, case, micro == microsteps - 1)
            loss = _loss(model, _rows(case, step, micro, rank))
            loss.backward()
            with log.after_backward():
                log.completed += fsdp.complete_fsdp2_post_backward(groups)
            fsdp.reject_unfinished_fsdp2_backward(groups)
            total += float(loss)
    return total


def _settled(model: nn.Module) -> bool:
    """A stale forward root skips the next forward's wait for the optimizer step."""
    states = {id(state): state for state in (module._get_fsdp_state() for module in fsdp2_modules(model))}.values()
    root = fully_shard.state(model)
    return (
        root._state_ctx.iter_forward_root is None
        and all(state._training_state == TrainingState.IDLE for state in states)
        and not any(state._modules_to_run_forward for state in states)
    )


def _unit_starts(model: nn.Module) -> list[int]:
    """The first decoder layer of each shard group, in layer order."""
    layers = sorted(
        (int(match[1]), module)
        for name, module in model.named_modules()
        if (match := re.search(r"\blayers\.(\d+)$", name))
    )
    states = [layer._get_fsdp_state() for _, layer in layers]
    return [
        index
        for position, (index, _) in enumerate(layers)
        if not position or states[position] is not states[position - 1]
    ]


def _train(case: Case, unit: int, mesh, tp_mesh=None) -> dict:
    model, groups = _wrap(case, unit, mesh, tp_mesh)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=LR)
    log = _CollectiveLog()
    log.watch_layers(model)
    record = {"groups": groups, "param_groups": len(fsdp.fsdp2_param_groups(model)), "loss": [], "grads": []}
    record |= {"weights": [], "reduces": [], "layer_reduces_after_backward": [], "completed": [], "settled": []}
    record |= {"gathers": [], "forward_order": [], "head_reduces": [], "unit_starts": _unit_starts(model)}
    for step in range(STEPS):
        record["loss"].append(_step(case, model, step, log))
        record["settled"].append(_settled(model))
        record["grads"].append([_digest(p.grad) if p.grad is not None else None for p in params])
        reduces, after, completed, gathers, order, head_reduces = log.take()
        record["head_reduces"].append(head_reduces)
        record["reduces"].append(reduces)
        record["layer_reduces_after_backward"].append(after)
        record["completed"].append(completed)
        record["gathers"].append(gathers)
        record["forward_order"].append(order)
        optimizer.step()
        model.zero_grad()
        record["weights"].append([_digest(p) for p in params])
    record["layout"] = _layout(model)
    return record


def _attempt(fn, *args, **kwargs) -> dict:
    """Every rank builds the same structure, so a raise is on all."""
    try:
        return fn(*args, **kwargs)
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}"}


def _torch_group_hooks_case(mesh) -> dict:
    with patch.object(fsdp, "_install_unit_hooks", lambda unit: None):
        return _attempt(_train, Case(placement="call"), 2, mesh)


def _no_recompute_registration_case(mesh) -> dict:
    """Negative control: the one call the unit hooks make in ``PRE_BACKWARD``, in a recompute running them (FSDP2's own
    pre-forward makes it in ``FORWARD``)."""
    real = _fsdp_param_group.FSDPParamGroup._register_post_backward_hook

    def register(group, args, kwargs):
        if group._training_state == TrainingState.PRE_BACKWARD:
            return args, kwargs
        return real(group, args, kwargs)

    with patch.object(_fsdp_param_group.FSDPParamGroup, "_register_post_backward_hook", register):
        return _attempt(_train, Case(every_n_layers=2, placement="call"), 2, mesh)


def _dtype_blind_units_case(mesh) -> dict:
    """Negative control: the float64 layer grouped with its neighbor."""

    def blind(layers, splits, left_out, layers_per_unit, calls=None, max_bytes=0):
        return [list(range(len(layers)))[i : i + layers_per_unit] for i in range(0, len(layers), layers_per_unit)]

    with patch.object(fsdp, "_layer_units", blind):
        return _attempt(_train, Case(variant="odd_layer"), 2, mesh)


def _no_prefetch_case(case: Case, mesh) -> dict:
    with patch.object(fsdp, "_install_forward_prefetch", lambda chain: None):
        return _attempt(_train, case, 2, mesh)


def _no_head_last_case(case: Case, mesh) -> dict:
    with patch.object(fsdp, "_install_head_last", lambda model, backbone: False):
        return _attempt(_train, case, 2, mesh)


def _head_reduce_after_dropped_forwards_case(mesh) -> dict:
    """Whether each backward's head reduce came after the backward: after a forward whose graph is dropped unused, and
    for one backward over two forwards."""
    case = Case(gc="off", layers=3)
    model, _ = _wrap(case, 2, mesh)
    groups = fsdp.fsdp2_param_groups(model)
    log = _CollectiveLog()
    rank = dist.get_rank()
    out = {"dropped": []}
    with log.watch():
        for step in range(STEPS):
            dropped = _loss(model, _rows(case, step, 0, rank))
            del dropped
            _loss(model, _rows(case, step, 1, rank)).backward()
            with log.after_backward():
                fsdp.complete_fsdp2_post_backward(groups)
            out["dropped"].append(log.take()[-1])
            model.zero_grad()
        both = _loss(model, _rows(case, STEPS, 0, rank)) + _loss(model, _rows(case, STEPS, 1, rank))
        both.backward()
        with log.after_backward():
            fsdp.complete_fsdp2_post_backward(groups)
        out["two_forwards"] = log.take()[-1]
    return out


def _late_output_gradient_case(mesh, head_last: bool, retain: bool = False) -> dict:
    """Gathers per step, [forward, backward], head reduces and gradients, with the hidden states among the root's
    outputs: their gradients reach the root's pre-backward hooks after the head's backward. ``retain`` runs each
    backward twice over a retained graph, whose second pass needs the head the first one resharded."""
    case = Case(gc="off", layers=3)
    install = fsdp._install_head_last if head_last else (lambda model, backbone: False)
    with patch.object(fsdp, "_install_head_last", install):
        model, _ = _wrap(case, 2, mesh)
    # What the trainer registers after wrapping: transformers keys output capture on the class FSDP2 replaced.
    for sub in model.modules():
        if getattr(sub, "_can_record_outputs", None) and str(sub.__class__) not in _CAN_RECORD_REGISTRY:
            _CAN_RECORD_REGISTRY[sub] = sub._can_record_outputs
    groups = fsdp.fsdp2_param_groups(model)
    log = _CollectiveLog()
    rank = dist.get_rank()
    out = {"gathers": [], "head_reduces": [], "grads": []}
    with log.watch():
        for step in range(STEPS):
            (ids,) = _rows(case, step, 0, rank)
            output = model(input_ids=ids, output_hidden_states=True)
            loss = F.cross_entropy(output.logits.float()[:, :-1].reshape(-1, VOCAB), ids[:, 1:].reshape(-1))
            assert all(hidden.requires_grad for hidden in output.hidden_states)
            if retain:
                loss.backward(retain_graph=True)
                with log.after_backward():
                    fsdp.complete_fsdp2_post_backward(groups)
            loss.backward()
            with log.after_backward():
                fsdp.complete_fsdp2_post_backward(groups)
            fsdp.reject_unfinished_fsdp2_backward(groups)
            taken = log.take()
            out["gathers"].append(taken[3])
            out["head_reduces"].append(taken[5])
            out["grads"].append([_digest(param.grad) for param in model.parameters() if param.grad is not None])
            model.zero_grad()
    return out


def _torch_forward_prefetch_case(mesh) -> dict:
    """Negative control: FSDP2's own forward prefetch, which a recompute running the hooks takes too."""

    def torch_prefetch(chain):
        for module, target in itertools.pairwise(chain):
            module.set_modules_to_forward_prefetch([target])

    with patch.object(fsdp, "_install_forward_prefetch", torch_prefetch):
        return _attempt(_train, Case(placement="call"), 2, mesh)


def _resume_case(mesh, tmp: Path) -> dict:
    case = Case(layers=3)
    rank = dist.get_rank()
    config = make_parallelism_config(world_size=WORLD, gpus_per_node=WORLD, rank=rank)
    out = {}

    def adamw(model: nn.Module) -> torch.optim.Optimizer:
        return torch.optim.AdamW(model.parameters(), lr=1e-2, foreach=False)

    def adamw_step(model: nn.Module, optimizer: torch.optim.Optimizer, step: int) -> None:
        _step(case, model, step, _CollectiveLog())
        optimizer.step()
        model.zero_grad()

    for unit in (1, *UNIT_SIZES):
        model, _ = _wrap(case, unit, mesh)
        optimizer = adamw(model)
        for step in range(STEPS):
            adamw_step(model, optimizer, step)
        directory = tmp / f"unit{unit}"
        save_fsdp2_checkpoint(save_context(model, config, training_checkpoint=True), str(directory))
        OptimizerShardStore(shard_store_context(model, optimizer, config)).save(str(directory))
        shard = torch.load(directory / optimizer_shard_filename(rank), weights_only=False)
        out[f"unit{unit}"] = {
            "weights": {key: _digest(value) for key, value in safetensors_state_dict(directory).items()},
            "moments": {
                f"{name}.{key}": _digest(value)
                for name, state in shard["state"].items()
                for key, value in state.items()
                if torch.is_tensor(value)
            },
        }
        if unit == 1:
            adamw_step(model, optimizer, STEPS)
            out["continued"] = [_digest(p) for p in model.parameters()]

    def resumed(wrap_case: Case, unit: int | None, directory: str) -> list[str]:
        model, _ = _wrap(wrap_case, unit, mesh)
        optimizer = adamw(model)
        load_resume_weights(load_context(model, config, fsdp_wrapped=True), directory, model)
        OptimizerShardStore(shard_store_context(model, optimizer, config)).load(directory)
        adamw_step(model, optimizer, STEPS)
        return [_digest(p) for p in model.parameters()]

    for unit in (1, *UNIT_SIZES):
        out[f"resumed_from_unit{unit}"] = resumed(case, 1, str(tmp / f"unit{unit}"))
    out["zero3_resumed_from_unit2"] = resumed(dataclasses.replace(case, raf=True), None, str(tmp / "unit2"))
    return out


def _worker(rank: int, out: str) -> None:
    mesh = init_device_mesh("cpu", (WORLD,))
    results = {"cases": {}}
    for case in CASES:
        for unit in (1, *UNIT_SIZES):
            results["cases"][f"{case.name}|{unit}"] = _attempt(_train, case, unit, mesh)
    results["torch_group_hooks"] = _torch_group_hooks_case(mesh)
    results["no_recompute_registration"] = _no_recompute_registration_case(mesh)
    results["dtype_blind_units"] = _dtype_blind_units_case(mesh)
    results["no_prefetch"] = {case.name: _no_prefetch_case(case, mesh) for case in PREFETCH_CASES}
    results["no_head_last"] = {case.name: _no_head_last_case(case, mesh) for case in HEAD_LAST_CASES}
    results["torch_forward_prefetch"] = _torch_forward_prefetch_case(mesh)
    results["head_reduce_after_dropped_forwards"] = _attempt(_head_reduce_after_dropped_forwards_case, mesh)
    results["late_output_gradient"] = {
        f"{name}|retain={retain}": _attempt(_late_output_gradient_case, mesh, head_last, retain)
        for name, head_last in (("head_last", True), ("torch", False))
        for retain in (False, True)
    }
    results["resume"] = _attempt(_resume_case, mesh, Path(f"{out}.checkpoints"))
    with open(f"{out}.{rank}", "w") as fh:
        json.dump(results, fh)


def _mesh_4_worker(rank: int, out: str) -> None:
    hsdp_mesh = init_device_mesh("cpu", MESH_4, mesh_dim_names=("dp_replicate", "dp_shard"))
    dp_tp_mesh = init_device_mesh("cpu", MESH_4, mesh_dim_names=("dp", "tp"))
    results = {}
    for case in MESH_4_CASES:
        for unit in (1, *UNIT_SIZES):
            results[f"hsdp|{case.name}|{unit}"] = _attempt(_train, case, unit, hsdp_mesh)
            results[f"tp|{case.name}|{unit}"] = _attempt(_train, case, unit, dp_tp_mesh["dp"], dp_tp_mesh["tp"])
    with open(f"{out}.{rank}", "w") as fh:
        json.dump(results, fh)


def _spawn(worker, tmp_path_factory, name: str, world: int) -> list[dict]:
    out = str(tmp_path_factory.mktemp(name) / "runs")
    run_gloo_ranks(worker, world, out, pg_timeout=PG_TIMEOUT)
    per_rank = []
    for rank in range(world):
        with open(f"{out}.{rank}") as fh:
            per_rank.append(json.load(fh))
    return per_rank


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    return _spawn(_worker, tmp_path_factory, "units", WORLD)


@pytest.fixture(scope="module")
def mesh_4_runs(tmp_path_factory):
    return _spawn(_mesh_4_worker, tmp_path_factory, "units_mesh4", math.prod(MESH_4))


@pytest.fixture
def single_rank_mesh(tmp_path):
    dist.init_process_group("gloo", rank=0, world_size=1, init_method=f"file://{tmp_path / 'pg'}")
    try:
        yield init_device_mesh("cpu", (1,))
    finally:
        dist.destroy_process_group()


def _ok(record: dict, name: str) -> dict:
    if "error" in record:
        pytest.fail(f"{name} raised: {record['error']}")
    return record


def _assert_same_training(results: dict, prefix: str) -> None:
    one = _ok(results[f"{prefix}|1"], f"{prefix}|1")
    for unit in UNIT_SIZES:
        run = _ok(results[f"{prefix}|{unit}"], f"{prefix}|{unit}")
        for key in ("loss", "grads", "weights", "layout"):
            assert run[key] == one[key], f"{prefix} at {unit} layers per group: {key} differs from one-layer groups"


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_units_train_bit_for_bit_like_one_layer_groups(runs, case):
    for rank_runs in runs:
        _assert_same_training(rank_runs["cases"], case.name)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_every_fsdp2_state_settles_after_the_backward(runs, case):
    for rank_runs in runs:
        for unit in (1, *UNIT_SIZES):
            run = _ok(rank_runs["cases"][f"{case.name}|{unit}"], case.name)
            assert run["settled"] == [True] * STEPS, (unit, run["settled"])


@pytest.mark.parametrize("case", DENSE_CASES, ids=lambda case: case.name)
def test_each_unit_is_one_group_reduced_once_per_pass(runs, case):
    """Each forward of a layer checkpointed inside its hooks registers its own post-backward hook, so each reduces
    inside the backward. Hooks running in the recompute hook only the first recompute of a group; torch's final
    callback visits a unit's state once per module and reduces its leftovers itself, so the trainer's completion
    reduces only one-layer groups'."""
    for rank_runs in runs:
        for unit in (1, *UNIT_SIZES):
            run = _ok(rank_runs["cases"][f"{case.name}|{unit}"], case.name)
            layer_groups = math.ceil(case.layers / unit)
            assert run["groups"] == run["param_groups"] == layer_groups + 2, (unit, run["groups"], run["param_groups"])
            hooked_once = case.placement == "call" and case.rows > 1
            after = layer_groups if hooked_once else 0
            inside = layer_groups if case.placement == "call" else layer_groups * case.rows
            assert run["layer_reduces_after_backward"] == [after] * STEPS, (unit, run["layer_reduces_after_backward"])
            assert run["reduces"] == [inside + 2 + after] * STEPS, (unit, run["reduces"])
            one_layer_groups = case.layers if unit == 1 else int(case.layers % unit == 1)
            completed = one_layer_groups if hooked_once else 0
            assert run["completed"] == [completed] * STEPS, (unit, run["completed"])


def test_nested_groups_leave_their_layers_in_one_unit(runs):
    """The layers' own float32 parameters decide their units."""
    case = Case(variant="nested", layers=3)
    for rank_runs in runs:
        for unit in (1, *UNIT_SIZES):
            run = _ok(rank_runs["cases"][f"{case.name}|{unit}"], case.name)
            expected = math.ceil(case.layers / unit) + case.layers + 2
            assert run["groups"] == run["param_groups"] == expected, (unit, run["groups"], run["param_groups"])


def test_a_layer_of_another_dtype_opens_its_own_unit(runs):
    for rank_runs in runs:
        run = _ok(rank_runs["cases"][f"{Case(variant='odd_layer').name}|2"], "odd_layer")
        assert run["groups"] == 3 + 2, run["groups"]


@pytest.mark.parametrize("case", PARTIAL_GC_CASES, ids=lambda case: case.name)
def test_a_partly_checkpointed_unit_reduces_inside_the_backward(runs, case):
    """A unit whose first layer alone is recomputed still reduces from its post-backward hook."""
    for rank_runs in runs:
        for unit in (1, *UNIT_SIZES):
            run = _ok(rank_runs["cases"][f"{case.name}|{unit}"], case.name)
            assert run["layer_reduces_after_backward"] == [0] * STEPS, (unit, run["layer_reduces_after_backward"])


def test_negative_control_torch_group_hooks_crash_a_reentrant_recompute(runs):
    """torch reshards the unit after its last layer's backward, so the first layer recomputes on sharded parameters."""
    for rank_runs in runs:
        error = rank_runs["torch_group_hooks"].get("error", "")
        assert "mixed torch.Tensor and DTensor" in error, rank_runs["torch_group_hooks"]


def test_negative_control_without_the_recompute_registration_the_reduce_waits_for_the_callback(runs):
    for rank_runs in runs:
        run = _ok(rank_runs["no_recompute_registration"], "no_recompute_registration")
        assert all(count > 0 for count in run["layer_reduces_after_backward"]), run["layer_reduces_after_backward"]


def test_negative_control_a_unit_mixing_dtypes_fails_fsdp2s_dtype_check(runs):
    for rank_runs in runs:
        error = rank_runs["dtype_blind_units"].get("error", "")
        assert "uniform original parameter dtype" in error, rank_runs["dtype_blind_units"]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_each_unit_is_gathered_while_the_one_before_computes_under_zero2_only(runs, case):
    """Under ZeRO-2 a group's forward gathers the next unit before the group's first layer computes; under ZeRO-3 a unit
    is gathered after the last layer before it has computed."""
    pairs = 0
    for rank_runs in runs:
        for unit in (1, *UNIT_SIZES):
            run = _ok(rank_runs["cases"][f"{case.name}|{unit}"], case.name)
            order = [tuple(event) for event in run["forward_order"][0]]
            for before, start in itertools.pairwise(run["unit_starts"]):
                pairs += 1
                gathered = order.index(("gather", start))
                if case.raf:
                    assert gathered > order.index(("compute", start - 1)), (unit, start, order)
                else:
                    assert gathered < order.index(("compute", before)), (unit, start, order)
    assert pairs, "no case had two units"


@pytest.mark.parametrize("case", PREFETCH_CASES, ids=lambda case: case.name)
def test_the_prefetch_changes_neither_training_nor_how_often_a_step_gathers(runs, case):
    """The same gathers, forward and backward, and the same losses, gradients and weights as without it."""
    for rank_runs in runs:
        run = _ok(rank_runs["cases"][f"{case.name}|2"], case.name)
        control = _ok(rank_runs["no_prefetch"][case.name], f"{case.name} without the prefetch")
        for key in ("loss", "grads", "weights", "layout", "gathers", "reduces"):
            assert run[key] == control[key], f"{case.name}: {key} differs without the prefetch"


@pytest.mark.parametrize("case", HEAD_LAST_CASES, ids=lambda case: case.name)
def test_the_head_is_gathered_last_and_reduced_inside_a_lone_forwards_backward(runs, case):
    """Under ZeRO-2 the head's group is gathered from the last unit's forward, not ahead of the embedding, and a
    backward of one forward reduces it once the gradient reaches the backbone's output. Several forwards before the
    backward (rows, or the pipeline's microbatches) leave the reduce to the final callback (or the pipeline's own
    post-backward call), as without it."""
    lone = case.rows == 1 and not case.pipeline
    for rank_runs in runs:
        for unit in (1, *UNIT_SIZES):
            run = _ok(rank_runs["cases"][f"{case.name}|{unit}"], case.name)
            order = [tuple(event) for event in run["forward_order"][0]]
            head = order.index(("gather", "head"))
            assert head > order.index(("gather", run["unit_starts"][-1])), (unit, order)
            if lone:
                assert all(step and not any(step) for step in run["head_reduces"]), (unit, run["head_reduces"])
            elif not case.pipeline:
                assert run["head_reduces"] == [[True]] * STEPS, (unit, run["head_reduces"])


def test_an_output_gradient_after_the_head_reduce_gathers_nothing_again(runs):
    """FSDP2's root pre-backward hook, on an output whose gradient comes after the head's early reduce, would gather the
    head again in the backward; the backward gathers nothing, as under FSDP2's own hooks. A second backward over a
    retained graph gathers what the first resharded, the head included, as FSDP2's own hooks do."""
    for rank_runs in runs:
        late = rank_runs["late_output_gradient"]
        for retain in (False, True):
            head_last = _ok(late[f"head_last|retain={retain}"], f"late_output_gradient head_last|retain={retain}")
            torch_hooks = _ok(late[f"torch|retain={retain}"], f"late_output_gradient torch|retain={retain}")
            assert head_last["gathers"] == torch_hooks["gathers"], (
                retain,
                head_last["gathers"],
                torch_hooks["gathers"],
            )
            assert head_last["grads"] == torch_hooks["grads"], retain
            assert head_last["head_reduces"] == [[False] * (1 + retain)] * STEPS, head_last["head_reduces"]
        assert all(backward == 0 for _, backward in late["head_last|retain=False"]["gathers"])


def test_a_dropped_forward_leaves_the_next_backward_its_early_head_reduce(runs):
    """A graph freed without a backward stops counting as outstanding; two live ones leave the reduce to the final
    callback."""
    for rank_runs in runs:
        run = _ok(rank_runs["head_reduce_after_dropped_forwards"], "head_reduce_after_dropped_forwards")
        assert run["dropped"] == [[False]] * STEPS, run
        assert run["two_forwards"] == [True], run


@pytest.mark.parametrize("case", HEAD_LAST_CASES, ids=lambda case: case.name)
def test_gathering_the_head_last_changes_neither_training_nor_how_often_a_step_gathers(runs, case):
    """The same losses, gradients, weights and collective counts as the root's own hooks give, which gather the head
    first and reduce it from the final callback."""
    for rank_runs in runs:
        run = _ok(rank_runs["cases"][f"{case.name}|2"], case.name)
        control = _ok(rank_runs["no_head_last"][case.name], f"{case.name} without the head last")
        for key in ("loss", "grads", "weights", "layout", "gathers", "reduces"):
            assert run[key] == control[key], f"{case.name}: {key} differs without the head last"
        order = [tuple(event) for event in control["forward_order"][0]]
        assert order.index(("gather", "head")) == 0, order
        if not case.pipeline:
            assert all(step and all(step) for step in control["head_reduces"]), control["head_reduces"]


def test_the_head_last_takes_only_an_untied_head_alone_in_the_root(single_rank_mesh):
    """A tied head is the embedding's group's, and a root holding more than its head keeps FSDP2's own hooks."""
    policy = mixed_precision_policy(torch.bfloat16, fp32_reduce=True, cast_forward_inputs=True)

    def wrapped(model: nn.Module) -> nn.Module:
        apply_fsdp2_per_layer(model, single_rank_mesh, policy, False, IdentityParamSet())
        return model

    untied, _ = _build(Case(gc="off", layers=2), None)
    assert fsdp._head_only_root_group(wrapped(untied), untied.model) is not None
    torch.manual_seed(0)
    family, _ = FAMILIES["dense"]
    tied = tiny_family_model(
        family, overrides={"num_hidden_layers": 2, "vocab_size": VOCAB, "tie_word_embeddings": True}
    )
    assert fsdp._head_only_root_group(wrapped(tied), tied.model) is None
    extra, _ = _build(Case(gc="off", layers=2), None)
    extra.register_parameter("logit_bias", nn.Parameter(torch.zeros(VOCAB)))
    assert fsdp._head_only_root_group(wrapped(extra), extra.model) is None


def test_negative_control_torchs_own_forward_prefetch_gathers_in_a_recompute(runs):
    """FSDP2 prefetches from its pre-forward, which a recompute running the hooks reaches after the next unit's backward
    resharded it."""
    for rank_runs in runs:
        run = _ok(rank_runs["cases"][f"{Case(placement='call').name}|2"], "call")
        torch_prefetch = _ok(rank_runs["torch_forward_prefetch"], "torch_forward_prefetch")
        assert [backward for _, backward in run["gathers"]] == [0] * STEPS, run["gathers"]
        assert all(backward > 0 for _, backward in torch_prefetch["gathers"]), torch_prefetch["gathers"]


def test_the_saved_checkpoint_is_the_same_at_every_unit_size(runs):
    for rank_runs in runs:
        resume = _ok(rank_runs["resume"], "resume")
        assert resume["unit1"]["weights"] and resume["unit1"]["moments"]
        for unit in UNIT_SIZES:
            assert resume[f"unit{unit}"] == resume["unit1"], unit


def test_a_run_resumes_across_unit_sizes(runs):
    for rank_runs in runs:
        resume = _ok(rank_runs["resume"], "resume")
        for unit in (1, *UNIT_SIZES):
            assert resume[f"resumed_from_unit{unit}"] == resume["continued"], unit
        assert resume["zero3_resumed_from_unit2"] == resume["continued"]


@pytest.mark.parametrize("mesh", ["hsdp", "tp"])
@pytest.mark.parametrize("case", MESH_4_CASES, ids=lambda case: case.name)
def test_units_on_hsdp_and_tp_meshes_train_bit_for_bit(mesh_4_runs, mesh, case):
    for rank_runs in mesh_4_runs:
        _assert_same_training(rank_runs, f"{mesh}|{case.name}")


@pytest.mark.parametrize(
    ("raf", "budget_layers", "expected"),
    [
        (False, 0, [[0, 1], [2, 3], [4]]),
        (False, 3, [[0, 1, 2], [3, 4]]),
        (False, None, [[0, 1, 2, 3, 4]]),
        (True, None, [[0], [1], [2], [3], [4]]),
    ],
)
def test_the_wrap_grows_units_to_the_byte_budget_under_zero2_and_not_under_zero3(
    single_rank_mesh, raf, budget_layers, expected
):
    """ZeRO-3's backward would hold the running and the prefetched unit gathered. ``budget_layers`` sets the budget to
    that many layers' bytes (``None`` keeps the default, which the tiny layers fit whole); below two layers the unit
    still takes two."""
    model, _ = _build(Case(gc="off", layers=5), None)
    (layer_bytes,) = {sum(p.numel() * p.element_size() for p in layer.parameters()) for layer in model.model.layers}
    budget = fsdp.UNIT_MAX_BYTES if budget_layers is None else budget_layers * layer_bytes
    assert budget_layers is not None or 5 * layer_bytes <= budget
    policy = mixed_precision_policy(torch.bfloat16, fp32_reduce=True, cast_forward_inputs=True)
    with patch.object(fsdp, "UNIT_MAX_BYTES", budget):
        groups = apply_fsdp2_per_layer(model, single_rank_mesh, policy, raf, IdentityParamSet())
    states = [layer._get_fsdp_state() for layer in model.model.layers]
    units = [[index for index, state in enumerate(states) if state is each] for each in dict.fromkeys(states)]
    assert units == expected and groups == len(expected) + 2, (units, groups)


def test_a_units_byte_budget_counts_only_the_parameters_it_shards():
    """EP's FSDP-ignored experts stay out of the budget, so a stack of small non-expert layers grows its units; counted,
    they would keep the two-layer floor."""
    layers = [nn.ModuleDict({"attn": nn.Linear(4, 4), "experts": nn.Linear(64, 64)}) for _ in range(4)]
    attn_bytes = sum(p.numel() * p.element_size() for p in layers[0]["attn"].parameters())
    experts = [IdentityParamSet(layer["experts"].parameters()) for layer in layers]
    nothing = [IdentityParamSet() for _ in layers]
    no_splits = [[] for _ in layers]
    assert fsdp._layer_units(layers, no_splits, experts, 2, None, 3 * attn_bytes) == [[0, 1, 2], [3]]
    assert fsdp._layer_units(layers, no_splits, nothing, 2, None, 3 * attn_bytes) == [[0, 1], [2, 3]]


def test_the_unit_hooks_internals_exist(single_rank_mesh):
    """The FSDP2 members the unit hooks drive, on the installed torch."""
    layers = nn.ModuleList(nn.Linear(4, 4) for _ in range(2))
    fully_shard(list(layers), mesh=single_rank_mesh)
    state = layers[0]._get_fsdp_state()
    assert state is layers[1]._get_fsdp_state() and isinstance(layers[1], FSDPModule)
    assert state._post_forward_hook_handle is state._pre_forward_hook_handle
    assert callable(state._pre_forward) and callable(state._post_forward)
    assert isinstance(state._mp_policy, MixedPrecisionPolicy) and isinstance(state._training_state, TrainingState)
    group = state._fsdp_param_group
    assert (
        callable(group._register_post_backward_hook) and callable(group.unshard) and callable(group.wait_for_unshard)
    )
    assert isinstance(group.is_unsharded, bool) and isinstance(group._training_state, TrainingState)
    state._pre_forward_hook_handle.remove()
    assert all(not module._forward_pre_hooks and not module._forward_hooks for module in layers)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
