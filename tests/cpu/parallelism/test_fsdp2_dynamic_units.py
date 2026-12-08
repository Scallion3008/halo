#!/usr/bin/env python
"""Dynamic ZeRO-2 FSDP2 unit sizing and explicit forward prefetching preserve exact training parity while collapsing
small decoder layers into byte-budgeted shard groups."""

from __future__ import annotations

import functools
import json
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState
from torch.distributed.tensor import DTensor
from torch.utils.checkpoint import checkpoint
from transformers.modeling_layers import GradientCheckpointingLayer

import halo.distributed.fsdp as fsdp
from halo.distributed.fsdp import (
    IdentityParamSet,
    apply_fsdp2_per_layer,
    complete_fsdp2_post_backward,
    fsdp2_modules,
    fsdp2_param_groups,
    mixed_precision_policy,
    reject_unfinished_fsdp2_backward,
)
from halo.env import env_pinned
from tests.common.gloo import run_gloo_ranks

WORLD = 2
VOCAB = 64
HIDDEN = 32
STEPS = 2


class _HybridLayer(GradientCheckpointingLayer):
    def __init__(self, kind: str, hidden: int = HIDDEN):
        super().__init__()
        self.kind = kind
        self.norm = nn.LayerNorm(hidden)
        if kind == "dense":
            self.proj1 = nn.Linear(hidden, hidden * 2, bias=False)
            self.proj2 = nn.Linear(hidden * 2, hidden, bias=False)
        else:
            self.ep_weight = nn.Parameter(torch.randn(hidden, hidden) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        if self.kind == "dense":
            return x + self.proj2(F.silu(self.proj1(h)))
        return x + h @ self.ep_weight


class _Backbone(nn.Module):
    def __init__(self, layers: nn.ModuleList, vocab: int = VOCAB, hidden: int = HIDDEN):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = layers
        self.norm = nn.LayerNorm(hidden)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)


class _HybridModel(nn.Module):
    def __init__(self, kinds: list[str], vocab: int = VOCAB, hidden: int = HIDDEN):
        super().__init__()
        self.model = _Backbone(nn.ModuleList(_HybridLayer(k, hidden) for k in kinds), vocab, hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.model(input_ids))


@pytest.fixture
def single_rank_mesh(tmp_path):
    dist.init_process_group("gloo", rank=0, world_size=1, init_method=f"file://{tmp_path / 'pg'}")
    try:
        yield init_device_mesh("cpu", (1,))
    finally:
        dist.destroy_process_group()


def _sized_layer(num_elements: int, dtype: torch.dtype = torch.bfloat16) -> nn.Module:
    layer = nn.Module()
    layer.weight = nn.Parameter(torch.empty(num_elements, dtype=dtype))
    return layer


def test_layer_units_packs_small_layers_within_byte_budget_and_respects_floor():
    # 20 small layers of 16 KiB each (in bf16) with a 64 KiB budget and cap 6 -> 4 layers/unit (5 units).
    small_layers = [_sized_layer(8192) for _ in range(20)]
    splits = [[] for _ in small_layers]
    left_out = [IdentityParamSet() for _ in small_layers]
    units = fsdp._layer_units(
        small_layers,
        splits,
        left_out,
        layers_per_unit=2,
        max_layers_per_unit=6,
        target_unit_bytes=64 * 1024,
        param_dtype=torch.bfloat16,
    )
    assert units == [list(range(i, i + 4)) for i in range(0, 20, 4)], units

    # Large layers (each 128 KiB > 64 KiB budget) still keep the floor of 2 layers/unit.
    large_layers = [_sized_layer(65536) for _ in range(6)]
    units_large = fsdp._layer_units(
        large_layers,
        [[] for _ in large_layers],
        [IdentityParamSet() for _ in large_layers],
        layers_per_unit=2,
        max_layers_per_unit=6,
        target_unit_bytes=64 * 1024,
        param_dtype=torch.bfloat16,
    )
    assert units_large == [[0, 1], [2, 3], [4, 5]], units_large


def test_layer_units_budget_excludes_ignored_and_split_params_and_stops_at_boundaries():
    layers = []
    left_out = []
    splits = []
    for index in range(10):
        layer = nn.Module()
        layer.dense = nn.Parameter(torch.empty(4096, dtype=torch.bfloat16))  # 8 KiB
        layer.ep = nn.Parameter(torch.empty(1024 * 1024, dtype=torch.bfloat16))  # 2 MiB ignored
        layer.router = nn.Linear(4, 4, bias=False)  # split off in fp32
        layers.append(layer)
        left_out.append(IdentityParamSet([layer.ep]))
        splits.append([layer.router])

    # Without excluding layer.ep, no unit could exceed 2 layers; excluding it lets 4 layers fit in 32 KiB.
    calls = [1, 1, 1, 1, 2, 2, 2, 2, 1, 1]
    units = fsdp._layer_units(
        layers,
        splits,
        left_out,
        layers_per_unit=2,
        calls=calls,
        max_layers_per_unit=6,
        target_unit_bytes=32 * 1024,
        param_dtype=torch.bfloat16,
    )
    assert units == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]], units

    # A dtype boundary splits even when under the byte budget.
    layers[2].dense = nn.Parameter(torch.empty(4096, dtype=torch.float32))
    units_dtype = fsdp._layer_units(
        layers,
        splits,
        left_out,
        layers_per_unit=2,
        max_layers_per_unit=6,
        target_unit_bytes=32 * 1024,
        param_dtype=torch.bfloat16,
    )
    assert units_dtype[0] == [0, 1] and units_dtype[1] == [2], units_dtype


def test_apply_fsdp2_per_layer_sizes_units_dynamically_under_zero2_and_wires_prefetch(single_rank_mesh):
    kinds = ["dense", "moe"] * 12  # 24 layers -> max_layers = 24 // 5 = 4 -> 6 decoder units
    policy = mixed_precision_policy(torch.bfloat16, fp32_reduce=True, cast_forward_inputs=True)

    # Dynamic sizing + forward prefetch on under ZeRO-2.
    model = _HybridModel(kinds)
    ignored = [p for n, p in model.named_parameters() if n.endswith("ep_weight")]
    with env_pinned("HALO_FSDP_UNIT_TARGET_MIB", "384"), env_pinned("HALO_FSDP_FORWARD_PREFETCH", "1"):
        groups = apply_fsdp2_per_layer(model, single_rank_mesh, policy, False, IdentityParamSet(ignored))
    states = [layer._get_fsdp_state() for layer in model.model.layers]
    units = [[i for i, st in enumerate(states) if st is each] for each in dict.fromkeys(states)]
    assert [len(u) for u in units] == [4] * 6 and groups == 8, (units, groups)
    assert model._get_fsdp_state()._states_to_forward_prefetch == [model.model._get_fsdp_state()]
    assert model.model._get_fsdp_state()._states_to_forward_prefetch == [model.model.layers[0]._get_fsdp_state()]
    for unit_idx in range(len(units) - 1):
        src = model.model.layers[units[unit_idx][0]]
        dst = model.model.layers[units[unit_idx + 1][0]]
        assert src._get_fsdp_state()._states_to_forward_prefetch == [dst._get_fsdp_state()]
    assert model.model.layers[units[-1][0]]._get_fsdp_state()._states_to_forward_prefetch == []

    # Env kill-switches disable dynamic sizing and forward prefetch independently.
    model_fixed = _HybridModel(kinds)
    ignored_fixed = [p for n, p in model_fixed.named_parameters() if n.endswith("ep_weight")]
    with env_pinned("HALO_FSDP_UNIT_TARGET_MIB", "0"), env_pinned("HALO_FSDP_FORWARD_PREFETCH", "0"):
        groups_fixed = apply_fsdp2_per_layer(
            model_fixed, single_rank_mesh, policy, False, IdentityParamSet(ignored_fixed)
        )
    assert groups_fixed == 12 + 2
    assert model_fixed._get_fsdp_state()._states_to_forward_prefetch == []
    assert model_fixed.model._get_fsdp_state()._states_to_forward_prefetch == []
    assert all(layer._get_fsdp_state()._states_to_forward_prefetch == [] for layer in model_fixed.model.layers)

    # ZeRO-3 keeps 1 layer per unit even when HALO_FSDP_UNIT_TARGET_MIB is non-zero.
    model_z3 = _HybridModel(kinds)
    ignored_z3 = [p for n, p in model_z3.named_parameters() if n.endswith("ep_weight")]
    with env_pinned("HALO_FSDP_UNIT_TARGET_MIB", "384"):
        groups_z3 = apply_fsdp2_per_layer(model_z3, single_rank_mesh, policy, True, IdentityParamSet(ignored_z3))
    assert groups_z3 == 24 + 2


def _checkpoint_layer_calls(layers: nn.ModuleList) -> None:
    for layer in layers:
        if not layer.gradient_checkpointing:
            continue
        layer.gradient_checkpointing = False
        base = type(layer)

        def checkpointed_call(self, *args, _base=base, **kwargs):
            return self._gradient_checkpointing_func(functools.partial(_base.__call__, self, **kwargs), *args)

        layer.__class__ = type(base.__name__, (base,), {"__call__": checkpointed_call})


def _run_gloo_case(rank: int, mesh, kinds: list[str], gc_mode: str, placement: str, dynamic: bool) -> dict:
    torch.manual_seed(0)
    # No FSDP2 cast reaches the ignored ep_weight parameter.
    model = _HybridModel(kinds).to(torch.bfloat16)
    if gc_mode != "off":
        use_reentrant = gc_mode != "nonreentrant"
        for idx, layer in enumerate(model.model.layers):
            if gc_mode == "selective_dense_only":
                ckpt = layer.kind == "dense"
            elif gc_mode == "selective_first_unckpt":
                ckpt = idx % 4 != 0
            elif gc_mode == "selective_last_unckpt":
                ckpt = idx % 4 != 3
            else:
                ckpt = True
            layer.gradient_checkpointing = ckpt
            layer._gradient_checkpointing_func = functools.partial(checkpoint, use_reentrant=use_reentrant)
        if placement == "call":
            _checkpoint_layer_calls(model.model.layers)

    ignored = [p for n, p in model.named_parameters() if n.endswith("ep_weight")]
    policy = mixed_precision_policy(torch.bfloat16, fp32_reduce=True, cast_forward_inputs=True)
    target = "384" if dynamic else "0"
    prefetch = "1" if dynamic else "0"
    with env_pinned("HALO_FSDP_UNIT_TARGET_MIB", target), env_pinned("HALO_FSDP_FORWARD_PREFETCH", prefetch):
        group_count = apply_fsdp2_per_layer(model, mesh, policy, False, IdentityParamSet(ignored))

    groups = fsdp2_param_groups(model)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.05, foreach=False)
    losses = []
    for step in range(STEPS):
        gen = torch.Generator().manual_seed(100 * step + rank)
        ids = torch.randint(0, VOCAB, (1, 10), generator=gen)
        logits = model(ids).float()
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), ids[:, 1:].reshape(-1))
        loss.backward()
        completed = complete_fsdp2_post_backward(groups)
        reject_unfinished_fsdp2_backward(groups)
        assert completed == 0
        for param in ignored:
            if param.grad is not None:
                dist.all_reduce(param.grad)
                param.grad /= WORLD
        losses.append(float(loss.detach()))
        opt.step()
        opt.zero_grad(set_to_none=True)
        states = {id(s): s for s in (m._get_fsdp_state() for m in fsdp2_modules(model))}.values()
        assert all(s._training_state == TrainingState.IDLE for s in states)

    weights = [
        (p.to_local() if isinstance(p, DTensor) else p).detach().float().flatten().tolist() for p in model.parameters()
    ]
    return {"groups": group_count, "losses": losses, "weights": weights}


def _gloo_worker(rank: int, out_path: str) -> None:
    mesh = init_device_mesh("cpu", (WORLD,))
    kinds = ["dense", "moe"] * 10  # 20 layers -> 5 dynamic 4-layer units vs 10 fixed 2-layer units
    cases = [
        ("off", "forward"),
        ("nonreentrant", "forward"),
        ("reentrant", "forward"),
        ("reentrant", "call"),
        ("selective_dense_only", "forward"),
        ("selective_first_unckpt", "forward"),
        ("selective_last_unckpt", "forward"),
        ("selective_dense_only", "call"),
    ]
    out = {}
    for gc_mode, placement in cases:
        base = _run_gloo_case(rank, mesh, kinds, gc_mode, placement, dynamic=False)
        dyn = _run_gloo_case(rank, mesh, kinds, gc_mode, placement, dynamic=True)
        out[f"{gc_mode}_{placement}"] = {"base": base, "dyn": dyn}
    Path(f"{out_path}.{rank}").write_text(json.dumps(out))


def test_dynamic_units_and_forward_prefetch_train_bit_for_bit_across_gc_modes(tmp_path):
    out_prefix = str(tmp_path / "dyn_gloo")
    run_gloo_ranks(_gloo_worker, WORLD, out_prefix)
    for rank in range(WORLD):
        data = json.loads(Path(f"{out_prefix}.{rank}").read_text())
        for name, pair in data.items():
            assert pair["base"]["groups"] == 12, (name, pair["base"]["groups"])
            assert pair["dyn"]["groups"] == 7, (name, pair["dyn"]["groups"])
            assert pair["dyn"]["losses"] == pair["base"]["losses"], f"{name} rank {rank}: loss mismatch"
            assert pair["dyn"]["weights"] == pair["base"]["weights"], f"{name} rank {rank}: weight mismatch"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
