#!/usr/bin/env python
"""Per-step host walks the step skips: the clip's parameter list is taken once per model object, the deferred EP sweep
classifies the parameters once per model until a ``requires_grad`` flag flips, and the router aux weight unwraps the
model once per model object. Each memo returns what a fresh walk would."""

from types import MethodType, SimpleNamespace

import pytest
import torch
import torch.nn as nn
from transformers import Trainer

import halo.trainers.sft as sft_module
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin
from halo.trainers.sft import DistributedSFTTrainer


class _CountingWalks(nn.Module):
    def __init__(self):
        super().__init__()
        self.expert = nn.Linear(2, 2)
        self.dense = nn.Linear(2, 2)
        self.walks = 0

    def named_parameters(self, *args, **kwargs):
        self.walks += 1
        return super().named_parameters(*args, **kwargs)


class _Accelerator:
    def __init__(self):
        self.clipped = []

    def clip_grad_norm_(self, parameters, max_norm, norm_type=2):
        self.clipped.append(list(parameters))
        return torch.tensor(1.0)


class _Clipper(GradientClippingMixin):
    _has_mixed_mesh_grads = Trainer._has_mixed_mesh_grads
    _mixed_mesh_grad_norm = Trainer._mixed_mesh_grad_norm


def _clipper(fp16: bool = False):
    me = object.__new__(_Clipper)
    me.accelerator = _Accelerator()
    me.args = SimpleNamespace(max_grad_norm=1.0, fp16=fp16)
    return me


def test_the_clip_lists_the_parameters_once_per_model():
    me, model = _clipper(), _CountingWalks()
    me._clip_grad_norm(model)
    me._clip_grad_norm(model)
    assert model.walks == 1
    assert me.accelerator.clipped == [list(model.parameters())] * 2

    other = _CountingWalks()
    me._clip_grad_norm(other)
    assert other.walks == 1
    assert me.accelerator.clipped[-1] == list(other.parameters())


def test_fp16_takes_hf_own_clip(monkeypatch):
    calls = []
    monkeypatch.setattr(Trainer, "_clip_grad_norm", lambda self, model: calls.append(model), raising=True)

    class _Composed(GradientClippingMixin, Trainer):
        pass

    me = object.__new__(_Composed)
    me.args = SimpleNamespace(max_grad_norm=1.0, fp16=True)
    model = _CountingWalks()
    me._clip_grad_norm(model)
    assert calls == [model]


def _host(models: list[nn.Module]):
    host = SimpleNamespace(
        _get_sharded_expert_param_ids=lambda: {id(models[0].expert.weight)},
        _get_ep_param_ids=set,
        _top_level_model=lambda: models[0],
    )
    host._classify_deferred_params = MethodType(DistributedTrainerMixin._classify_deferred_params, host)
    return host


def test_the_classes_are_walked_once_and_rebuilt_when_a_flag_flips():
    model = _CountingWalks()
    host = _host([model])
    ep_cfg = SimpleNamespace(is_deferred_dp=False)

    first = host._classify_deferred_params(ep_cfg)
    assert host._classify_deferred_params(ep_cfg) is first
    assert model.walks == 1

    model.dense.bias.requires_grad_(False)
    expert, world, replica = host._classify_deferred_params(ep_cfg)
    assert model.walks == 2
    assert [id(p) for p in expert] == [id(model.expert.weight)]
    assert {id(p) for p in world} == {id(model.expert.bias), id(model.dense.weight)}
    assert replica == []


def test_another_model_or_ep_config_is_classified_afresh():
    models = [_CountingWalks()]
    host = _host(models)
    ep_cfg = SimpleNamespace(is_deferred_dp=False)
    first = host._classify_deferred_params(ep_cfg)

    host._classify_deferred_params(SimpleNamespace(is_deferred_dp=False))
    assert models[0].walks == 2

    models[0] = _CountingWalks()
    expert, world, _ = host._classify_deferred_params(ep_cfg)
    assert models[0].walks == 1
    assert [id(p) for p in expert] == [id(models[0].expert.weight)]
    assert {id(p) for p in world} == {id(models[0].expert.bias), id(models[0].dense.weight), id(models[0].dense.bias)}
    assert first[1] is not world


class _AuxHost:
    _weigh_router_aux_loss = DistributedSFTTrainer._weigh_router_aux_loss
    label_smoother = None
    compute_loss_func = None
    current_gradient_accumulation_steps = 2
    args = SimpleNamespace(average_tokens_across_devices=False)


def test_the_aux_weight_unwraps_once_per_model_and_reads_the_coefficient_each_step(monkeypatch):
    unwrapped = []

    def counting_unwrap(model):
        unwrapped.append(model)
        return model.inner

    monkeypatch.setattr(sft_module, "base_transformers_model", counting_unwrap)
    host = _AuxHost()
    model = SimpleNamespace(training=True, inner=SimpleNamespace(config=SimpleNamespace(router_aux_loss_coef=0.5)))

    def weigh(on):
        return host._weigh_router_aux_loss(on, torch.tensor(1.0), {"aux_loss": torch.tensor(4.0)}, 3).item()

    # loss - coef x aux (the forward's term) + coef x aux / accumulation
    assert weigh(model) == 1.0 - 2.0 + 1.0
    model.inner.config.router_aux_loss_coef = 0.25
    assert weigh(model) == 1.0 - 1.0 + 0.5
    assert unwrapped == [model]

    other = SimpleNamespace(training=True, inner=SimpleNamespace(config=SimpleNamespace(router_aux_loss_coef=1.0)))
    assert weigh(other) == 1.0 - 4.0 + 2.0
    assert unwrapped == [model, other]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
