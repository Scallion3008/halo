#!/usr/bin/env python
"""The deferred grad sweep classifies the parameters once per model and reuses the classes on every later optimizer
step, until a parameter's ``requires_grad`` flips or the model object changes."""

from types import MethodType, SimpleNamespace

import torch.nn as nn

from halo.trainers.distributed_trainer import DistributedTrainerMixin


class _CountingWalks(nn.Module):
    def __init__(self):
        super().__init__()
        self.expert = nn.Linear(2, 2)
        self.dense = nn.Linear(2, 2)
        self.walks = 0

    def named_parameters(self, *args, **kwargs):
        self.walks += 1
        return super().named_parameters(*args, **kwargs)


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


def test_another_model_object_is_classified_afresh():
    models = [_CountingWalks()]
    host = _host(models)
    ep_cfg = SimpleNamespace(is_deferred_dp=False)
    first = host._classify_deferred_params(ep_cfg)

    models[0] = _CountingWalks()
    expert, world, _ = host._classify_deferred_params(ep_cfg)
    assert models[0].walks == 1
    assert [id(p) for p in expert] == [id(models[0].expert.weight)]
    assert {id(p) for p in world} == {id(models[0].expert.bias), id(models[0].dense.weight), id(models[0].dense.bias)}
    assert first[1] is not world
