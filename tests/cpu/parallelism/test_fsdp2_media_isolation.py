#!/usr/bin/env python
"""FSDP2 isolation of unused media towers on text-only SFT, media-input refusal, and targeted grad-presence syncs."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy
from torch.distributed.tensor import DTensor

from halo.distributed import fsdp
from halo.distributed.fsdp import (
    IdentityParamSet,
    apply_fsdp2_per_layer,
    complete_fsdp2_post_backward,
    fsdp2_param_groups,
)


class _CompositeBackbone(nn.Module):
    """Matches Gemma-4 / Qwen-VL composite nesting: ``model.language_model.layers``, ``model.vision_tower``,
    ``model.embed_vision``."""

    def __init__(self, hidden: int = 8, vocab: int = 16):
        super().__init__()
        self.language_model = nn.Module()
        self.language_model.embed_tokens = nn.Embedding(vocab, hidden)
        self.language_model.layers = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(2)])
        self.language_model.norm = nn.LayerNorm(hidden)
        self.vision_tower = nn.Sequential(nn.Linear(hidden, hidden), nn.Linear(hidden, hidden))
        self.embed_vision = nn.Linear(hidden, hidden)

    def forward(self, input_ids: torch.Tensor, pixel_values: torch.Tensor | None = None) -> torch.Tensor:
        x = self.language_model.embed_tokens(input_ids)
        if pixel_values is not None:
            x = x + self.embed_vision(self.vision_tower(pixel_values))
        for layer in self.language_model.layers:
            x = layer(x)
        return self.language_model.norm(x)


class _CompositeForCausalLM(nn.Module):
    def __init__(self, hidden: int = 8, vocab: int = 16):
        super().__init__()
        self.config = SimpleNamespace(vision_config=SimpleNamespace(hidden_size=hidden))
        self.model = _CompositeBackbone(hidden=hidden, vocab=vocab)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        input_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.lm_head(self.model(input_ids, pixel_values=pixel_values))


@pytest.fixture
def one_gloo_rank(tmp_path):
    dist.init_process_group("gloo", rank=0, world_size=1, init_method=f"file://{tmp_path / 'pg'}")
    try:
        yield
    finally:
        dist.destroy_process_group()


def test_separate_media_groups_isolates_towers_and_never_unshards_on_text(one_gloo_rank):
    model = _CompositeForCausalLM()
    mesh = init_device_mesh("cpu", (1,))
    agreed: list[nn.Module] = []

    with patch.object(fsdp, "_agree_grad_presence_before_reducing", side_effect=agreed.append):
        apply_fsdp2_per_layer(
            model, mesh, MixedPrecisionPolicy(), False, IdentityParamSet(), separate_media_groups=True
        )

    assert isinstance(model.model.vision_tower, FSDPModule)
    assert isinstance(model.model.embed_vision, FSDPModule)
    assert all(isinstance(p, DTensor) for p in model.model.vision_tower.parameters())
    assert all(isinstance(p, DTensor) for p in model.model.embed_vision.parameters())
    assert agreed == [], "isolated media towers must leave embed_backbone and root free of grad-presence syncs"

    tower_group = model.model.vision_tower._get_fsdp_state()._fsdp_param_group
    embed_vision_group = model.model.embed_vision._get_fsdp_state()._fsdp_param_group
    backbone_group = model.model._get_fsdp_state()._fsdp_param_group
    assert tower_group is not backbone_group and embed_vision_group is not backbone_group

    # Text-only forward + backward must never unshard the isolated media groups.
    tower_unshards = 0
    orig_unshard = tower_group.unshard

    def count_unshard(*args, **kwargs):
        nonlocal tower_unshards
        tower_unshards += 1
        return orig_unshard(*args, **kwargs)

    tower_group.unshard = count_unshard
    ids = torch.tensor([[1, 2, 3]])
    model(input_ids=ids, pixel_values=None).sum().backward()
    complete_fsdp2_post_backward(fsdp2_param_groups(model))

    assert tower_unshards == 0
    assert not tower_group.is_unsharded and not embed_vision_group.is_unsharded


@pytest.mark.parametrize("key", ["pixel_values", "pixel_values_videos", "input_features"])
def test_separate_media_groups_refuses_media_inputs_loudly(one_gloo_rank, key):
    model = _CompositeForCausalLM()
    mesh = init_device_mesh("cpu", (1,))
    apply_fsdp2_per_layer(model, mesh, MixedPrecisionPolicy(), False, IdentityParamSet(), separate_media_groups=True)

    ids = torch.tensor([[1, 2, 3]])
    media = torch.randn(1, 3, 8)
    with pytest.raises(ValueError, match="separate_media_groups=True"):
        model(input_ids=ids, **{key: media})


def test_agree_grad_presence_attaches_only_to_groups_holding_trainable_media_params(one_gloo_rank):
    mesh = init_device_mesh("cpu", (1,))

    # VLM mode with trainable vision tower: attaches ONLY to embed_backbone (not root model).
    trainable_vlm = _CompositeForCausalLM()
    agreed_trainable: list[nn.Module] = []
    with patch.object(fsdp, "_agree_grad_presence_before_reducing", side_effect=agreed_trainable.append):
        apply_fsdp2_per_layer(
            trainable_vlm, mesh, MixedPrecisionPolicy(), False, IdentityParamSet(), separate_media_groups=False
        )
    assert agreed_trainable == [trainable_vlm.model]

    # VLM mode with frozen vision tower: attaches to NEITHER group.
    frozen_vlm = _CompositeForCausalLM()
    for param in (*frozen_vlm.model.vision_tower.parameters(), *frozen_vlm.model.embed_vision.parameters()):
        param.requires_grad_(False)
    agreed_frozen: list[nn.Module] = []
    with patch.object(fsdp, "_agree_grad_presence_before_reducing", side_effect=agreed_frozen.append):
        apply_fsdp2_per_layer(
            frozen_vlm, mesh, MixedPrecisionPolicy(), False, IdentityParamSet(), separate_media_groups=False
        )
    assert agreed_frozen == []


def test_agree_unsharded_grad_presence_skips_tolist_when_all_local_present():
    p0 = nn.Parameter(torch.ones(2, 2))
    p0.grad = torch.ones(2, 2)
    p1 = nn.Parameter(torch.ones(2, 2))
    p1.grad = torch.ones(2, 2)

    class _FakeFSDPMeshInfo(fsdp.FSDPMeshInfo):
        def __init__(self):
            pass

    fake_group = SimpleNamespace(
        device=torch.device("cpu"),
        mesh_info=_FakeFSDPMeshInfo(),
        _reduce_scatter_process_group=object(),
        fsdp_params=[
            SimpleNamespace(sharded_param=p0, unsharded_param=p0, unsharded_accumulated_grad=None),
            SimpleNamespace(sharded_param=p1, unsharded_param=p1, unsharded_accumulated_grad=None),
        ],
    )
    reduces: list[torch.Tensor] = []

    with (
        patch.object(fsdp.dist, "all_reduce", side_effect=lambda t, **_kw: reduces.append(t.clone())),
        patch.object(torch.Tensor, "tolist", side_effect=AssertionError("tolist must not run when all(local)")),
    ):
        fsdp._agree_unsharded_grad_presence(fake_group)

    assert len(reduces) == 1, "all_reduce must still run for collective symmetry with peers"


def test_agree_unsharded_grad_presence_zero_fills_missing_grad_when_peer_holds_one():
    p0 = nn.Parameter(torch.ones(2, 2))
    p0.grad = torch.ones(2, 2)
    p1 = nn.Parameter(torch.ones(2, 2))
    p1.grad = None

    class _FakeFSDPMeshInfo(fsdp.FSDPMeshInfo):
        def __init__(self):
            pass

    fake_group = SimpleNamespace(
        device=torch.device("cpu"),
        mesh_info=_FakeFSDPMeshInfo(),
        _reduce_scatter_process_group=object(),
        fsdp_params=[
            SimpleNamespace(sharded_param=p0, unsharded_param=p0, unsharded_accumulated_grad=None),
            SimpleNamespace(sharded_param=p1, unsharded_param=p1, unsharded_accumulated_grad=None),
        ],
    )

    def peer_has_both(tensor, op=None, group=None):
        tensor.fill_(1)

    with patch.object(fsdp.dist, "all_reduce", side_effect=peer_has_both):
        fsdp._agree_unsharded_grad_presence(fake_group)

    assert p1.grad is not None and torch.equal(p1.grad, torch.zeros_like(p1))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
