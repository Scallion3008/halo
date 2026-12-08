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


class _TiedCompositeForCausalLM(_CompositeForCausalLM):
    """Ties ``lm_head`` to ``language_model.embed_tokens`` (Gemma 4 shape), leaving only 1D ``norm`` in ``model``."""

    def __init__(self, hidden: int = 8, vocab: int = 16):
        super().__init__(hidden=hidden, vocab=vocab)
        self.lm_head.weight = self.model.language_model.embed_tokens.weight


def test_tied_composite_bundles_1d_final_norm_into_root_and_matches_base(one_gloo_rank):
    """When tied embeddings live in root and media towers are isolated, 1D norm stays in root so no tiny group forms."""
    torch.manual_seed(0)
    ref = _TiedCompositeForCausalLM()
    isolated = _TiedCompositeForCausalLM()
    isolated.load_state_dict(ref.state_dict())

    mesh = init_device_mesh("cpu", (1,))
    apply_fsdp2_per_layer(ref, mesh, MixedPrecisionPolicy(), False, IdentityParamSet(), separate_media_groups=False)
    apply_fsdp2_per_layer(
        isolated, mesh, MixedPrecisionPolicy(), False, IdentityParamSet(), separate_media_groups=True
    )

    assert not isinstance(isolated.model, FSDPModule), "1D-only embed_backbone must fold into root"
    assert isinstance(isolated, FSDPModule)
    root_group = isolated._get_fsdp_state()._fsdp_param_group
    root_param_ids = {id(fp.sharded_param) for fp in root_group.fsdp_params}
    assert id(isolated.model.language_model.norm.weight) in root_param_ids
    assert id(isolated.model.language_model.norm.bias) in root_param_ids
    assert id(isolated.lm_head.weight) in root_param_ids

    tower_group = isolated.model.vision_tower._get_fsdp_state()._fsdp_param_group
    ids = torch.tensor([[1, 2, 3]])
    ref_loss = ref(input_ids=ids).sum()
    iso_loss = isolated(input_ids=ids).sum()
    assert torch.equal(iso_loss.detach(), ref_loss.detach())
    ref_loss.backward()
    iso_loss.backward()
    complete_fsdp2_post_backward(fsdp2_param_groups(ref))
    complete_fsdp2_post_backward(fsdp2_param_groups(isolated))

    assert not tower_group.is_unsharded
    for (name, p_iso), (_, p_ref) in zip(isolated.named_parameters(), ref.named_parameters(), strict=True):
        if p_ref.grad is None:
            assert p_iso.grad is None, name
        else:
            assert p_iso.grad is not None, name
            assert torch.equal(p_iso.grad.to_local(), p_ref.grad.to_local()), name


def test_nvls_pci_order_guard_disables_separate_media_only_when_unsafe(one_gloo_rank, monkeypatch):
    """Out-of-order PCI GPUs on NCCL < 2.32.6 with NVLS enabled disable tiny non-folded backbone groups."""
    mesh = init_device_mesh("cpu", (1,))

    def _props(bus_id: int):
        return SimpleNamespace(pci_domain_id=0, pci_bus_id=bus_id, pci_device_id=0)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: _props(4 if i == 0 else 1))
    monkeypatch.setattr(torch.cuda.nccl, "version", lambda: (2, 27, 5))
    monkeypatch.delenv("NCCL_NVLS_ENABLE", raising=False)
    assert fsdp._nccl_nvls_reorders_small_groups() is True

    # Untied tiny _CompositeForCausalLM has a 128-elem 2D embed_tokens in embed_backbone -> guard disables isolation.
    unsafe_model = _CompositeForCausalLM()
    apply_fsdp2_per_layer(
        unsafe_model, mesh, MixedPrecisionPolicy(), False, IdentityParamSet(), separate_media_groups=True
    )
    assert not isinstance(unsafe_model.model.vision_tower, FSDPModule)

    # NCCL >= 2.32.6 or NVLS disabled or ascending PCI order all allow isolation.
    monkeypatch.setattr(torch.cuda.nccl, "version", lambda: (2, 32, 6))
    assert fsdp._nccl_nvls_reorders_small_groups() is False
    monkeypatch.setattr(torch.cuda.nccl, "version", lambda: (2, 27, 5))
    monkeypatch.setenv("NCCL_NVLS_ENABLE", "0")
    assert fsdp._nccl_nvls_reorders_small_groups() is False
    monkeypatch.delenv("NCCL_NVLS_ENABLE", raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: _props(1 if i == 0 else 4))
    assert fsdp._nccl_nvls_reorders_small_groups() is False


@pytest.mark.parametrize("raf", [False, True], ids=["zero2", "zero3"])
def test_layer_unit_prefetch_wires_forward_and_zero3_backward(one_gloo_rank, monkeypatch, raf):
    mesh = init_device_mesh("cpu", (1,))
    num_layers = 2 * fsdp.LAYERS_PER_UNIT

    class _MultiUnitLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(16, 8)
            self.model.layers = nn.ModuleList([nn.Linear(8, 8) for _ in range(num_layers)])
            self.lm_head = nn.Linear(8, 16, bias=False)

    monkeypatch.setenv("HALO_FSDP_PREFETCH", "1")
    model = _MultiUnitLM()
    apply_fsdp2_per_layer(model, mesh, MixedPrecisionPolicy(), raf, IdentityParamSet())
    stride = fsdp.layers_per_shard_group(raf)
    heads = [model.model.layers[i] for i in range(0, num_layers, stride)]
    assert len(heads) >= 2
    for i in range(len(heads) - 1):
        fwd = heads[i]._get_fsdp_state()._states_to_forward_prefetch
        assert fwd == [heads[i + 1]._get_fsdp_state()]
        bwd = heads[i + 1]._get_fsdp_state()._states_to_backward_prefetch
        assert bwd == ([heads[i]._get_fsdp_state()] if raf else [])

    monkeypatch.setenv("HALO_FSDP_PREFETCH", "0")
    model_off = _MultiUnitLM()
    apply_fsdp2_per_layer(model_off, mesh, MixedPrecisionPolicy(), raf, IdentityParamSet())
    for layer in model_off.model.layers:
        assert layer._get_fsdp_state()._states_to_forward_prefetch == []
        assert layer._get_fsdp_state()._states_to_backward_prefetch == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
