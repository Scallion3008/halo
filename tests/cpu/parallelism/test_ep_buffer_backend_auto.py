#!/usr/bin/env python
"""``ep_buffer_backend: auto`` takes DeepEP's V1 buffer only for the shape measured faster on it, a node-local 2-rank
dispatch group on Hopper, and runs that buffer on ``AUTO_LEGACY_NUM_SMS`` unless HALO_DEEPEP_NUM_SMS pins a count;
every other group, and every explicit name, keeps its backend. DeepEP is a recorder here."""

from types import SimpleNamespace

import pytest

from halo.distributed.expert_parallel.deepep import backends as backends_mod
from halo.distributed.expert_parallel.deepep.backends import (
    AUTO_LEGACY_NUM_SMS,
    build_ep_backend,
    resolve_ep_buffer_backend,
)

_TYPES = {"elastic": backends_mod._ElasticBackend, "legacy": backends_mod._LegacyBackend}
# DeepEP V1's class default, which a buffer keeps when nothing pins a count.
V1_DEFAULT_NUM_SMS = 20


def _dispatcher(ep_size: int, *, spans_domains: bool = False) -> SimpleNamespace:
    return SimpleNamespace(ep_size=ep_size, spans_domains=spans_domains, hidden_dim=2880, dispatch_group=object())


@pytest.mark.parametrize(
    ("hopper", "ep_size", "spans_domains", "gpus_per_node", "expected"),
    [
        pytest.param(True, 2, False, 8, "legacy", id="hopper-ep2-of-8"),
        pytest.param(True, 2, False, 2, "legacy", id="hopper-ep2-of-2"),
        pytest.param(False, 2, False, 8, "elastic", id="not-hopper"),
        pytest.param(True, 4, False, 8, "elastic", id="ep4"),
        pytest.param(True, 8, False, 8, "elastic", id="ep8"),
        pytest.param(True, 2, True, 8, "elastic", id="across-nvlink-domains"),
        pytest.param(True, 2, False, 1, "elastic", id="across-os-nodes"),
    ],
)
def test_auto_takes_v1_only_for_a_node_local_two_rank_hopper_group(
    monkeypatch, hopper, ep_size, spans_domains, gpus_per_node, expected
):
    monkeypatch.setattr(backends_mod, "is_hopper_gpu", lambda: hopper)
    monkeypatch.setattr(backends_mod, "get_local_world_size", lambda: gpus_per_node)
    dispatcher = _dispatcher(ep_size, spans_domains=spans_domains)
    assert resolve_ep_buffer_backend(dispatcher, "auto") == expected
    assert type(build_ep_backend(dispatcher, "auto")) is _TYPES[expected]


@pytest.mark.parametrize("name", ["elastic", "legacy"])
def test_an_explicit_backend_is_kept_on_the_shape_auto_moves(monkeypatch, name):
    monkeypatch.setattr(backends_mod, "is_hopper_gpu", lambda: True)
    monkeypatch.setattr(backends_mod, "get_local_world_size", lambda: 8)
    assert resolve_ep_buffer_backend(_dispatcher(2), name) == name
    assert type(build_ep_backend(_dispatcher(2), name)) is _TYPES[name]


@pytest.fixture
def v1_buffer(monkeypatch):
    """A fresh DeepEP V1 ``Buffer`` class per test: its SM count is class state, as DeepEP's is."""

    class Buffer:
        num_sms = V1_DEFAULT_NUM_SMS
        built: list = []

        def __init__(self, group, **kwargs):
            Buffer.built.append(kwargs)

        @classmethod
        def set_num_sms(cls, num_sms: int) -> None:
            cls.num_sms = num_sms

        @staticmethod
        def get_dispatch_config(num_ranks: int):
            return SimpleNamespace(get_nvl_buffer_size_hint=lambda hidden_bytes, ranks: hidden_bytes * ranks)

        get_combine_config = get_dispatch_config

    monkeypatch.setattr(backends_mod, "deep_ep", lambda: SimpleNamespace(Buffer=Buffer))
    monkeypatch.setattr(backends_mod._Arena, "_registry", {})
    monkeypatch.setattr(backends_mod, "is_hopper_gpu", lambda: True)
    monkeypatch.setattr(backends_mod, "get_local_world_size", lambda: 8)
    return Buffer


@pytest.mark.parametrize(
    ("name", "pinned", "expected"),
    [
        pytest.param("auto", 0, AUTO_LEGACY_NUM_SMS, id="auto"),
        pytest.param("legacy", 0, V1_DEFAULT_NUM_SMS, id="explicit-legacy"),
        pytest.param("auto", 64, 64, id="auto-pinned"),
        pytest.param("legacy", 64, 64, id="explicit-legacy-pinned"),
    ],
)
def test_an_auto_chosen_v1_buffer_runs_on_the_measured_sm_count(monkeypatch, v1_buffer, name, pinned, expected):
    monkeypatch.setattr(backends_mod, "DEEPEP_NUM_SMS", pinned)
    backend = build_ep_backend(_dispatcher(2), name)
    backend.ensure(num_tokens=128, num_topk=4, deterministic=False)
    assert len(v1_buffer.built) == 1, "the V1 buffer was not built"
    assert v1_buffer.num_sms == expected


def test_an_odd_pinned_sm_count_is_refused_on_v1(monkeypatch, v1_buffer):
    monkeypatch.setattr(backends_mod, "DEEPEP_NUM_SMS", 45)
    with pytest.raises(ValueError, match="must be even"):
        build_ep_backend(_dispatcher(2), "auto").ensure(num_tokens=128, num_topk=4, deterministic=False)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
