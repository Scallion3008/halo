#!/usr/bin/env python
"""``ep_buffer_backend: auto`` takes DeepEP's V1 buffer only for the shape measured faster on it, a whole job that is one
node-local 2-rank dispatch group on a Hopper GPU with at least ``AUTO_LEGACY_NUM_SMS`` SMs, and sizes and runs that
buffer on ``AUTO_LEGACY_NUM_SMS`` unless HALO_DEEPEP_NUM_SMS pins a count; every other shape, and every explicit name,
keeps its backend. DeepEP is a recorder here."""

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
H200_SMS = 132
HIDDEN = 2880


def _dispatcher(ep_size: int, *, spans_domains: bool = False) -> SimpleNamespace:
    return SimpleNamespace(ep_size=ep_size, spans_domains=spans_domains, hidden_dim=HIDDEN, dispatch_group=object())


def _host(monkeypatch, *, hopper=True, sms=H200_SMS, world=2, gpus_per_node=2):
    monkeypatch.setattr(backends_mod, "is_hopper_gpu", lambda: hopper)
    monkeypatch.setattr(backends_mod, "_device_sm_count", lambda: sms)
    monkeypatch.setattr(backends_mod, "get_global_world_size", lambda: world)
    monkeypatch.setattr(backends_mod, "get_local_world_size", lambda: gpus_per_node)


@pytest.mark.parametrize(
    ("host", "ep_size", "spans_domains", "expected"),
    [
        pytest.param({}, 2, False, "legacy", id="whole-2-gpu-hopper-job"),
        pytest.param({"world": 2, "gpus_per_node": 8}, 2, False, "legacy", id="2-gpu-job-on-an-8-gpu-host"),
        pytest.param({"hopper": False}, 2, False, "elastic", id="not-hopper"),
        pytest.param({"sms": 78}, 2, False, "elastic", id="hopper-with-fewer-sms"),
        pytest.param({"world": 8, "gpus_per_node": 8}, 2, False, "elastic", id="ep2-beside-other-groups"),
        pytest.param({"world": 4, "gpus_per_node": 2}, 2, False, "elastic", id="ep2-on-each-of-two-nodes"),
        pytest.param({"world": 4, "gpus_per_node": 4}, 4, False, "elastic", id="ep4"),
        pytest.param({}, 2, True, "elastic", id="across-nvlink-domains"),
        pytest.param({"gpus_per_node": 1}, 2, False, "elastic", id="across-os-nodes"),
    ],
)
def test_auto_takes_v1_only_for_a_whole_two_gpu_hopper_job(monkeypatch, host, ep_size, spans_domains, expected):
    _host(monkeypatch, **host)
    dispatcher = _dispatcher(ep_size, spans_domains=spans_domains)
    assert resolve_ep_buffer_backend(dispatcher, "auto") == expected
    assert type(build_ep_backend(dispatcher, "auto")) is _TYPES[expected]


@pytest.mark.parametrize("name", ["elastic", "legacy"])
def test_an_explicit_backend_is_kept_on_the_shape_auto_moves(monkeypatch, name):
    _host(monkeypatch)
    assert resolve_ep_buffer_backend(_dispatcher(2), name) == name
    assert type(build_ep_backend(_dispatcher(2), name)) is _TYPES[name]


@pytest.fixture
def v1_buffer(monkeypatch):
    """A fresh DeepEP V1 ``Buffer`` class per test. Its SM count is class state, as DeepEP's is, and its size hint
    grows with it, as DeepEP's channel count does."""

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
            return SimpleNamespace(get_nvl_buffer_size_hint=lambda hidden_bytes, ranks: hidden_bytes * Buffer.num_sms)

        get_combine_config = get_dispatch_config

    monkeypatch.setattr(backends_mod, "deep_ep", lambda: SimpleNamespace(Buffer=Buffer))
    monkeypatch.setattr(backends_mod._Arena, "_registry", {})
    _host(monkeypatch)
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
def test_an_auto_chosen_v1_buffer_is_sized_and_run_on_the_measured_sm_count(
    monkeypatch, v1_buffer, name, pinned, expected
):
    monkeypatch.setattr(backends_mod, "DEEPEP_NUM_SMS", pinned)
    build_ep_backend(_dispatcher(2), name).ensure(num_tokens=128, num_topk=4, deterministic=False)
    assert len(v1_buffer.built) == 1, "the V1 buffer was not built"
    assert v1_buffer.num_sms == expected
    assert v1_buffer.built[0]["num_nvl_bytes"] == HIDDEN * 2 * expected, "the buffer was sized before the SM pin"


def test_an_odd_pinned_sm_count_is_refused_on_v1_with_the_way_out(monkeypatch, v1_buffer):
    monkeypatch.setattr(backends_mod, "DEEPEP_NUM_SMS", 45)
    with pytest.raises(ValueError, match="must be even.*ep_buffer_backend='elastic'"):
        build_ep_backend(_dispatcher(2), "auto").ensure(num_tokens=128, num_topk=4, deterministic=False)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
