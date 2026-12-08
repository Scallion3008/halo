#!/usr/bin/env python
"""Combine-phase side-stream overlap ordering and reentrant-GC deferred shared-expert recompute."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.utils.checkpoint as ckpt

from halo.distributed.expert_parallel.deepep import backends as ep_backends
from halo.distributed.expert_parallel.deepep import dispatcher as ep_dispatcher
from halo.distributed.expert_parallel.moe_layer import layer as moe_layer
from halo.env import env_pinned
from halo.models.gradient_checkpointing import scoped_checkpoint_func


class _FakeStream:
    """Tracks stream waits and kernel ordering without a GPU."""

    def __init__(self, name: str, events: list[str] | None = None):
        self.name = name
        self.device = torch.device("cpu")
        self.waited_on: list[str] = []
        self._events = events

    def wait_stream(self, other: _FakeStream) -> None:
        self.waited_on.append(other.name)
        if self._events is not None:
            self._events.append(f"{self.name}.wait({other.name})")


class _CpuLoopbackBackend:
    """Minimal DeepEP backend stub that logs dispatch/combine calls and passes tensors through."""

    accepts_strided_input = False

    def __init__(self, events: list[str]):
        self.events = events
        self._next_handle = 0

    def ensure(self, _num_tokens: int, _num_topk: int, *, deterministic: bool) -> None:
        return None

    def dispatch_forward(self, x, topk_idx, topk_weights):
        self._next_handle += 1
        handle = f"h{self._next_handle}"
        self.events.append(f"dispatch_fwd:{handle}")
        return x.clone(), topk_idx.clone(), topk_weights.clone(), handle, (x.shape[0],)

    def dispatch_backward(self, grad_recv_x, grad_recv_topk_weights, handle):
        self.events.append(f"dispatch_bwd:{handle}")
        return grad_recv_x.clone(), grad_recv_topk_weights

    def combine_forward(self, x, _topk_weights, handle):
        self.events.append(f"combine_fwd:{handle}")
        return x.clone()

    def combine_backward(self, grad_combined_x, handle):
        self.events.append(f"combine_bwd:{handle}")
        return grad_combined_x.clone()

    def clear_pending_zero_padded(self) -> None:
        return None


class _FakeMoELayer(moe_layer.EPMoELayerBase):
    """Minimal ``EPMoELayerBase`` subclass exercising ``_dispatch_compute_combine_shared`` on CPU."""

    def __init__(self, hidden: int, events: list[str], *, use_fc2_proj: bool = False):
        nn.Module.__init__(self)
        self.ep_size = 2
        self.expert_tp_size = 1
        self.expert_tp_group = None
        self.num_experts = 2
        self.experts_per_rank = 1
        self.top_k = 1
        self._allow_shared_overlap = True
        self._capture_routing = False
        self._perf = lambda _name: contextlib.nullcontext()
        self._pending_combine_side_stream = None
        self._capture_combine_slots = None
        self._pending_deferred_side = None
        self._events = events

        self.dispatcher = object.__new__(ep_dispatcher.DeepEPDispatcher)
        self.dispatcher._noop = False
        self.dispatcher._live = False
        self.dispatcher.backend = _CpuLoopbackBackend(events)

        self.router = nn.Linear(hidden, 2, bias=False)
        self.expert_proj = nn.Linear(hidden, hidden, bias=False)
        self.fc2_proj = nn.Linear(hidden, hidden, bias=False) if use_fc2_proj else nn.Identity()
        self.shared_up = nn.Linear(hidden, hidden * 2, bias=False)
        self.shared_down = nn.Linear(hidden * 2, hidden, bias=False)

    def _warm_expert_kernels(self, *_args, **_kwargs) -> None:
        return None

    def _record_expert_load(self, _experts: torch.Tensor) -> None:
        return None

    def expert_named_params(self) -> list:
        return [("expert_proj.weight", self.expert_proj.weight)]

    def _compute_experts(self, recv_x, _recv_topk_idx, recv_topk_weights, _input_dtype, *, recv_counts=None):
        self._events.append("experts_fwd")
        return self.expert_proj(recv_x) * recv_topk_weights.to(recv_x.dtype)

    def _dispatch_compute_combine(self, flat, experts, weights, input_dtype):
        routed = super()._dispatch_compute_combine(flat, experts, weights, input_dtype)
        return self.fc2_proj(routed)

    def _shared_fn(self, hidden_states: torch.Tensor) -> torch.Tensor:
        self._events.append("shared_fwd")
        return self.shared_down(torch.relu(self.shared_up(hidden_states)).square())

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        flat = hidden_states.view(-1, orig_shape[-1])
        logits = self.router(flat)
        weights, experts = torch.topk(torch.sigmoid(logits), k=1, dim=-1)
        return self._dispatch_compute_combine_shared(
            flat,
            experts.long(),
            weights.float(),
            hidden_states.dtype,
            orig_shape,
            self._shared_fn,
            side_inputs=(hidden_states,),
        )


@contextlib.contextmanager
def _fake_cuda_streams(events: list[str], *, force_overlap: bool = True):
    """Patch CUDA stream hooks so ``run_with_side_stream`` and deferred replay execute on CPU tensors."""
    current = _FakeStream("current", events)
    side = _FakeStream("side", events)
    active = [current]
    orig_is_cuda = torch.Tensor.is_cuda

    @contextlib.contextmanager
    def fake_stream_ctx(stream: _FakeStream):
        prev = active[0]
        active[0] = stream
        events.append(f"enter:{stream.name}")
        try:
            yield
        finally:
            active[0] = prev
            events.append(f"exit:{stream.name}")

    def fake_record_stream(self, stream: _FakeStream) -> None:
        events.append(f"record:{stream.name}")

    with (
        patch.object(ep_dispatcher, "deep_ep", lambda: SimpleNamespace(topk_idx_t=torch.int64)),
        patch.object(moe_layer, "_side_stream_for", lambda _dev: side),
        patch.object(torch.cuda, "current_stream", lambda _dev=None: active[0]),
        patch.object(torch.cuda, "stream", fake_stream_ctx),
        patch.object(torch.Tensor, "record_stream", fake_record_stream),
        patch.object(
            moe_layer.EPMoELayerBase,
            "can_overlap_shared",
            lambda self, _t: force_overlap and self._allow_shared_overlap and moe_layer.shared_overlap_enabled(),
        ),
        # Allow ``run_with_side_stream``'s ``if not x.is_cuda`` check to take the dual-stream path on CPU.
        patch.object(torch.Tensor, "is_cuda", property(lambda _self: force_overlap))
        if force_overlap
        else contextlib.nullcontext(),
    ):
        _ = orig_is_cuda
        yield current, side


def _copy_weights(dst: _FakeMoELayer, src: _FakeMoELayer) -> None:
    dst.load_state_dict(src.state_dict())


def _assert_grads_equal(got: nn.Module, ref: nn.Module, x_got: torch.Tensor, x_ref: torch.Tensor) -> None:
    assert torch.equal(x_got.grad, x_ref.grad), "input grad mismatch"
    for (name, p_got), (_, p_ref) in zip(got.named_parameters(), ref.named_parameters(), strict=True):
        assert (p_got.grad is None) == (p_ref.grad is None), name
        if p_got.grad is not None:
            assert torch.equal(p_got.grad, p_ref.grad), f"param grad mismatch: {name}"


def test_run_with_side_stream_enqueues_main_before_side_and_matches_grads():
    events: list[str] = []
    torch.manual_seed(0)
    x_ref = torch.randn(2, 4, requires_grad=True)
    x_got = x_ref.detach().clone().requires_grad_(True)
    w_main = nn.Linear(4, 4, bias=False)
    w_side = nn.Linear(4, 4, bias=False)

    ref_out = w_main(x_ref) + w_side(x_ref)
    ref_out.sum().backward()
    ref_wm, ref_ws = w_main.weight.grad.clone(), w_side.weight.grad.clone()
    w_main.zero_grad()
    w_side.zero_grad()

    def main_fn():
        events.append("main_fn")
        return w_main(x_got)

    def side_fn(xs):
        events.append("side_fn")
        return w_side(xs)

    with _fake_cuda_streams(events):
        main_out, side_out = moe_layer.run_with_side_stream(x_got, side_fn, main_fn, x_got.device)
        (main_out + side_out).sum().backward()

    assert events.index("main_fn") < events.index("side_fn"), f"main_fn must enqueue before side_fn: {events}"
    assert torch.equal(main_out + side_out, ref_out)
    assert torch.equal(x_got.grad, x_ref.grad)
    assert torch.equal(w_main.weight.grad, ref_wm)
    assert torch.equal(w_side.weight.grad, ref_ws)


@pytest.mark.parametrize("post_norm", [False, True], ids=["residual-only", "post-moe-layernorm"])
def test_reentrant_gc_defers_shared_recompute_to_combine_backward_and_matches_exact(post_norm: bool):
    torch.manual_seed(1)
    events_ref: list[str] = []
    events_got: list[str] = []
    ref_layer = _FakeMoELayer(hidden=8, events=events_ref)
    got_layer = _FakeMoELayer(hidden=8, events=events_got)
    _copy_weights(got_layer, ref_layer)
    norm_ref = nn.LayerNorm(8) if post_norm else nn.Identity()
    norm_got = nn.LayerNorm(8) if post_norm else nn.Identity()
    if post_norm:
        norm_got.load_state_dict(norm_ref.state_dict())

    x_ref = torch.randn(2, 4, 8, requires_grad=True)
    x_got = x_ref.detach().clone().requires_grad_(True)

    with env_pinned("HALO_EP_SHARED_OVERLAP", "0"), _fake_cuda_streams(events_ref, force_overlap=False):
        out_ref = norm_ref(x_ref + ref_layer(x_ref))
        out_ref.square().mean().backward()

    scoped = scoped_checkpoint_func(lambda fn, *args: ckpt.checkpoint(fn, *args, use_reentrant=True))

    def block(inp: torch.Tensor) -> torch.Tensor:
        return norm_got(inp + got_layer(inp))

    with env_pinned("HALO_EP_SHARED_OVERLAP", "1"), _fake_cuda_streams(events_got):
        out_got = scoped(block, x_got)
        out_got.square().mean().backward()

    assert torch.equal(out_got, out_ref)
    _assert_grads_equal(got_layer, ref_layer, x_got, x_ref)
    if post_norm:
        _assert_grads_equal(norm_got, norm_ref, x_got, x_ref)

    # Pass 1: shared_fwd runs once AFTER combine_fwd is enqueued; Pass 2 (recompute): ZERO shared_fwd;
    # Pass 3 (backward): shared_fwd runs once AFTER combine_bwd on the side stream.
    shared_indices = [i for i, e in enumerate(events_got) if e == "shared_fwd"]
    assert len(shared_indices) == 2, f"expected 1 fwd + 1 deferred bwd shared_fwd, got {events_got}"
    combine_fwd_idx = events_got.index("combine_fwd:h1")
    combine_bwd_idx = events_got.index("combine_bwd:h1")
    dispatch_bwd_idx = events_got.index("dispatch_bwd:h1")
    assert combine_fwd_idx < shared_indices[0] < combine_bwd_idx, events_got
    assert combine_bwd_idx < shared_indices[1] < dispatch_bwd_idx, events_got


def test_reentrant_gc_falls_back_cleanly_when_fc2_transforms_combine():
    torch.manual_seed(2)
    events_ref: list[str] = []
    events_got: list[str] = []
    ref_layer = _FakeMoELayer(hidden=8, events=events_ref, use_fc2_proj=True)
    got_layer = _FakeMoELayer(hidden=8, events=events_got, use_fc2_proj=True)
    _copy_weights(got_layer, ref_layer)

    x_ref = torch.randn(2, 4, 8, requires_grad=True)
    x_got = x_ref.detach().clone().requires_grad_(True)

    with env_pinned("HALO_EP_SHARED_OVERLAP", "0"), _fake_cuda_streams(events_ref, force_overlap=False):
        out_ref = x_ref + ref_layer(x_ref)
        out_ref.square().mean().backward()

    scoped = scoped_checkpoint_func(lambda fn, *args: ckpt.checkpoint(fn, *args, use_reentrant=True))

    with env_pinned("HALO_EP_SHARED_OVERLAP", "1"), _fake_cuda_streams(events_got):
        out_got = scoped(lambda inp: inp + got_layer(inp), x_got)
        out_got.square().mean().backward()

    assert torch.equal(out_got, out_ref)
    _assert_grads_equal(got_layer, ref_layer, x_got, x_ref)
    # Fallback runs shared_fwd in Pass 1 and Pass 2 (before combine_bwd), not deferred.
    shared_indices = [i for i, e in enumerate(events_got) if e == "shared_fwd"]
    assert len(shared_indices) == 2 and shared_indices[1] < events_got.index("combine_bwd:h1"), events_got


def test_non_reentrant_gc_keeps_eager_recompute_and_matches_exact():
    torch.manual_seed(3)
    events_ref: list[str] = []
    events_got: list[str] = []
    ref_layer = _FakeMoELayer(hidden=8, events=events_ref)
    got_layer = _FakeMoELayer(hidden=8, events=events_got)
    _copy_weights(got_layer, ref_layer)

    x_ref = torch.randn(2, 4, 8, requires_grad=True)
    x_got = x_ref.detach().clone().requires_grad_(True)

    with env_pinned("HALO_EP_SHARED_OVERLAP", "0"), _fake_cuda_streams(events_ref, force_overlap=False):
        out_ref = x_ref + ref_layer(x_ref)
        out_ref.square().mean().backward()

    scoped = scoped_checkpoint_func(lambda fn, *args: ckpt.checkpoint(fn, *args, use_reentrant=False))

    with env_pinned("HALO_EP_SHARED_OVERLAP", "1"), _fake_cuda_streams(events_got):
        out_got = scoped(lambda inp: inp + got_layer(inp), x_got)
        out_got.square().mean().backward()

    assert torch.equal(out_got, out_ref)
    _assert_grads_equal(got_layer, ref_layer, x_got, x_ref)


def test_reentrant_gc_looped_layer_defers_each_call_independently():
    torch.manual_seed(4)
    events_ref: list[str] = []
    events_got: list[str] = []
    ref_layer = _FakeMoELayer(hidden=8, events=events_ref)
    got_layer = _FakeMoELayer(hidden=8, events=events_got)
    _copy_weights(got_layer, ref_layer)

    x_ref = torch.randn(2, 4, 8, requires_grad=True)
    x_got = x_ref.detach().clone().requires_grad_(True)

    def two_pass(layer: _FakeMoELayer, inp: torch.Tensor) -> torch.Tensor:
        h = inp + layer(inp)
        return h + layer(h)

    with env_pinned("HALO_EP_SHARED_OVERLAP", "0"), _fake_cuda_streams(events_ref, force_overlap=False):
        out_ref = two_pass(ref_layer, x_ref)
        out_ref.square().mean().backward()

    scoped = scoped_checkpoint_func(lambda fn, *args: ckpt.checkpoint(fn, *args, use_reentrant=True))

    with env_pinned("HALO_EP_SHARED_OVERLAP", "1"), _fake_cuda_streams(events_got):
        out_got = scoped(lambda inp: two_pass(got_layer, inp), x_got)
        out_got.square().mean().backward()

    assert torch.equal(out_got, out_ref)
    _assert_grads_equal(got_layer, ref_layer, x_got, x_ref)
    # 2 calls in Pass 1 + 2 deferred calls in backward (one after combine_bwd:h2, one after combine_bwd:h1).
    shared_indices = [i for i, e in enumerate(events_got) if e == "shared_fwd"]
    assert len(shared_indices) == 4, events_got
    assert events_got.index("combine_bwd:h2") < shared_indices[2] < events_got.index("dispatch_bwd:h2"), events_got
    assert events_got.index("combine_bwd:h1") < shared_indices[3] < events_got.index("dispatch_bwd:h1"), events_got


def test_no_gc_overlaps_after_combine_and_matches_exact():
    torch.manual_seed(5)
    events_ref: list[str] = []
    events_got: list[str] = []
    ref_layer = _FakeMoELayer(hidden=8, events=events_ref)
    got_layer = _FakeMoELayer(hidden=8, events=events_got)
    _copy_weights(got_layer, ref_layer)

    x_ref = torch.randn(2, 4, 8, requires_grad=True)
    x_got = x_ref.detach().clone().requires_grad_(True)

    with env_pinned("HALO_EP_SHARED_OVERLAP", "0"), _fake_cuda_streams(events_ref, force_overlap=False):
        out_ref = x_ref + ref_layer(x_ref)
        out_ref.square().mean().backward()

    with env_pinned("HALO_EP_SHARED_OVERLAP", "1"), _fake_cuda_streams(events_got):
        out_got = x_got + got_layer(x_got)
        out_got.square().mean().backward()

    assert torch.equal(out_got, out_ref)
    _assert_grads_equal(got_layer, ref_layer, x_got, x_ref)
    assert events_got.index("combine_fwd:h1") < events_got.index("shared_fwd"), events_got


def test_row_strided_layout_and_cpu_unpad_and_add_helpers():
    wide_2d = torch.randn(6, 16)
    sliced_2d = wide_2d[:, :12]
    assert moe_layer._row_strided_layout(sliced_2d) == (6, 12, 16)
    assert moe_layer._row_strided_layout(sliced_2d.contiguous()) is None

    sliced_3d = sliced_2d.view(2, 3, 12)
    assert moe_layer._row_strided_layout(sliced_3d) == (6, 12, 16)
    # Transposed outer dims do not flatten linearly over row_stride.
    assert moe_layer._row_strided_layout(sliced_3d.transpose(0, 1)) is None

    rhs = torch.randn(2, 3, 12)
    assert torch.equal(moe_layer._add_routed_shared(sliced_3d, rhs), sliced_3d + rhs)

    unpadded = ep_backends._unpad_hidden_dim(wide_2d, 12)
    assert unpadded.is_contiguous()
    assert torch.equal(unpadded, sliced_2d)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
