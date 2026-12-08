#!/usr/bin/env python
"""Dual-stream overlap gating, CPU fallback, Gemma-4 decoder-layer patch contract, and stream-serialized grad hooks."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.distributed.expert_parallel.families import gemma4 as gemma4_ep
from halo.distributed.expert_parallel.moe_layer import grad_sync
from halo.distributed.expert_parallel.moe_layer import layer as moe_layer
from halo.env import env_pinned


class _FakeStream:
    """Tracks ``wait_stream`` calls for verifying cross-stream ordering without a GPU."""

    def __init__(self, name: str):
        self.name = name
        self.waited_on: list[str] = []

    def wait_stream(self, other: _FakeStream) -> None:
        self.waited_on.append(other.name)


class _DummyGemma4DecoderLayer(GradientCheckpointingLayer):
    """Minimal stand-in matching ``Gemma4TextDecoderLayer``'s attributes and forward contract."""

    def __init__(self, hidden: int = 8, *, enable_moe_block: bool = True, per_layer_dim: int = 0):
        super().__init__()
        self.enable_moe_block = enable_moe_block
        self.hidden_size_per_layer_input = per_layer_dim
        self.input_layernorm = nn.LayerNorm(hidden)
        self.self_attn = _StubAttn(hidden)
        self.post_attention_layernorm = nn.LayerNorm(hidden)
        self.pre_feedforward_layernorm = nn.LayerNorm(hidden)
        self.mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.post_feedforward_layernorm = nn.LayerNorm(hidden)
        self.register_buffer("layer_scalar", torch.tensor([0.75]))
        if enable_moe_block:
            self.router = _StubRouter(hidden)
            self.experts = _StubExperts(hidden)
            self.pre_feedforward_layernorm_2 = nn.LayerNorm(hidden)
            self.post_feedforward_layernorm_1 = nn.LayerNorm(hidden)
            self.post_feedforward_layernorm_2 = nn.LayerNorm(hidden)
        if per_layer_dim:
            self.per_layer_input_gate = nn.Linear(hidden, per_layer_dim, bias=False)
            self.act_fn = nn.GELU()
            self.per_layer_projection = nn.Linear(per_layer_dim, hidden, bias=False)
            self.post_per_layer_input_norm = nn.LayerNorm(hidden)

    def forward(
        self,
        hidden_states: torch.Tensor,
        per_layer_input: torch.Tensor | None = None,
        shared_kv_states=None,
        position_embeddings=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            shared_kv_states=shared_kv_states,
            position_ids=position_ids,
            past_key_values=past_key_values,
            **kwargs,
        )
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.pre_feedforward_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        if self.enable_moe_block:
            hidden_states_1 = self.post_feedforward_layernorm_1(hidden_states)
            hidden_states_flat = residual.reshape(-1, residual.shape[-1])
            _, top_k_weights, top_k_index = self.router(hidden_states_flat)
            hidden_states_2 = self.pre_feedforward_layernorm_2(hidden_states_flat)
            hidden_states_2 = self.experts(hidden_states_2, top_k_index, top_k_weights)
            hidden_states_2 = hidden_states_2.reshape(residual.shape)
            hidden_states_2 = self.post_feedforward_layernorm_2(hidden_states_2)
            hidden_states = hidden_states_1 + hidden_states_2

        hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = residual + hidden_states
        if self.hidden_size_per_layer_input:
            residual = hidden_states
            hidden_states = self.per_layer_input_gate(hidden_states)
            hidden_states = self.act_fn(hidden_states)
            hidden_states = hidden_states * per_layer_input
            hidden_states = self.per_layer_projection(hidden_states)
            hidden_states = self.post_per_layer_input_norm(hidden_states)
            hidden_states = residual + hidden_states
        hidden_states *= self.layer_scalar
        return hidden_states


class _StubAttn(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.proj = nn.Linear(hidden, hidden)

    def forward(self, hidden_states, **_kwargs):
        return self.proj(hidden_states), None


class _StubRouter(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.proj = nn.Linear(hidden, 2)

    def forward(self, x):
        logits = self.proj(x)
        weights = torch.softmax(logits, dim=-1)
        indices = torch.arange(2, device=x.device).expand(x.shape[0], -1)
        return logits, weights, indices


class _StubExperts(gemma4_ep.EPGemma4MoELayer):
    """Subclass of ``EPGemma4MoELayer`` that avoids DeepEP while exercising the ``isinstance`` gate."""

    def __init__(self, hidden: int, ep_size: int = 2):
        nn.Module.__init__(self)
        self.ep_size = ep_size
        self._allow_shared_overlap = True
        self.proj = nn.Linear(hidden, hidden)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        return self.proj(hidden_states) * top_k_weights.sum(dim=-1, keepdim=True)


def test_shared_overlap_enabled_defaults_on_and_respects_zero():
    with env_pinned("HALO_EP_SHARED_OVERLAP", ""):
        assert moe_layer.shared_overlap_enabled() is True
    with env_pinned("HALO_EP_SHARED_OVERLAP", "0"):
        assert moe_layer.shared_overlap_enabled() is False
    with env_pinned("HALO_EP_SHARED_OVERLAP", "1"):
        assert moe_layer.shared_overlap_enabled() is True


def _fake_cuda_tensor(shape: tuple[int, ...]) -> SimpleNamespace:
    numel = 1
    for dim in shape:
        numel *= dim
    return SimpleNamespace(is_cuda=True, ndim=len(shape), shape=shape, numel=lambda n=numel: n)


def test_can_overlap_shared_gates_on_ep_size_device_tokens_compile_env_and_offload():
    layer = _StubExperts(hidden=4, ep_size=2)
    min_tokens = moe_layer._SHARED_OVERLAP_MIN_TOKENS
    cpu_tensor = torch.zeros(min_tokens, 4)
    fake_cuda = _fake_cuda_tensor((min_tokens, 4))
    fake_cuda_3d = _fake_cuda_tensor((2, min_tokens // 2, 4))
    small_cuda_2d = _fake_cuda_tensor((min_tokens - 1, 4))
    small_cuda_3d = _fake_cuda_tensor((1, min_tokens - 1, 4))

    assert layer.can_overlap_shared(cpu_tensor) is False
    with env_pinned("HALO_EP_SHARED_OVERLAP", "1"):
        assert layer.can_overlap_shared(fake_cuda) is True
        assert layer.can_overlap_shared(fake_cuda_3d) is True
        assert layer.can_overlap_shared(small_cuda_2d) is False
        assert layer.can_overlap_shared(small_cuda_3d) is False
    with env_pinned("HALO_EP_SHARED_OVERLAP", "0"):
        assert layer.can_overlap_shared(fake_cuda) is False
    with (
        env_pinned("HALO_EP_SHARED_OVERLAP", "1"),
        patch.object(torch.compiler, "is_compiling", return_value=True),
    ):
        assert layer.can_overlap_shared(fake_cuda) is False

    layer.ep_size = 1
    with env_pinned("HALO_EP_SHARED_OVERLAP", "1"):
        assert layer.can_overlap_shared(fake_cuda) is False

    layer.ep_size = 2
    layer.disable_shared_overlap()
    with env_pinned("HALO_EP_SHARED_OVERLAP", "1"):
        assert layer.can_overlap_shared(fake_cuda) is False


def test_run_with_side_stream_cpu_fallback_preserves_forward_and_backward_grads():
    torch.manual_seed(0)
    x = torch.randn(2, 4, requires_grad=True)
    gamma = torch.randn(2, 4, requires_grad=True)
    w_main = nn.Linear(4, 4)
    w_side = nn.Linear(4, 4)

    main_out, side_out = moe_layer.run_with_side_stream(
        x, lambda x_s, g_s: w_side(x_s) * g_s, lambda: w_main(x), x.device, gamma
    )
    (main_out + side_out).sum().backward()
    got_x, got_g = x.grad.clone(), gamma.grad.clone()

    x.grad = None
    gamma.grad = None
    ref = w_main(x) + w_side(x) * gamma
    ref.sum().backward()

    assert torch.equal(main_out + side_out, ref)
    assert torch.equal(got_x, x.grad)
    assert torch.equal(got_g, gamma.grad)


@pytest.mark.parametrize("per_layer_dim", [0, 4], ids=["no-ple", "with-ple"])
def test_gemma4_decoder_overlap_patch_matches_stock_and_is_idempotent(per_layer_dim):
    class PatchedLayer(_DummyGemma4DecoderLayer):
        pass

    torch.manual_seed(1)
    reference = _DummyGemma4DecoderLayer(hidden=8, enable_moe_block=True, per_layer_dim=per_layer_dim)
    patched = PatchedLayer(hidden=8, enable_moe_block=True, per_layer_dim=per_layer_dim)
    patched.load_state_dict(reference.state_dict())

    gemma4_ep.install_gemma4_decoder_overlap(PatchedLayer)
    wrapped_once = PatchedLayer.forward
    gemma4_ep.install_gemma4_decoder_overlap(PatchedLayer)
    assert PatchedLayer.forward is wrapped_once, "second install must be a no-op"

    # Off CUDA (fallback path): delegates to stock forward cleanly.
    x_ref = torch.randn(2, 3, 8, requires_grad=True)
    x_pat = x_ref.detach().clone().requires_grad_(True)
    ple = torch.randn(2, 3, per_layer_dim) if per_layer_dim else None

    out_ref = reference(x_ref, per_layer_input=ple)
    out_ref.sum().backward()

    wait_calls: list[torch.Tensor] = []
    side_calls = 0

    def spy_wait(tensor: torch.Tensor) -> torch.Tensor:
        wait_calls.append(tensor)
        return tensor

    def spy_side(x, side_fn, main_fn, device, *extra):
        nonlocal side_calls
        side_calls += 1
        return moe_layer.run_with_side_stream(x, side_fn, main_fn, device, *extra)

    with (
        patch.object(patched.experts, "can_overlap_shared", return_value=True),
        patch.object(gemma4_ep, "wait_side_stream_in_backward", spy_wait),
        patch.object(gemma4_ep, "run_with_side_stream", spy_side),
    ):
        out_pat = patched(x_pat, per_layer_input=ple)
        out_pat.sum().backward()

    assert side_calls == 1 and len(wait_calls) == 1
    assert torch.allclose(out_pat, out_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(x_pat.grad, x_ref.grad, atol=1e-6, rtol=1e-6)
    for (name, p_ref), (_, p_pat) in zip(reference.named_parameters(), patched.named_parameters(), strict=True):
        assert torch.allclose(p_pat.grad, p_ref.grad, atol=1e-6, rtol=1e-6), name


def test_gemma4_decoder_patch_keeps_gradient_checkpointing_active():
    class CheckpointedLayer(_DummyGemma4DecoderLayer):
        pass

    gemma4_ep.install_gemma4_decoder_overlap(CheckpointedLayer)
    layer = CheckpointedLayer(hidden=8, enable_moe_block=True).train()
    layer.gradient_checkpointing = True
    checkpoint_calls = 0

    def fake_ckpt(fn, *args):
        nonlocal checkpoint_calls
        checkpoint_calls += 1
        return fn(*args)

    layer._gradient_checkpointing_func = fake_ckpt
    x = torch.randn(2, 3, 8, requires_grad=True)
    layer(x)
    assert checkpoint_calls == 1


def test_dp_average_grad_hook_serializes_non_default_cuda_stream_onto_default():
    side = _FakeStream("side")
    default = _FakeStream("default")
    active = [side]
    reduced_on: list[str] = []
    recorded_streams: list[str] = []

    class _FakeCudaGrad:
        is_cuda = True
        device = torch.device("cpu")

        def record_stream(self, stream):
            recorded_streams.append(stream.name)

    @contextlib.contextmanager
    def fake_stream_ctx(stream):
        prev = active[0]
        active[0] = stream
        try:
            yield
        finally:
            active[0] = prev

    ep_cfg = SimpleNamespace(stage_world_size=2, dp_scope_group=object(), fp32_grad_reduce=False)
    hook = grad_sync.build_dp_average_grad_hook(ep_cfg)
    param = SimpleNamespace(grad=_FakeCudaGrad())

    with (
        patch.object(grad_sync, "should_sync_gradients", return_value=True),
        patch.object(torch.cuda, "current_stream", lambda _dev=None: active[0]),
        patch.object(torch.cuda, "default_stream", lambda _dev=None: default),
        patch.object(torch.cuda, "stream", fake_stream_ctx),
        patch.object(grad_sync, "reduce_grad", lambda *_args, **_kwargs: reduced_on.append(active[0].name)),
    ):
        hook(param)

    assert default.waited_on == ["side"]
    assert recorded_streams == ["default"]
    assert reduced_on == ["default"]
    assert side.waited_on == [], "side stream must not stall waiting on default stream"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
