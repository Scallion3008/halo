#!/usr/bin/env python
"""CPU contract tests for ``fused_residual_add_scalar_mul``, ``gather_rows``, dynamic ``sorted_tokens`` recompute
gating, and Gemma-4 pre-dispatch router ordering."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from halo.distributed.expert_parallel.families import gemma4 as gemma4_ep
from halo.distributed.expert_parallel.moe_layer import compute as compute_mod
from halo.distributed.expert_parallel.moe_layer import layer as moe_layer
from halo.kernels.moe_permute import gather_rows
from halo.kernels.scalar_mul import fused_residual_add_scalar_mul
from tests.cpu.parallelism.test_ep_shared_overlap import _DummyGemma4DecoderLayer


@pytest.mark.parametrize("scalar_grad", [False, True], ids=["buffer-scalar", "param-scalar"])
@pytest.mark.parametrize("scalar_dtype", [torch.bfloat16, torch.float32], ids=["bf16-scalar", "fp32-scalar"])
def test_fused_residual_add_scalar_mul_cpu_matches_eager(scalar_grad, scalar_dtype):
    torch.manual_seed(0)
    a = torch.randn(4, 8, dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn(4, 8, dtype=torch.bfloat16, requires_grad=True)
    s = torch.tensor([0.75], dtype=scalar_dtype, requires_grad=scalar_grad)
    dy = torch.randn_like(a)

    out = fused_residual_add_scalar_mul(a, b, s)
    out.backward(dy)

    a_ref = a.detach().clone().requires_grad_(True)
    b_ref = b.detach().clone().requires_grad_(True)
    s_ref = s.detach().clone().requires_grad_(scalar_grad)
    ref = a_ref + b_ref
    if scalar_grad:
        ref = (ref * s_ref).to(ref.dtype)
    else:
        ref *= s_ref
    ref.backward(dy)

    assert out.dtype == a.dtype
    assert torch.equal(out, ref)
    assert torch.equal(a.grad, a_ref.grad)
    assert torch.equal(b.grad, b_ref.grad)
    if scalar_grad:
        assert torch.equal(s.grad, s_ref.grad)


def test_fused_residual_add_scalar_mul_handles_non_scalar_buffer():
    a = torch.randn(2, 4, requires_grad=True)
    b = torch.randn(2, 4, requires_grad=True)
    s = torch.tensor([0.5, 1.0, 1.5, 2.0])
    out = fused_residual_add_scalar_mul(a, b, s)
    assert torch.allclose(out, (a + b) * s)


def test_gather_rows_cpu_matches_index_select_including_strided_and_empty():
    src = torch.randn(6, 12, dtype=torch.bfloat16)[:, :8]
    assert not src.is_contiguous()
    idx = torch.tensor([3, 0, 5, 3, 1], dtype=torch.long)
    assert torch.equal(gather_rows(src, idx), src.index_select(0, idx))

    empty = torch.empty(0, dtype=torch.long)
    out_empty = gather_rows(src, empty)
    assert out_empty.shape == (0, 8) and out_empty.dtype == src.dtype


def test_should_recompute_sorted_tokens_scales_threshold_on_large_memory_gpu():
    hidden = 2816
    elem_bytes = 2
    # Simulate CUDA tensor metadata without requiring a GPU device.
    fake_16k = SimpleNamespace(is_cuda=True, device=torch.device("cuda", 0), shape=(32768, hidden), element_size=lambda: elem_bytes)
    fake_4kx5 = SimpleNamespace(is_cuda=True, device=torch.device("cuda", 0), shape=(40960, hidden), element_size=lambda: elem_bytes)
    fake_32k = SimpleNamespace(is_cuda=True, device=torch.device("cuda", 0), shape=(65536, hidden), element_size=lambda: elem_bytes)
    n_16k, n_4kx5, n_32k = 131072, 163840, 262144  # 704 MiB, 880 MiB, 1408 MiB

    # 180 GiB B200 keeps 256 MiB threshold -> all three recompute.
    with patch.object(compute_mod, "_device_total_memory", return_value=180 * 1024**3):
        assert compute_mod.EPExpertComputeMixin._should_recompute_sorted_tokens(fake_16k, n_16k, True) is True
        assert compute_mod.EPExpertComputeMixin._should_recompute_sorted_tokens(fake_4kx5, n_4kx5, True) is True
        assert compute_mod.EPExpertComputeMixin._should_recompute_sorted_tokens(fake_32k, n_32k, True) is True

    # 268 GiB B300 raises threshold to 1024 MiB -> 16k and 4kx5 save sorted_tokens; 32k recomputes.
    with patch.object(compute_mod, "_device_total_memory", return_value=268 * 1024**3):
        assert compute_mod.EPExpertComputeMixin._should_recompute_sorted_tokens(fake_16k, n_16k, True) is False
        assert compute_mod.EPExpertComputeMixin._should_recompute_sorted_tokens(fake_4kx5, n_4kx5, True) is False
        assert compute_mod.EPExpertComputeMixin._should_recompute_sorted_tokens(fake_32k, n_32k, True) is True

        # Explicit 0 override still forces recompute (used by unit tests).
        with patch.object(compute_mod, "_RECOMPUTE_SORTED_MIN_BYTES", 0):
            assert compute_mod.EPExpertComputeMixin._should_recompute_sorted_tokens(fake_16k, n_16k, True) is True


def test_gemma4_router_and_pre_norm_run_before_side_stream_launch():
    class OrderedLayer(_DummyGemma4DecoderLayer):
        pass

    gemma4_ep.install_gemma4_decoder_overlap(OrderedLayer)
    layer = OrderedLayer(hidden=8, enable_moe_block=True, per_layer_dim=0)

    events: list[str] = []
    orig_router = layer.router.forward
    orig_pre_ln2 = layer.pre_feedforward_layernorm_2.forward
    orig_experts = layer.experts.forward

    def traced_router(x):
        events.append("router")
        return orig_router(x)

    def traced_pre_ln2(x):
        events.append("pre_ln2")
        return orig_pre_ln2(x)

    def traced_experts(x, idx, w):
        events.append("experts")
        return orig_experts(x, idx, w)

    def traced_side(x, side_fn, main_fn, device, *extra):
        events.append("enter_side_stream")
        return moe_layer.run_with_side_stream(x, side_fn, main_fn, device, *extra)

    x = torch.randn(2, 3, 8, requires_grad=True)
    with (
        patch.object(layer.experts, "can_overlap_shared", return_value=True),
        patch.object(layer.router, "forward", traced_router),
        patch.object(layer.pre_feedforward_layernorm_2, "forward", traced_pre_ln2),
        patch.object(layer.experts, "forward", traced_experts),
        patch.object(gemma4_ep, "run_with_side_stream", traced_side),
    ):
        out = layer(x)
        out.sum().backward()

    assert events == ["router", "pre_ln2", "enter_side_stream", "experts"], events


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
