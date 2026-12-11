#!/usr/bin/env python
"""CPU contract tests for Round-4 direct ``CompiledKernel.run`` dispatch caches, stream-local scratchpads,
cache invalidation on ``device_caches.clear()``, alignment/specialization fallback guards, and fast dispatch paths."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from halo.kernels import fused_glu, fused_router, indexed_scale, moe_permute, moe_route_sort, qk_norm_rope, scalar_mul

_DIRECT_LAUNCH_MODULES = (
    ("qk_norm_rope", qk_norm_rope),
    ("fused_glu", fused_glu),
    ("fused_router", fused_router),
    ("moe_route_sort", moe_route_sort),
    ("moe_permute", moe_permute),
    ("indexed_scale", indexed_scale),
    ("scalar_mul", scalar_mul),
)


class _FakeKernel:
    """Mimics Triton's ``JITFunction`` with ``device_caches`` for CPU cache-lifecycle testing."""

    def __init__(self) -> None:
        self.device_caches: dict[int, tuple[dict, object]] = {}
        self.jit_calls: int = 0
        self.direct_calls: list[tuple] = []

    def __getitem__(self, grid):
        def _launch(*args, **kwargs):
            self.jit_calls += 1
            backing = self.device_caches.setdefault(0, ({}, None))[0]
            backing[len(backing)] = "bin"
            return SimpleNamespace(
                run=lambda *r_args: self.direct_calls.append(r_args),
                function="fn_handle",
                packed_metadata="meta_handle",
            )

        return _launch


@pytest.mark.parametrize(("name", "mod"), _DIRECT_LAUNCH_MODULES)
def test_compiled_cache_invalidates_on_device_caches_clear_and_ignores_non_compiled(name, mod):
    kernel = _FakeKernel()
    cache: dict[tuple, tuple] = {}
    key = (0, torch.bfloat16, 256)

    # Empty cache misses.
    assert mod._lookup_compiled(kernel, 0, cache, key) is None

    # Non-CompiledKernel return (e.g. TRITON_INTERPRET=1 returning None) is never cached.
    mod._store_compiled(kernel, 0, cache, key, None)
    assert cache == {}

    # Populate via simulated JIT call.
    ck = kernel[(4,)](1, 2)
    mod._store_compiled(kernel, 0, cache, key, ck)
    entry = mod._lookup_compiled(kernel, 0, cache, key)
    assert entry is not None and entry[2] == "fn_handle" and entry[3] == "meta_handle", name

    # Clearing Triton's device_caches (e.g. in test_fused_moe_adjoint.py) must invalidate the fast cache.
    kernel.device_caches.clear()
    assert mod._lookup_compiled(kernel, 0, cache, key) is None, f"{name}: stale hit after device_caches.clear()"

    # Clearing the inner per-device dict must also invalidate the fast cache.
    ck2 = kernel[(4,)](1, 2)
    mod._store_compiled(kernel, 0, cache, key, ck2)
    assert mod._lookup_compiled(kernel, 0, cache, key) is not None
    kernel.device_caches[0][0].clear()
    assert mod._lookup_compiled(kernel, 0, cache, key) is None, f"{name}: stale hit after inner dict clear"


def test_qk_norm_rope_alignment_and_precondition_helpers():
    # Aligned contiguous bf16 tensor (8 * 2 = 16 bytes) passes _is_vec_aligned; odd-stride view fails.
    base = torch.empty(2, 4, 8, 32, dtype=torch.bfloat16)
    aligned = base if base.data_ptr() % 16 == 0 else base.clone()
    if aligned.data_ptr() % 16 == 0:
        assert qk_norm_rope._is_vec_aligned(aligned) is True
    odd_strided = torch.empty(2, 4, 8, 34, dtype=torch.bfloat16)[:, :, :, :32]
    assert qk_norm_rope._is_vec_aligned(odd_strided) is False

    # Unaligned pointer slice fails _is_vec_aligned.
    shifted = torch.empty(2, 4, 8, 33, dtype=torch.bfloat16)[:, :, :, 1:]
    assert qk_norm_rope._is_vec_aligned(shifted) is False


def test_stream_scratch_isolates_streams_and_bypasses_cuda_graph_capture():
    qk_norm_rope._bwd_dw_scratch.clear()
    moe_route_sort._sort_scratch.clear()
    scalar_mul._partials_scratch.clear()
    indexed_scale._bwd_partials_scratch.clear()
    fused_router._dscale_elem_scratch.clear()

    dev = torch.device("cpu")
    with patch("torch.cuda.is_current_stream_capturing", return_value=False):
        # qk_norm_rope: slots 0 and 1 on the same stream must never alias, and different streams never alias.
        q0 = qk_norm_rope._stream_dw_scratch(dev, 0, 1001, 0, 8, 32)
        k0 = qk_norm_rope._stream_dw_scratch(dev, 0, 1001, 1, 4, 32)
        q1 = qk_norm_rope._stream_dw_scratch(dev, 0, 2002, 0, 8, 32)
        assert q0.data_ptr() != k0.data_ptr()
        assert q0.data_ptr() != q1.data_ptr()
        # Same stream + same slot reuses backing storage without reallocating when smaller/equal.
        q0_reuse = qk_norm_rope._stream_dw_scratch(dev, 0, 1001, 0, 4, 32)
        assert q0_reuse.data_ptr() == q0.data_ptr()

        # moe_route_sort: hist, shift, ok are disjoint and 16-byte aligned relative to buffer start.
        hist, shift, ok = moe_route_sort._stream_sort_scratch(dev, 0, 1001, 3, 16)
        assert hist.shape == (3, 16) and shift.shape == (3, 16) and ok.shape == (1,)
        assert hist.data_ptr() != shift.data_ptr() and shift.data_ptr() != ok.data_ptr()
        assert (shift.data_ptr() - hist.data_ptr()) % 16 == 0
        assert (ok.data_ptr() - shift.data_ptr()) % 16 == 0
        # Zero-block receive returns valid empty hist/shift and 1-element ok.
        h0, s0, ok0 = moe_route_sort._stream_sort_scratch(dev, 0, 1001, 0, 16)
        assert h0.shape == (0, 16) and s0.shape == (0, 16) and ok0.shape == (1,)

        # scalar_mul: same stream reuses, different stream isolates.
        p0 = scalar_mul._stream_partials(dev, 0, 1001, 64)
        p0_small = scalar_mul._stream_partials(dev, 0, 1001, 32)
        p1 = scalar_mul._stream_partials(dev, 0, 2002, 64)
        assert p0_small.data_ptr() == p0.data_ptr()
        assert p1.data_ptr() != p0.data_ptr()

        # indexed_scale: same stream reuses, different stream isolates.
        ip0 = indexed_scale._stream_partials(dev, 0, 1001, 8, 128)
        ip0_small = indexed_scale._stream_partials(dev, 0, 1001, 4, 128)
        ip1 = indexed_scale._stream_partials(dev, 0, 2002, 8, 128)
        assert ip0_small.data_ptr() == ip0.data_ptr()
        assert ip1.data_ptr() != ip0.data_ptr()

        # fused_router: same stream reuses, different stream isolates.
        fr0 = fused_router._stream_dscale_elem(dev, 0, 1001, 32, 8)
        fr0_small = fused_router._stream_dscale_elem(dev, 0, 1001, 16, 8)
        fr1 = fused_router._stream_dscale_elem(dev, 0, 2002, 32, 8)
        assert fr0_small.data_ptr() == fr0.data_ptr()
        assert fr1.data_ptr() != fr0.data_ptr()

    # Under CUDA graph capture, every scratch helper returns a fresh tensor without mutating the cache.
    with patch("torch.cuda.is_current_stream_capturing", return_value=True):
        cap_q = qk_norm_rope._stream_dw_scratch(dev, 0, 1001, 0, 8, 32)
        assert cap_q.data_ptr() != q0.data_ptr()
        cap_h, _, _ = moe_route_sort._stream_sort_scratch(dev, 0, 1001, 3, 16)
        assert cap_h.data_ptr() != hist.data_ptr()
        cap_p = scalar_mul._stream_partials(dev, 0, 1001, 64)
        assert cap_p.data_ptr() != p0.data_ptr()
        cap_ip = indexed_scale._stream_partials(dev, 0, 1001, 8, 128)
        assert cap_ip.data_ptr() != ip0.data_ptr()
        cap_fr = fused_router._stream_dscale_elem(dev, 0, 1001, 32, 8)
        assert cap_fr.data_ptr() != fr0.data_ptr()

    qk_norm_rope._bwd_dw_scratch.clear()
    moe_route_sort._sort_scratch.clear()
    scalar_mul._partials_scratch.clear()
    indexed_scale._bwd_partials_scratch.clear()
    fused_router._dscale_elem_scratch.clear()


def test_indexed_scale_direct_launch_uses_cache_and_falls_back_on_unaligned():
    fake_p1 = _FakeKernel()
    fake_p2 = _FakeKernel()
    indexed_scale._bwd_cache.clear()
    indexed_scale._reduce_cache.clear()
    indexed_scale._bwd_partials_scratch.clear()
    idx_base = torch.zeros(32, dtype=torch.long)
    grad_base = torch.ones(32, dtype=torch.float32)
    # Shift by 1 element (8 bytes for int64) to force unaligned pointer fallback on pass 1.
    idx_unaligned = idx_base[1:17]
    grad_unaligned = grad_base[1:17]

    with (
        patch.object(indexed_scale, "_indexed_scale_bwd_kernel", fake_p1),
        patch.object(indexed_scale, "_indexed_scale_bwd_reduce_kernel", fake_p2),
        patch.object(indexed_scale, "_cuda_stream_ptr", return_value=999),
        patch.object(indexed_scale, "_sm_count", return_value=148),
        patch.object(torch.Tensor, "get_device", return_value=0),
        patch("torch.cuda.is_current_stream_capturing", return_value=False),
    ):
        # First aligned call populates both caches via JIT; second aligned call hits CompiledKernel.run directly.
        if idx_base.data_ptr() % 16 == 0 and grad_base.data_ptr() % 16 == 0:
            indexed_scale._indexed_scale_bwd_cuda(grad_base, idx_base, 16, torch.float32)
            assert fake_p1.jit_calls == 1 and len(fake_p1.direct_calls) == 0
            assert fake_p2.jit_calls == 1 and len(fake_p2.direct_calls) == 0
            indexed_scale._indexed_scale_bwd_cuda(grad_base, idx_base, 16, torch.float32)
            assert fake_p1.jit_calls == 1 and len(fake_p1.direct_calls) == 1
            assert fake_p2.jit_calls == 1 and len(fake_p2.direct_calls) == 1
            # Stream ptr, grid, and runtime args match pass 1 & pass 2 exact signatures.
            call1 = fake_p1.direct_calls[0]
            assert call1[:6] == (1, 1, 1, 999, "fn_handle", "meta_handle")
            assert call1[6:9] == (None, None, None)
            assert len(call1[9:]) == 5 and call1[-2] == 32 and call1[-1] == 16
            call2 = fake_p2.direct_calls[0]
            assert call2[:6] == (1, 1, 1, 999, "fn_handle", "meta_handle")
            assert call2[6:9] == (None, None, None)
            assert len(call2[9:]) == 4 and call2[-2] == 1 and call2[-1] == 16

        # Unaligned pointers bypass pass-1 direct launch and invoke the JIT fallback safely.
        prev_jit = fake_p1.jit_calls
        prev_direct = len(fake_p1.direct_calls)
        indexed_scale._indexed_scale_bwd_cuda(grad_unaligned, idx_unaligned, 16, torch.float32)
        assert fake_p1.jit_calls == prev_jit + 1 and len(fake_p1.direct_calls) == prev_direct

    indexed_scale._bwd_cache.clear()
    indexed_scale._reduce_cache.clear()
    indexed_scale._bwd_partials_scratch.clear()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
