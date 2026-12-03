#!/usr/bin/env python
"""Deterministic Triton 1D gather-reduce backward for ``scale[idx]`` (``halo/kernels/indexed_scale.py``) and the
patched ``Gemma4TextRouter``: matches fp64 reference, stays deterministic with one binary per ``num_experts``,
and eliminates the ``cub::DeviceRadixSort`` backward overhead across 30 layers.
"""

import torch
import torch.nn as nn
from transformers.models.gemma4 import modeling_gemma4
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRouter

from halo.kernels import indexed_scale as indexed_scale_mod
from halo.kernels.indexed_scale import indexed_scale, warm_indexed_scale_kernel
from halo.models.families import gemma4 as gemma4_family
from halo.models.gradient_checkpointing import patch_layer_forward
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err, max_abs_rel_err
from tests.common.rank_log import log

DEV = "cuda"


def _fp64_reference(
    scale: torch.Tensor, idx: torch.Tensor, grad_out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    ref_scale = scale.detach().double().requires_grad_(True)
    out = ref_scale[idx]
    out.backward(grad_out.double())
    return out.detach(), ref_scale.grad


def test_indexed_scale_matches_fp64_reference_across_shapes_and_dtypes():
    for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        for num_experts in (4, 32, 128, 256, 384):
            for shape in ((0, 8), (1, 8), (33, 8), (4096, 8)):
                gen = torch.Generator(device=DEV).manual_seed(num_experts * 13 + shape[0])
                base = torch.randn(num_experts, generator=gen, device=DEV, dtype=dtype)
                idx = torch.randint(0, num_experts, shape, generator=gen, device=DEV, dtype=torch.long)
                grad = torch.randn(shape, generator=gen, device=DEV, dtype=dtype)

                s = base.clone().requires_grad_(True)
                out = indexed_scale(s, idx)
                out.backward(grad)

                ref_out, ref_grad = _fp64_reference(base, idx, grad)
                assert out.dtype == dtype and s.grad.dtype == dtype
                if out.numel() > 0:
                    assert max_abs_rel_err(out, ref_out) < tol
                    assert max_abs_rel_err(s.grad, ref_grad) < tol
                else:
                    assert torch.all(s.grad == 0)


def test_strided_grad_broadcast_grad_int32_idx_and_determinism():
    num_experts = 128
    gen = torch.Generator(device=DEV).manual_seed(42)
    base = torch.randn(num_experts, generator=gen, device=DEV, dtype=torch.bfloat16)
    idx = torch.randint(0, num_experts, (4096, 8), generator=gen, device=DEV, dtype=torch.int32)
    wide_grad = torch.randn(4096, 16, generator=gen, device=DEV, dtype=torch.bfloat16)
    strided_grad = wide_grad[:, :8]
    assert not strided_grad.is_contiguous()

    # Determinism across repeated runs.
    grads = []
    for _ in range(3):
        s = base.clone().requires_grad_(True)
        indexed_scale(s, idx).backward(strided_grad)
        grads.append(s.grad)
    assert torch.equal(grads[0], grads[1]) and torch.equal(grads[1], grads[2])

    _, ref_grad = _fp64_reference(base, idx.long(), strided_grad)
    assert max_abs_rel_err(grads[0], ref_grad) < 2e-2

    # Broadcast grad from .sum().
    s_b = base.clone().requires_grad_(True)
    indexed_scale(s_b, idx).sum().backward()
    s_ref = base.detach().double().requires_grad_(True)
    s_ref[idx.long()].sum().backward()
    assert max_abs_rel_err(s_b.grad, s_ref.grad) < 2e-2


def test_one_compile_serves_every_element_count():
    kernel = indexed_scale_mod._indexed_scale_bwd_kernel
    num_experts = 128
    kernel.device_caches.clear()
    warm_indexed_scale_kernel(num_experts, torch.device(DEV), torch.bfloat16)
    warm = len(kernel.device_caches[torch.cuda.current_device()][0])
    assert warm > 0

    for n_tokens in (1, 17, 128, 4096, 16384):
        s = torch.randn(num_experts, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        idx = torch.randint(0, num_experts, (n_tokens, 8), device=DEV, dtype=torch.long)
        indexed_scale(s, idx).backward(torch.randn(n_tokens, 8, device=DEV, dtype=torch.bfloat16))
    assert len(kernel.device_caches[torch.cuda.current_device()][0]) == warm, (
        "varying token count compiled a new _indexed_scale_bwd_kernel binary"
    )


def test_gemma4_router_cuda_parity_and_30_layer_benchmark():
    """Real ``Gemma4TextRouter`` (E=128, K=8, H=2816) parity against upstream forward/backward plus a 30-layer
    benchmark confirming the Triton gather-reduce backward outperforms PyTorch's radix-sort ``index_put_``."""
    cfg = Gemma4TextConfig(
        vocab_size=64,
        hidden_size=2816,
        intermediate_size=2112,
        moe_intermediate_size=704,
        num_hidden_layers=1,
        num_attention_heads=16,
        num_key_value_heads=8,
        num_experts=128,
        top_k_experts=8,
    )
    prev = modeling_gemma4.Gemma4TextRouter.forward
    try:
        for dtype, tol in ((torch.float32, 1e-4), (torch.bfloat16, 2e-2)):
            torch.manual_seed(0)
            ref_router = Gemma4TextRouter(cfg).to(DEV, dtype)
            for p in ref_router.parameters():
                nn.init.normal_(p, std=0.05)
            got_router = Gemma4TextRouter(cfg).to(DEV, dtype)
            got_router.load_state_dict(ref_router.state_dict())

            hidden = torch.randn(256, 2816, device=DEV, dtype=dtype)
            grad_w = torch.randn(256, 8, device=DEV, dtype=torch.float32)

            patch_layer_forward(modeling_gemma4.Gemma4TextRouter, gemma4_family.UPSTREAM_ROUTER_FORWARD)
            x_ref = hidden.clone().requires_grad_(True)
            probs_ref, w_ref, idx_ref = ref_router(x_ref)
            w_ref.backward(grad_w.to(w_ref.dtype))

            gemma4_family.apply_gemma4_patches()
            x_got = hidden.clone().requires_grad_(True)
            probs_got, w_got, idx_got = got_router(x_got)
            w_got.backward(grad_w.to(w_got.dtype))

            assert probs_got.dtype == probs_ref.dtype and w_got.dtype == w_ref.dtype
            assert torch.equal(idx_got, idx_ref)
            assert torch.equal(probs_got, probs_ref)
            assert torch.equal(w_got, w_ref)
            assert fro_rel_err(x_got.grad, x_ref.grad) < tol
            for (name, pg), (_, pr) in zip(got_router.named_parameters(), ref_router.named_parameters(), strict=True):
                assert fro_rel_err(pg.grad, pr.grad) < tol, (dtype, name)
    finally:
        patch_layer_forward(modeling_gemma4.Gemma4TextRouter, prev)

    # 30-layer standalone backward timing at Gemma 4 4k and 16k (E = 128, K = 8, bf16).
    n_layers, top_k, num_experts = 30, 8, 128
    for n_tokens in (4096, 16384):
        scales = [
            torch.randn(num_experts, device=DEV, dtype=torch.bfloat16, requires_grad=True) for _ in range(n_layers)
        ]
        indices = [
            torch.randint(0, num_experts, (n_tokens, top_k), device=DEV, dtype=torch.long) for _ in range(n_layers)
        ]
        grads = [torch.randn(n_tokens, top_k, device=DEV, dtype=torch.bfloat16) for _ in range(n_layers)]

        def time_backward(use_triton: bool) -> float:
            fn = indexed_scale if use_triton else (lambda s, i: s[i])
            for _ in range(3):
                for s, i, g in zip(scales, indices, grads, strict=True):
                    s.grad = None
                    fn(s, i).backward(g)
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            iters = 10
            start.record()
            for _ in range(iters):
                for s, i, g in zip(scales, indices, grads, strict=True):
                    s.grad = None
                    fn(s, i).backward(g)
            end.record()
            torch.cuda.synchronize()
            return start.elapsed_time(end) / iters

        eager_ms = time_backward(use_triton=False)
        triton_ms = time_backward(use_triton=True)
        log(
            f"30-layer per_expert_scale[{n_tokens}x{top_k}] bwd: eager={eager_ms:.3f} ms "
            f"({eager_ms * 1000 / n_layers:.1f} us/layer) vs triton={triton_ms:.3f} ms "
            f"({triton_ms * 1000 / n_layers:.1f} us/layer), speedup={eager_ms / triton_ms:.1f}x"
        )
        assert triton_ms < eager_ms, (
            f"n={n_tokens}: Triton gather-reduce ({triton_ms:.3f} ms) was not faster than eager ({eager_ms:.3f} ms)"
        )


@gpu_test_main(exact_world_size=1, prefix="indexed_scale", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(
        checks,
        "indexed_scale_matches_fp64_reference_across_shapes_and_dtypes",
        test_indexed_scale_matches_fp64_reference_across_shapes_and_dtypes,
    )
    record_check(
        checks,
        "strided_grad_broadcast_grad_int32_idx_and_determinism",
        test_strided_grad_broadcast_grad_int32_idx_and_determinism,
    )
    record_check(checks, "one_compile_serves_every_element_count", test_one_compile_serves_every_element_count)
    record_check(
        checks,
        "gemma4_router_cuda_parity_and_30_layer_benchmark",
        test_gemma4_router_cuda_parity_and_30_layer_benchmark,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
