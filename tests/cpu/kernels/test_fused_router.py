#!/usr/bin/env python
"""CPU contract tests and Triton AOT compilation checks for ``halo/kernels/fused_router.py``."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import fused_router
from halo.kernels.fused_router import fused_gemma4_router_tail
from halo.kernels.indexed_scale import indexed_scale

_TARGETS = tuple(GPUTarget("cuda", arch, 32) for arch in (90, 100, 103))


def _ref_router_tail(scores: torch.Tensor, scale: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    probs = F.softmax(scores, dim=-1, dtype=torch.float32)
    top_w, top_i = torch.topk(probs, k=top_k, dim=-1)
    top_w = top_w / top_w.sum(dim=-1, keepdim=True)
    top_w = top_w * indexed_scale(scale, top_i)
    return top_w, top_i


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(0, 128), (1, 128), (17, 128), (2, 11, 128)])
@pytest.mark.parametrize("req_scores", [True, False])
@pytest.mark.parametrize("req_scale", [True, False])
def test_fused_gemma4_router_tail_cpu_matches_reference(dtype, shape, req_scores, req_scale):
    gen = torch.Generator().manual_seed(shape[-1] + len(shape) * 13 + (shape[0] if shape else 0))
    base_scores = torch.randn(shape, generator=gen, dtype=dtype)
    base_scale = torch.randn(shape[-1], generator=gen, dtype=dtype)
    grad_w = torch.randn(*shape[:-1], 8, generator=gen, dtype=torch.float32)

    s_got = base_scores.clone().requires_grad_(req_scores)
    sc_got = base_scale.clone().requires_grad_(req_scale)
    w_got, i_got = fused_gemma4_router_tail(s_got, sc_got, top_k=8)

    s_ref = base_scores.clone().requires_grad_(req_scores)
    sc_ref = base_scale.clone().requires_grad_(req_scale)
    w_ref, i_ref = _ref_router_tail(s_ref, sc_ref, top_k=8)

    assert w_got.dtype == torch.float32 and i_got.dtype == torch.long
    assert torch.equal(i_got, i_ref)
    assert torch.equal(w_got, w_ref)

    if req_scores or req_scale:
        w_got.backward(grad_w)
        w_ref.backward(grad_w)
        if req_scores:
            assert s_got.grad is not None and torch.equal(s_got.grad, s_ref.grad)
        else:
            assert s_got.grad is None
        if req_scale:
            assert sc_got.grad is not None and torch.equal(sc_got.grad, sc_ref.grad)
        else:
            assert sc_got.grad is None


def test_fused_gemma4_router_tail_passes_fp64_gradcheck():
    torch.manual_seed(7)
    scores = torch.randn(5, 16, dtype=torch.float64, requires_grad=True)
    scale = torch.randn(16, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda z, s: fused_gemma4_router_tail(z, s, top_k=4)[0], (scores, scale))


def test_can_use_fused_router_gates_device_and_bounds():
    cpu_scores = torch.zeros(8, 128, dtype=torch.bfloat16)
    cpu_scale = torch.ones(128, dtype=torch.bfloat16)
    assert fused_router._can_use_fused_router(cpu_scores, cpu_scale, 8) is False


@pytest.mark.parametrize("target", _TARGETS, ids=lambda t: f"sm_{t.arch}")
@pytest.mark.parametrize(("num_experts", "top_k"), [(128, 8), (64, 6)])
def test_fused_router_kernels_compile_for_hopper_and_blackwell(target, num_experts, top_k):
    e_pad = triton.next_power_of_2(num_experts)
    k_pad = triton.next_power_of_2(top_k)
    fwd_ce = {"TOP_K": top_k, "K_PAD": k_pad, "ROWS": fused_router._FWD_ROWS_PER_CTA}
    for top_z_ty in ("*bf16", "*fp32"):
        fwd_ptrs = {
            "top_z_ptr": top_z_ty,
            "top_idx_ptr": "*i64",
            "scale_ptr": "*bf16",
            "out_w_ptr": "*fp32",
            "norm_w_ptr": "*fp32",
        }
        fwd_sig = {
            n: "constexpr" if n in fwd_ce else fwd_ptrs.get(n, "i32")
            for n in fused_router._fused_router_topk_tail_fwd_kernel.arg_names
        }
        asm_f = triton.compile(
            ASTSource(fn=fused_router._fused_router_topk_tail_fwd_kernel, signature=fwd_sig, constexprs=fwd_ce),
            target=target,
        ).asm
        assert f'ttg.target = "cuda:{target.arch}"' in asm_f["ttgir"]

    bwd_ce = {
        "E": num_experts,
        "E_PAD": e_pad,
        "TOP_K": top_k,
        "K_PAD": k_pad,
        "ROWS": fused_router._ROWS_PER_CTA,
        "NEEDS_SCORES": True,
        "NEEDS_SCALE": True,
    }
    bwd_ptrs = {
        "grad_w_ptr": "*fp32",
        "norm_w_ptr": "*fp32",
        "top_idx_ptr": "*i64",
        "scale_ptr": "*bf16",
        "d_scores_ptr": "*bf16",
        "d_scale_elem_ptr": "*fp32",
    }
    bwd_sig = {
        n: "constexpr" if n in bwd_ce else bwd_ptrs.get(n, "i32")
        for n in fused_router._fused_router_bwd_scores_kernel.arg_names
    }
    asm_b = triton.compile(
        ASTSource(fn=fused_router._fused_router_bwd_scores_kernel, signature=bwd_sig, constexprs=bwd_ce), target=target
    ).asm
    assert f'ttg.target = "cuda:{target.arch}"' in asm_b["ttgir"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
