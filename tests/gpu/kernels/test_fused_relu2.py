#!/usr/bin/env python
"""Fused ``relu2`` kernels and linear-adjoint ``_FusedRelu2DownUnpermute`` match their eager references across dtypes,
autocast, ``w=0``, frozen branches, empty dispatch, strided gradients, LoRA guard, ``fp32_experts``, saved-activation
pruning, and single-binary EP warm-up.
"""

from unittest.mock import patch

import torch
import torch.nn as nn
from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMoE

from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.distributed.expert_parallel.moe_layer import compute as compute_mod
from halo.distributed.expert_parallel.moe_layer.compute import _FusedRelu2DownUnpermute
from halo.kernels import fused_relu2 as fused_relu2_mod
from halo.kernels.fused_relu2 import FusedRelu2, fused_relu2, fused_relu2_linear, relu2_bwd_weighted, relu2_eager
from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.moe_permute import MoEWeightedUnpermute, build_inv_map
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err, max_abs_rel_err
from tests.common.parallelism import single_process_ep_config

DEV = "cuda"


def _compiled_binaries(kernel) -> int:
    return len(kernel.device_caches[torch.cuda.current_device()][0])


def _make_routing(n_tokens: int, num_experts: int, top_k: int, seed: int):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    scores = torch.randn(n_tokens, num_experts, generator=gen, device=DEV)
    experts = scores.topk(top_k, dim=-1).indices
    flat_e = experts.reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    sorted_e = flat_e[order]
    sorted_token_idx = order // top_k
    counts = torch.bincount(sorted_e, minlength=num_experts)
    offs = torch.cumsum(counts, dim=0).to(torch.int32)
    inv_map = build_inv_map(sorted_token_idx, n_tokens, top_k)
    return experts, sorted_token_idx, offs, inv_map


def _unfused_forward(up_out, down_w, weights, sorted_token_idx, inv_map, offs):
    h = relu2_eager(up_out)
    expert_out = grouped_mm(h, down_w, offs=offs)
    return MoEWeightedUnpermute.apply(expert_out.contiguous(), weights, sorted_token_idx, inv_map)


def test_standalone_fused_relu2_matches_eager_and_keeps_dtype_under_autocast():
    for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        for shape in ((0, 1856), (1, 1856), (17, 1856), (2, 256, 3712)):
            gen = torch.Generator(device=DEV).manual_seed(sum(shape))
            base = torch.randn(shape, generator=gen, device=DEV, dtype=dtype) * 2.5
            if base.numel() > 0:
                base.reshape(-1)[0] = 0.0
            grad = torch.randn(shape, generator=gen, device=DEV, dtype=dtype)

            x_f = base.clone().requires_grad_(True)
            x_e = base.clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_f = FusedRelu2()(x_f)
                out_e = relu2_eager(x_e)
            assert out_f.dtype == dtype, f"autocast changed dtype: {out_f.dtype} != {dtype}"
            assert out_f.shape == shape
            out_f.backward(grad)
            out_e.backward(grad)
            if base.numel() > 0:
                assert max_abs_rel_err(out_f, out_e) < tol, (dtype, shape, "fwd")
                assert max_abs_rel_err(x_f.grad, x_e.grad) < tol, (dtype, shape, "bwd")


def test_standalone_fused_relu2_one_compile_serves_all_shapes():
    fwd_k = fused_relu2_mod._relu2_fwd_kernel
    bwd_k = fused_relu2_mod._relu2_bwd_kernel
    fwd_k.device_caches.clear()
    bwd_k.device_caches.clear()

    def run(shape):
        x = torch.randn(shape, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        fused_relu2(x).sum().backward()

    run((16, 1856))
    warm = (_compiled_binaries(fwd_k), _compiled_binaries(bwd_k))
    assert warm == (1, 1)
    for shape in ((1, 1856), (333, 1856), (2, 128, 3712), (4099, 704)):
        run(shape)
    assert (_compiled_binaries(fwd_k), _compiled_binaries(bwd_k)) == warm


def test_relu2_bwd_weighted_matches_fp64_reference():
    for dtype, tol in ((torch.float32, 1e-4), (torch.bfloat16, 5e-2)):
        for width in (5, 1856, 5120):
            n = 67
            gen = torch.Generator(device=DEV).manual_seed(width)
            up = torch.randn(n, width, generator=gen, device=DEV, dtype=dtype) * 2.5
            u = torch.randn(n, width, generator=gen, device=DEV, dtype=dtype)
            weights = torch.randn(n, generator=gen, device=DEV, dtype=dtype)
            weights[::7] = 0.0

            ref_up = up.double().requires_grad_(True)
            ref_h = torch.pow(torch.relu(ref_up), 2)
            ref_h.backward(u.double() * weights.double().unsqueeze(-1))
            ref_gw = (u.double() * ref_h.detach()).sum(dim=-1)
            ref_hw = ref_h.detach() * weights.double().unsqueeze(-1)

            dup = torch.empty_like(up)
            gw, hw = relu2_bwd_weighted(up, u, weights, dup)
            assert max_abs_rel_err(dup, ref_up.grad) < tol, (dtype, width, "dup")
            assert max_abs_rel_err(gw, ref_gw) < tol, (dtype, width, "grad_w")
            assert max_abs_rel_err(hw, ref_hw) < tol, (dtype, width, "h_weighted")
            assert torch.all(dup[::7] == 0) and torch.all(hw[::7] == 0)
            assert gw[::7].abs().max().item() > 0.0


def test_relu2_bwd_weighted_one_compile_serves_all_flags_and_row_counts():
    kernel = fused_relu2_mod._relu2_bwd_weighted_kernel
    width = 1856

    def run(rows: int, *, write_up_grad: bool, weight_grad: bool, needs_h_weighted: bool):
        up = torch.randn(rows, width, device=DEV, dtype=torch.bfloat16)
        u = torch.randn(rows, width, device=DEV, dtype=torch.bfloat16)
        w = torch.randn(rows, device=DEV, dtype=torch.bfloat16)
        dup = torch.empty_like(up) if write_up_grad else None
        return relu2_bwd_weighted(
            up,
            u,
            w,
            dup,
            write_up_grad=write_up_grad,
            weight_grad=weight_grad,
            needs_h_weighted=needs_h_weighted,
        )

    kernel.device_caches.clear()
    run(16, write_up_grad=True, weight_grad=True, needs_h_weighted=True)
    warm = _compiled_binaries(kernel)
    assert warm == 1
    for rows in (1, 17, 64, 513):
        for write_up in (True, False):
            for w_grad in (True, False):
                for need_hw in (True, False):
                    gw, hw = run(rows, write_up_grad=write_up, weight_grad=w_grad, needs_h_weighted=need_hw)
                    assert (gw is not None) is w_grad
                    assert (hw is not None) is need_hw
    assert _compiled_binaries(kernel) == warm


def test_fused_relu2_down_unpermute_parity_pruning_and_edges():
    # Pairwise-distinct widths (hidden=2688, mid=1856) match Nemotron 3.5 Lightning.
    n_tokens, num_experts, top_k, hidden, mid = 96, 4, 2, 2688, 1856
    _, sorted_token_idx, offs, inv_map = _make_routing(n_tokens, num_experts, top_k, seed=11)
    n_sorted = sorted_token_idx.numel()

    gen = torch.Generator(device=DEV).manual_seed(13)
    base_up = torch.randn(n_sorted, mid, generator=gen, device=DEV, dtype=torch.bfloat16) * 0.5
    base_down = torch.randn(num_experts, mid, hidden, generator=gen, device=DEV, dtype=torch.bfloat16) * 0.05
    base_w = torch.randn(n_sorted, generator=gen, device=DEV, dtype=torch.bfloat16)
    base_w[::9] = 0.0
    wide_grad = torch.randn(n_tokens, 2816, generator=gen, device=DEV, dtype=torch.bfloat16)
    grad_strided = wide_grad[:, :hidden]
    grad_contig = grad_strided.contiguous()
    assert grad_strided.stride() == (2816, 1)

    up_f, dw_f, w_f = (
        base_up.clone().requires_grad_(True),
        base_down.clone().requires_grad_(True),
        base_w.clone().requires_grad_(True),
    )
    up_u, dw_u, w_u = (
        base_up.clone().requires_grad_(True),
        base_down.clone().requires_grad_(True),
        base_w.clone().requires_grad_(True),
    )

    saved_fused: list[torch.Tensor] = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved_fused.append(t) or t, lambda t: t):
        out_f = _FusedRelu2DownUnpermute.apply(up_f, dw_f, w_f, sorted_token_idx, inv_map, offs)
    saved_unfused: list[torch.Tensor] = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved_unfused.append(t) or t, lambda t: t):
        out_u = _unfused_forward(up_u, dw_u, w_u, sorted_token_idx, inv_map, offs)

    assert torch.equal(out_f, out_u), "forward mismatch between fused and unfused relu2->down->unpermute"

    fused_shapes = {tuple(t.shape) for t in saved_fused}
    unfused_shapes = {tuple(t.shape) for t in saved_unfused}
    assert (n_sorted, hidden) in unfused_shapes
    assert (n_sorted, hidden) not in fused_shapes, "expert_out must not be saved"
    # Only up_out has shape (n_sorted, mid); relu2_out is dropped.
    unique_fused = list({id(t): t for t in saved_fused}.values())
    unique_unfused = list({id(t): t for t in saved_unfused}.values())
    assert sum(1 for t in unique_fused if t.shape == (n_sorted, mid)) == 1
    assert sum(1 for t in unique_unfused if t.shape == (n_sorted, mid)) == 2
    fused_bytes = sum(t.numel() * t.element_size() for t in unique_fused)
    unfused_bytes = sum(t.numel() * t.element_size() for t in unique_unfused)
    expected_saving = n_sorted * (hidden + mid) * base_up.element_size()
    assert unfused_bytes - fused_bytes == expected_saving, (unfused_bytes - fused_bytes, expected_saving)

    out_f.backward(grad_contig)
    out_u.backward(grad_contig)
    assert fro_rel_err(up_f.grad, up_u.grad) < 2e-2
    assert fro_rel_err(dw_f.grad, dw_u.grad) < 2e-2
    assert fro_rel_err(w_f.grad, w_u.grad) < 2e-2
    assert w_f.grad[::9].abs().max().item() > 0.0

    # Strided grad_out matches contiguous bit for bit.
    up_s, dw_s, w_s = (
        base_up.clone().requires_grad_(True),
        base_down.clone().requires_grad_(True),
        base_w.clone().requires_grad_(True),
    )
    _FusedRelu2DownUnpermute.apply(up_s, dw_s, w_s, sorted_token_idx, inv_map, offs).backward(grad_strided)
    assert torch.equal(up_s.grad, up_f.grad)
    assert torch.equal(dw_s.grad, dw_f.grad)
    assert torch.equal(w_s.grad, w_f.grad)

    # Frozen branches (down_w frozen, weights frozen, only down_w trainable).
    def run_branch(*, up_g: bool, dw_g: bool, w_g: bool):
        a = base_up.clone().requires_grad_(up_g)
        b = base_down.clone().requires_grad_(dw_g)
        c = base_w.clone().requires_grad_(w_g)
        _FusedRelu2DownUnpermute.apply(a, b, c, sorted_token_idx, inv_map, offs).backward(grad_contig)
        return a.grad, b.grad, c.grad

    g_up, g_dw, g_w = run_branch(up_g=True, dw_g=False, w_g=True)
    assert g_dw is None and torch.equal(g_up, up_f.grad) and torch.equal(g_w, w_f.grad)

    g_up, g_dw, g_w = run_branch(up_g=True, dw_g=True, w_g=False)
    assert g_w is None and torch.equal(g_up, up_f.grad) and torch.equal(g_dw, dw_f.grad)

    g_up, g_dw, g_w = run_branch(up_g=False, dw_g=True, w_g=False)
    assert g_up is None and g_w is None and fro_rel_err(g_dw, dw_f.grad) < 1e-2

    # Empty dispatch (n_sorted == 0).
    e_idx = torch.empty(0, dtype=torch.long, device=DEV)
    e_offs = torch.zeros(num_experts, dtype=torch.int32, device=DEV)
    e_inv = build_inv_map(e_idx, n_tokens, top_k)
    e_up = torch.empty(0, mid, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    e_dw = base_down.clone().requires_grad_(True)
    e_w = torch.empty(0, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    e_out = _FusedRelu2DownUnpermute.apply(e_up, e_dw, e_w, e_idx, e_inv, e_offs)
    assert e_out.shape == (n_tokens, hidden) and torch.all(e_out == 0)
    e_out.sum().backward()
    assert e_up.grad.shape == (0, mid) and e_w.grad.shape == (0,)
    assert e_dw.grad.shape == e_dw.shape and torch.all(e_dw.grad == 0)


def _build_nemotron_layer(
    num_experts: int, hidden: int, mid: int, top_k: int, *, latent: int | None, fp32_experts: bool
) -> EPNemotronHMoELayer:
    torch.manual_seed(0)
    cfg = NemotronHConfig(
        vocab_size=64,
        hidden_size=hidden,
        intermediate_size=2 * mid,
        moe_intermediate_size=mid,
        moe_shared_expert_intermediate_size=2 * mid,
        moe_latent_size=latent,
        n_routed_experts=num_experts,
        num_experts_per_tok=top_k,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        mlp_hidden_act="relu2",
        layers_block_type=["moe"],
    )
    block = NemotronHMoE(cfg, layer_idx=0)
    for p in block.parameters():
        nn.init.normal_(p, std=0.05)
    ep_cfg = single_process_ep_config(
        num_experts, use_grouped_gemm=True, experts_fsdp_managed=False, fp32_experts=fp32_experts
    )
    return EPNemotronHMoELayer(block.to(DEV, torch.bfloat16), ep_cfg).to(DEV)


def test_fused_relu2_linear_parity_pruning_autocast_and_single_compile():
    """``fused_relu2_linear`` matches ``F.linear(relu2(up), w, b)`` forward and backward across dtypes, 2D/3D, bias,
    autocast with fp32 weights, frozen branches, empty input, drops ``relu2(up)`` from saved activations, and compiles
    one binary across all shapes."""
    recomp_k = fused_relu2_mod._relu2_bwd_recompute_kernel
    recomp_k.device_caches.clear()

    # Exact saved-activation drop + bf16/fp32 parity with and without bias.
    for dtype, tol in ((torch.float32, 1e-4), (torch.bfloat16, 2e-2)):
        for use_bias in (False, True):
            gen = torch.Generator(device=DEV).manual_seed(77 + int(use_bias))
            shape = (2, 128, 3712) if dtype == torch.bfloat16 else (19, 128)
            out_dim = 2688 if dtype == torch.bfloat16 else 96
            base_up = torch.randn(shape, generator=gen, device=DEV, dtype=dtype) * 0.5
            base_w = torch.randn(out_dim, shape[-1], generator=gen, device=DEV, dtype=dtype) * 0.05
            base_b = torch.randn(out_dim, generator=gen, device=DEV, dtype=dtype) * 0.05 if use_bias else None
            grad = torch.randn(*shape[:-1], out_dim, generator=gen, device=DEV, dtype=dtype)

            u_f, w_f = base_up.clone().requires_grad_(True), base_w.clone().requires_grad_(True)
            b_f = base_b.clone().requires_grad_(True) if use_bias else None
            u_e, w_e = base_up.clone().requires_grad_(True), base_w.clone().requires_grad_(True)
            b_e = base_b.clone().requires_grad_(True) if use_bias else None

            saved_f: list[torch.Tensor] = []
            with torch.autograd.graph.saved_tensors_hooks(lambda t: saved_f.append(t) or t, lambda t: t):
                out_f = fused_relu2_linear(u_f, w_f, b_f)
            saved_e: list[torch.Tensor] = []
            with torch.autograd.graph.saved_tensors_hooks(lambda t: saved_e.append(t) or t, lambda t: t):
                out_e = torch.nn.functional.linear(fused_relu2(u_e), w_e, b_e)

            assert torch.equal(out_f, out_e), (dtype, use_bias, "fwd")
            uniq_f = list({id(t): t for t in saved_f}.values())
            uniq_e = list({id(t): t for t in saved_e}.values())
            # F.linear flattens 3D activations to 2D before saving, so match by numel + trailing width.
            assert sum(1 for t in uniq_f if t.numel() == base_up.numel() and t.shape[-1] == shape[-1]) == 1, (
                "relu2(up_out) must not be saved"
            )
            assert sum(1 for t in uniq_e if t.numel() == base_up.numel() and t.shape[-1] == shape[-1]) == 2
            bytes_f = sum(t.numel() * t.element_size() for t in uniq_f)
            bytes_e = sum(t.numel() * t.element_size() for t in uniq_e)
            assert bytes_e - bytes_f == base_up.numel() * base_up.element_size()

            out_f.backward(grad)
            out_e.backward(grad)
            assert fro_rel_err(u_f.grad, u_e.grad) < tol, (dtype, use_bias, "grad_up")
            assert fro_rel_err(w_f.grad, w_e.grad) < tol, (dtype, use_bias, "grad_w")
            if use_bias:
                assert fro_rel_err(b_f.grad, b_e.grad) < tol, (dtype, use_bias, "grad_b")

            # Frozen branches.
            for up_g, w_g, b_g in ((True, False, False), (False, True, False), (False, False, True)):
                if b_g and not use_bias:
                    continue
                uf = base_up.clone().requires_grad_(up_g)
                wf = base_w.clone().requires_grad_(w_g)
                bf = base_b.clone().requires_grad_(b_g) if use_bias else None
                fused_relu2_linear(uf, wf, bf).backward(grad)
                assert (uf.grad is not None) is up_g
                assert (wf.grad is not None) is w_g
                if use_bias:
                    assert (bf.grad is not None) is b_g
                if up_g:
                    assert torch.equal(uf.grad, u_f.grad)
                if w_g:
                    assert fro_rel_err(wf.grad, w_f.grad) < tol

    # Autocast with fp32 master weight.
    up_bf = torch.randn(2, 32, 128, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    w_fp32 = torch.randn(64, 128, device=DEV, dtype=torch.float32, requires_grad=True)
    up_ref = up_bf.detach().clone().requires_grad_(True)
    w_ref = w_fp32.detach().clone().requires_grad_(True)
    grad_bf = torch.randn(2, 32, 64, device=DEV, dtype=torch.bfloat16)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o_f = fused_relu2_linear(up_bf, w_fp32)
        o_r = torch.nn.functional.linear(fused_relu2(up_ref), w_ref)
    assert o_f.dtype == torch.bfloat16 and torch.equal(o_f, o_r)
    o_f.backward(grad_bf)
    o_r.backward(grad_bf)
    assert w_fp32.grad.dtype == torch.float32
    assert fro_rel_err(up_bf.grad, up_ref.grad) < 2e-2
    assert fro_rel_err(w_fp32.grad, w_ref.grad) < 2e-2

    # Empty input (N == 0).
    e_up = torch.empty(0, 64, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    e_w = torch.randn(32, 64, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    e_b = torch.randn(32, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    e_out = fused_relu2_linear(e_up, e_w, e_b)
    assert e_out.shape == (0, 32)
    e_out.sum().backward()
    assert e_up.grad.shape == (0, 64) and torch.all(e_w.grad == 0) and torch.all(e_b.grad == 0)

    # Single-binary compile across bf16 shapes.
    recomp_k.device_caches.clear()
    fused_relu2_mod.warm_relu2_linear(device=torch.device(DEV), dtype=torch.bfloat16)
    assert _compiled_binaries(recomp_k) == 1
    for shape in ((1, 16, 3712), (2, 131, 3712), (77, 1856)):
        u = torch.randn(shape, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(64, shape[-1], device=DEV, dtype=torch.bfloat16, requires_grad=True)
        fused_relu2_linear(u, w).sum().backward()
    assert _compiled_binaries(recomp_k) == 1


def test_ep_nemotron_h_end_to_end_recompute_lora_fp32_experts_and_warmup():
    num_experts, hidden, mid, top_k = 4, 256, 192, 2
    bwd_w_k = fused_relu2_mod._relu2_bwd_weighted_kernel
    fwd_k = fused_relu2_mod._relu2_fwd_kernel
    bwd_k = fused_relu2_mod._relu2_bwd_kernel
    recomp_k = fused_relu2_mod._relu2_bwd_recompute_kernel

    for label, latent, fp32_experts in (
        ("lightning_bf16", None, False),
        ("lightning_fp32_experts", None, True),
        ("super_latent_bf16", 128, False),
    ):
        fused_layer = _build_nemotron_layer(num_experts, hidden, mid, top_k, latent=latent, fp32_experts=fp32_experts)
        ref_layer = _build_nemotron_layer(num_experts, hidden, mid, top_k, latent=latent, fp32_experts=fp32_experts)
        wire_dim = latent or hidden

        bwd_w_k.device_caches.clear()
        fwd_k.device_caches.clear()
        bwd_k.device_caches.clear()
        recomp_k.device_caches.clear()
        fused_layer._warm_expert_kernels(torch.device(DEV), torch.bfloat16, wire_dim, top_k)
        warm = (
            _compiled_binaries(bwd_w_k),
            _compiled_binaries(fwd_k),
            _compiled_binaries(bwd_k),
            _compiled_binaries(recomp_k),
        )
        assert warm == (1, 1, 1, 1), f"{label}: warm-up binaries={warm}"

        for n_tokens in (17, 64):
            gen = torch.Generator(device=DEV).manual_seed(n_tokens + 200)
            base_x = torch.randn(1, n_tokens, hidden, generator=gen, device=DEV, dtype=torch.bfloat16) * 0.5
            grad_out = torch.randn(1, n_tokens, hidden, generator=gen, device=DEV, dtype=torch.bfloat16)

            fused_layer.zero_grad()
            ref_layer.zero_grad()
            x_f = base_x.clone().requires_grad_(True)
            x_r = base_x.clone().requires_grad_(True)

            saved_fused: list[torch.Tensor] = []
            with (
                patch.object(compute_mod, "_RECOMPUTE_SORTED_MIN_BYTES", 0),
                torch.autograd.graph.saved_tensors_hooks(lambda t: saved_fused.append(t) or t, lambda t: t),
            ):
                out_f = fused_layer(x_f)
            out_f.backward(grad_out)

            saved_ref: list[torch.Tensor] = []
            with (
                patch.object(fused_relu2_mod, "_FUSED_RELU2_ENABLED", False),
                torch.autograd.graph.saved_tensors_hooks(lambda t: saved_ref.append(t) or t, lambda t: t),
            ):
                out_r = ref_layer(x_r)
            out_r.backward(grad_out)

            n_sorted = n_tokens * top_k
            unique_fused = list({id(t): t for t in saved_fused}.values())
            unique_ref = list({id(t): t for t in saved_ref}.values())
            assert not any(t.shape == (n_sorted, wire_dim) for t in unique_fused), (
                f"{label}: sorted_tokens or expert_out was saved"
            )
            assert sum(1 for t in unique_fused if t.shape == (n_sorted, mid)) == 1
            # Shared experts drop relu2(up_out): only one (n_tokens * 2*mid) activation (up_out) is saved.
            shared_numel = n_tokens * 2 * mid
            assert sum(1 for t in unique_fused if t.numel() == shared_numel and t.shape[-1] == 2 * mid) == 1
            assert sum(1 for t in unique_ref if t.numel() == shared_numel and t.shape[-1] == 2 * mid) == 2
            fused_bytes = sum(t.numel() * t.element_size() for t in unique_fused)
            ref_bytes = sum(t.numel() * t.element_size() for t in unique_ref)
            assert fused_bytes < ref_bytes - (n_sorted * (wire_dim + mid) + n_tokens * (2 * mid)) * 2, (
                label,
                fused_bytes,
                ref_bytes,
            )

            assert fro_rel_err(out_f, out_r) < 2e-2, f"{label} n={n_tokens} output"
            assert fro_rel_err(x_f.grad, x_r.grad) < 3e-2, f"{label} n={n_tokens} x.grad"
            for (name, pf), (_, pr) in zip(
                fused_layer.expert_named_params(), ref_layer.expert_named_params(), strict=True
            ):
                assert pf.grad.dtype == pf.dtype, f"{label} {name} grad dtype mismatch"
                assert fro_rel_err(pf.grad, pr.grad) < 3e-2, f"{label} n={n_tokens} {name}.grad"
            for (name, pf), (_, pr) in zip(
                fused_layer.shared_experts.named_parameters(), ref_layer.shared_experts.named_parameters(), strict=True
            ):
                assert fro_rel_err(pf.grad, pr.grad) < 3e-2, f"{label} n={n_tokens} shared.{name}.grad"

        assert (
            _compiled_binaries(bwd_w_k),
            _compiled_binaries(fwd_k),
            _compiled_binaries(bwd_k),
            _compiled_binaries(recomp_k),
        ) == warm, f"{label}: compiled a new relu2 binary past warm-up"

        # LoRA down_proj guard must fall back cleanly on both routed experts and shared_experts.
        fused_layer._expert_lora_attrs = frozenset({"down_proj"})
        fused_layer._expert_adapters_enabled = True
        assert fused_layer._can_fuse_down_unpermute(torch.empty(1, device=DEV)) is False
        fused_layer._expert_adapters_enabled = False
        assert fused_layer._can_fuse_down_unpermute(torch.empty(1, device=DEV)) is True

        class _LoraLinearStub(nn.Linear):
            pass

        orig_down = fused_layer.shared_experts.down_proj
        fused_layer.shared_experts.down_proj = _LoraLinearStub(
            orig_down.in_features, orig_down.out_features, bias=orig_down.bias is not None, device=DEV
        )
        assert fused_layer._can_fuse_shared_relu2_linear(
            fused_layer.shared_experts, torch.empty(1, device=DEV)
        ) is False
        fused_layer.shared_experts.down_proj = orig_down
        assert fused_layer._can_fuse_shared_relu2_linear(
            fused_layer.shared_experts, torch.empty(1, device=DEV)
        ) is True


def test_relu2_large_numel_int64_offset():
    """``n_rows * width`` past ``2**31`` must address in int64 for standalone relu2 and weighted backward."""
    n_rows, width = 1_160_000, 1856
    assert n_rows * width > 2**31
    x = torch.zeros((n_rows, width), device=DEV, dtype=torch.bfloat16, requires_grad=True)
    with torch.no_grad():
        x[-1, :] = 2.0
    out = fused_relu2(x)
    assert torch.all(out[-1, :] == 4.0)
    grad = torch.zeros_like(out)
    grad[-1, :] = 1.5
    out.backward(grad)
    assert torch.all(x.grad[-1, :] == 6.0)
    del x, out, grad

    up = torch.zeros((n_rows, width), device=DEV, dtype=torch.bfloat16)
    up[-1, :] = 2.0
    u = torch.zeros((n_rows, width), device=DEV, dtype=torch.bfloat16)
    u[-1, :] = 0.5
    w = torch.zeros((n_rows,), device=DEV, dtype=torch.bfloat16)
    w[-1] = 3.0
    dup = torch.empty_like(up)
    gw, hw = relu2_bwd_weighted(up, u, w, dup)
    assert torch.all(dup[-1, :] == 6.0)
    assert torch.all(hw[-1, :] == 12.0)
    assert gw[-1].item() == 2.0 * width


@gpu_test_main(exact_world_size=1, prefix="fused_relu2", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(
        checks,
        "standalone_fused_relu2_matches_eager_and_keeps_dtype_under_autocast",
        test_standalone_fused_relu2_matches_eager_and_keeps_dtype_under_autocast,
    )
    record_check(
        checks,
        "standalone_fused_relu2_one_compile_serves_all_shapes",
        test_standalone_fused_relu2_one_compile_serves_all_shapes,
    )
    record_check(
        checks,
        "relu2_bwd_weighted_matches_fp64_reference",
        test_relu2_bwd_weighted_matches_fp64_reference,
    )
    record_check(
        checks,
        "relu2_bwd_weighted_one_compile_serves_all_flags_and_row_counts",
        test_relu2_bwd_weighted_one_compile_serves_all_flags_and_row_counts,
    )
    record_check(
        checks,
        "fused_relu2_down_unpermute_parity_pruning_and_edges",
        test_fused_relu2_down_unpermute_parity_pruning_and_edges,
    )
    record_check(
        checks,
        "fused_relu2_linear_parity_pruning_autocast_and_single_compile",
        test_fused_relu2_linear_parity_pruning_autocast_and_single_compile,
    )
    record_check(
        checks,
        "ep_nemotron_h_end_to_end_recompute_lora_fp32_experts_and_warmup",
        test_ep_nemotron_h_end_to_end_recompute_lora_fp32_experts_and_warmup,
    )
    if torch.cuda.mem_get_info()[1] / 2**30 >= 40:
        record_check(checks, "relu2_large_numel_int64_offset", test_relu2_large_numel_int64_offset)
    return {"checks": checks}


if __name__ == "__main__":
    run()
