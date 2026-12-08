#!/usr/bin/env python
"""CPU contract and algebraic-identity tests for ``halo.kernels.cute_d512_mla``."""

from __future__ import annotations

import pytest
import torch

from halo.kernels.cute_d512_mla import (
    _DW_CTAS_PER_SM,
    _POST_KV_BLOCK_S,
    _POST_Q_BLOCK_S,
    _PREP_BLOCK_S,
    _REDUCE_DW_BLOCK_D,
    _REDUCE_DW_BLOCK_R,
    cute_d512_gemma4_mla_attention,
    cute_d512_mla_attention,
    cute_d512_mla_unsupported,
    warm_cute_d512_mla_kernels,
)


def test_triton_helper_tiling_invariants():
    for val in (_DW_CTAS_PER_SM, _PREP_BLOCK_S, _POST_Q_BLOCK_S, _POST_KV_BLOCK_S, _REDUCE_DW_BLOCK_D, _REDUCE_DW_BLOCK_R):
        assert val > 0 and (val & (val - 1)) == 0
    # RoPE skip boundaries ([0:64] and [256:320]) must align cleanly on _REDUCE_DW_BLOCK_D.
    assert 64 % _REDUCE_DW_BLOCK_D == 0
    assert 256 % _REDUCE_DW_BLOCK_D == 0
    assert 512 % _REDUCE_DW_BLOCK_D == 0


def test_unsupported_guards_reject_invalid_configs():
    cuda_dev = torch.device("cuda", 0)
    assert cute_d512_mla_unsupported(torch.float32, cuda_dev, 512, 16, 2) is not None
    assert cute_d512_mla_unsupported(torch.bfloat16, cuda_dev, 256, 16, 2) is not None
    assert cute_d512_mla_unsupported(torch.bfloat16, cuda_dev, 512, 16, 2, head_dim_qk=96) is not None
    assert cute_d512_mla_unsupported(torch.bfloat16, cuda_dev, 512, 15, 2) is not None
    assert cute_d512_mla_unsupported(torch.bfloat16, cuda_dev, 512, 16, 0) is not None
    assert cute_d512_mla_unsupported(torch.bfloat16, cuda_dev, 512, 12, 2) is not None  # GQA=6 does not divide 128
    assert cute_d512_mla_unsupported(torch.bfloat16, torch.device("cpu"), 512, 16, 2) is not None


def test_unsupported_rejects_non_blackwell_and_missing_stack(monkeypatch: pytest.MonkeyPatch):
    dev = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr("halo.kernels.cute_d512_mla._device_sm_major", lambda idx: 9)
    monkeypatch.setattr("halo.kernels.cute_d512_mla._cute_mla_stack_available", lambda: True)
    reason = cute_d512_mla_unsupported(torch.bfloat16, dev, 512, 16, 2, head_dim_qk=128)
    assert reason is not None and "SM9x" in reason

    monkeypatch.setattr("halo.kernels.cute_d512_mla._device_sm_major", lambda idx: 10)
    monkeypatch.setattr("halo.kernels.cute_d512_mla._cute_mla_stack_available", lambda: False)
    reason = cute_d512_mla_unsupported(torch.bfloat16, dev, 512, 16, 2, head_dim_qk=128)
    assert reason is not None and "flash_attn.cute" in reason


def test_unsupported_accepts_blackwell_mla_and_gemma4_geometries(monkeypatch: pytest.MonkeyPatch):
    dev = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr("halo.kernels.cute_d512_mla._cute_mla_stack_available", lambda: True)
    for sm in (10, 11):
        monkeypatch.setattr("halo.kernels.cute_d512_mla._device_sm_major", lambda idx, _sm=sm: _sm)
        for dtype in (torch.bfloat16, torch.float16):
            for d_qk in (0, 64, 128):
                for h_q, h_kv in ((16, 2), (8, 8), (32, 2)):
                    for is_varlen in (False, True):
                        assert (
                            cute_d512_mla_unsupported(
                                dtype, dev, 512, h_q, h_kv, head_dim_qk=d_qk, is_varlen=is_varlen
                            )
                            is None
                        )


def test_mla_attention_validates_inputs():
    qr = torch.zeros(1, 32, 16, 128, dtype=torch.bfloat16)
    kr = torch.zeros(1, 32, 2, 128, dtype=torch.bfloat16)
    qv = torch.zeros(1, 32, 16, 512, dtype=torch.bfloat16)
    v = torch.zeros(1, 32, 2, 512, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="both provided or both None"):
        cute_d512_mla_attention(qr, None, qv, v, scale=1.0)
    with pytest.raises(ValueError, match="4D"):
        cute_d512_mla_attention(qr, kr, qv[0], v, scale=1.0)
    with pytest.raises(ValueError, match="does not match"):
        cute_d512_mla_attention(qr, kr, qv, v[:, :16], scale=1.0)
    with pytest.raises(ValueError, match="matching dtypes"):
        cute_d512_mla_attention(qr, kr, qv, v.half(), scale=1.0)
    with pytest.raises(ValueError, match="one dtype"):
        cute_d512_mla_attention(qr.half(), kr.half(), qv, v, scale=1.0)
    with pytest.raises(ValueError, match="max_seqlen"):
        cute_d512_mla_attention(
            qr, kr, qv, v, scale=1.0, cu_seqlens=torch.tensor([0, 32], dtype=torch.int32), max_seqlen=None
        )
    with pytest.raises(ValueError, match="CUDA"):
        cute_d512_mla_attention(qr, kr, qv, v, scale=1.0)
    with pytest.raises(ValueError, match="CUDA"):
        warm_cute_d512_mla_kernels(torch.device("cpu"), torch.bfloat16, 16, 2)


def test_gemma4_mla_attention_validates_inputs():
    q = torch.zeros(1, 16, 32, 512, dtype=torch.bfloat16)
    k = torch.zeros(1, 2, 32, 512, dtype=torch.bfloat16)
    v = torch.zeros(1, 2, 32, 512, dtype=torch.bfloat16)
    w = torch.ones(512, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="4D"):
        cute_d512_gemma4_mla_attention(q[0], k, v, w, scale=1.0)
    with pytest.raises(ValueError, match="do not match"):
        cute_d512_gemma4_mla_attention(q, k[:, :, :16], v[:, :, :16], w, scale=1.0)
    with pytest.raises(ValueError, match="k_norm_weight"):
        cute_d512_gemma4_mla_attention(q, k, v, w[:256], scale=1.0)
    with pytest.raises(ValueError, match="one dtype"):
        cute_d512_gemma4_mla_attention(q, k, v, w.half(), scale=1.0)
    with pytest.raises(ValueError, match="rotary_dim=128"):
        cute_d512_gemma4_mla_attention(q, k, v, w, scale=1.0, rotary_dim=64)
    with pytest.raises(ValueError, match="max_seqlen"):
        cute_d512_gemma4_mla_attention(
            q, k, v, w, scale=1.0, cu_seqlens=torch.tensor([0, 32], dtype=torch.int32), max_seqlen=None
        )
    with pytest.raises(ValueError, match="CUDA"):
        cute_d512_gemma4_mla_attention(q, k, v, w, scale=1.0)


def _permute_64_256(x: torch.Tensor) -> torch.Tensor:
    """Self-inverse permutation swapping [64:128] <-> [256:320] so rope=[0:128] and nope=[128:512]."""
    return torch.cat([x[..., :64], x[..., 256:320], x[..., 128:256], x[..., 64:128], x[..., 320:512]], dim=-1)


def test_gemma4_proportional_rope_mla_algebraic_identity_and_gradients():
    """Verify exact FP64 equivalence of the Gemma 4 proportional-RoPE MLA decomposition and its
    zero-division backward formulation, including exact zero entries in ``k_norm_weight``."""
    torch.manual_seed(0)
    b, h_q, h_kv, s, d = 1, 4, 2, 16, 512
    scale = 1.0
    gqa = h_q // h_kv

    q_raw = torch.randn(b, h_q, s, d, dtype=torch.float64) * 0.2
    v_base = torch.randn(b, h_kv, s, d, dtype=torch.float64) * 0.2
    w_base = torch.randn(d, dtype=torch.float64) * 0.2 + 0.5
    w_base[70] = 0.0  # Verify division-free backward handles exact zero k_norm_weight cleanly.
    w_base[400] = 0.0
    do = torch.randn(b, s, h_q, d, dtype=torch.float64) * 0.2

    # Proportional RoPE with partial_rotary_factor=0.25: cos/sin rotate only [0:64] U [256:320].
    angles = torch.randn(1, 1, s, 64, dtype=torch.float64)
    cos_half = torch.cat([torch.cos(angles), torch.ones(1, 1, s, 192, dtype=torch.float64)], dim=-1)
    sin_half = torch.cat([torch.sin(angles), torch.zeros(1, 1, s, 192, dtype=torch.float64)], dim=-1)
    cos = torch.cat([cos_half, cos_half], dim=-1)
    sin = torch.cat([sin_half, sin_half], dim=-1)

    def apply_rope(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., : d // 2], x[..., d // 2 :]
        return x * cos + torch.cat([-x2, x1], dim=-1) * sin

    mask = torch.triu(torch.ones(s, s, dtype=torch.bool), diagonal=1)

    # 1. Reference Gemma 4 attention: K = RoPE(V * w), V = V
    q_ref = q_raw.clone().requires_grad_(True)
    v_ref = v_base.clone().requires_grad_(True)
    w_ref = w_base.clone().requires_grad_(True)
    k_ref = apply_rope(v_ref * w_ref)
    sc_ref = torch.matmul(q_ref, k_ref.repeat_interleave(gqa, dim=1).transpose(-2, -1)) * scale
    p_ref = torch.softmax(sc_ref.masked_fill(mask, float("-inf")), dim=-1)
    o_ref = torch.matmul(p_ref, v_ref.repeat_interleave(gqa, dim=1)).transpose(1, 2)
    o_ref.backward(do)

    # 2. Exact algebraic MLA + permuted [rope(128), nope(384)] backward (no division by w!)
    q_m = q_raw.clone().requires_grad_(True)
    v_m = v_base.clone().requires_grad_(True)
    w_m = w_base.clone().requires_grad_(True)
    k_m = apply_rope(v_m * w_m)

    # Forward via MLA: Q_rope @ K_rope^T + Q_v @ V^T with Q_v[rope]=0, Q_v[nope]=Q[nope]*w[nope]
    q_rope = torch.cat([q_m[..., :64], q_m[..., 256:320]], dim=-1)
    k_rope = torch.cat([k_m[..., :64], k_m[..., 256:320]], dim=-1)
    qv = q_m * w_m
    qv = qv.clone()
    qv[..., :64] = 0.0
    qv[..., 256:320] = 0.0
    sc_mla = (
        torch.matmul(q_rope, k_rope.repeat_interleave(gqa, dim=1).transpose(-2, -1))
        + torch.matmul(qv, v_m.repeat_interleave(gqa, dim=1).transpose(-2, -1))
    ) * scale
    p_mla = torch.softmax(sc_mla.masked_fill(mask, float("-inf")), dim=-1)
    o_mla = torch.matmul(p_mla, v_m.repeat_interleave(gqa, dim=1)).transpose(1, 2)

    assert torch.allclose(o_mla, o_ref, atol=1e-12, rtol=1e-12)

    # Permuted zero-wasted-FLOP backward: Q_eff = [Q_rope, Q_nope*w], K_eff = [K_rope, V_nope]
    q_eff = _permute_64_256(q_m.detach())
    w_perm = _permute_64_256(w_m.detach())
    q_eff[..., 128:] = q_eff[..., 128:] * w_perm[128:]
    v_perm = _permute_64_256(v_m.detach())
    k_eff = v_perm.clone()
    k_eff[..., :128] = _permute_64_256(k_m.detach())[..., :128]
    do_perm = _permute_64_256(do.transpose(1, 2))
    o_perm = _permute_64_256(o_mla.detach().transpose(1, 2))

    # Shared upper half invariant: K_eff[..., 256:512] == V_perm[..., 256:512]
    assert torch.equal(k_eff[..., 256:512], v_perm[..., 256:512])

    dpsum = (o_perm * do_perm).sum(dim=-1, keepdim=True)
    dp = torch.matmul(do_perm, v_perm.repeat_interleave(gqa, dim=1).transpose(-2, -1))
    ds = scale * p_mla.detach() * (dp - dpsum)

    dq_eff = torch.matmul(ds, k_eff.repeat_interleave(gqa, dim=1))
    dq_perm = dq_eff.clone()
    dq_perm[..., 128:] = dq_eff[..., 128:] * w_perm[128:]
    grad_q = _permute_64_256(dq_perm)

    grad_w_nope_perm = torch.zeros_like(w_perm)
    grad_w_nope_perm[128:] = (dq_eff[..., 128:] * _permute_64_256(q_m.detach())[..., 128:]).sum(dim=(0, 1, 2))
    grad_w_nope = _permute_64_256(grad_w_nope_perm)

    p_g = p_mla.detach().view(b, h_kv, gqa, s, s)
    ds_g = ds.view(b, h_kv, gqa, s, s)
    do_g = do_perm.view(b, h_kv, gqa, s, d)
    qe_g = q_eff.view(b, h_kv, gqa, s, d)
    dv_perm = torch.matmul(p_g.transpose(-2, -1), do_g).sum(dim=2)
    dv_perm[..., 128:] += torch.matmul(ds_g.transpose(-2, -1), qe_g[..., 128:]).sum(dim=2)
    dk_rope = torch.matmul(ds_g.transpose(-2, -1), qe_g[..., :128]).sum(dim=2)

    grad_v = _permute_64_256(dv_perm)
    grad_k_rope_only = torch.zeros_like(k_m)
    grad_k_rope_only[..., :64] = dk_rope[..., :64]
    grad_k_rope_only[..., 256:320] = dk_rope[..., 64:128]

    # Compose through k_m = apply_rope(v_m * w_m) + direct grad_v & grad_w_nope
    torch.autograd.backward([k_m, v_m, w_m], [grad_k_rope_only, grad_v, grad_w_nope])

    assert torch.allclose(grad_q, q_ref.grad, atol=1e-12, rtol=1e-12)
    assert torch.allclose(v_m.grad, v_ref.grad, atol=1e-12, rtol=1e-12)
    assert torch.allclose(w_m.grad, w_ref.grad, atol=1e-12, rtol=1e-12)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
