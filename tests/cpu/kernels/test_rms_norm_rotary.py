#!/usr/bin/env python
"""CPU tests for Halo's fused RMSNorm and partial/full RoPE kernels: reference parity, launch configs, env toggles,
and behavioral RoPE resolution."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from transformers.models.cohere2.modeling_cohere2 import apply_rotary_pos_emb as cohere2_rope
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4RMSNorm,
)
from transformers.models.gemma4.modeling_gemma4 import (
    apply_rotary_pos_emb as gemma4_rope,
)
from transformers.models.laguna.modeling_laguna import apply_rotary_pos_emb as laguna_rope

from halo.kernels.rms_norm import (
    _bwd_launch_config,
    _fwd_launch_config,
    eager_rms_norm,
    fused_rms_norm,
    fused_rms_norm_enabled,
)
from halo.kernels.rotary import (
    _fused_apply_rotary_pos_emb_with_position_ids,
    eager_apply_rotary_pos_emb,
    eager_apply_rotary_pos_emb_single,
    fused_apply_rotary_pos_emb,
    fused_apply_rotary_pos_emb_single,
    fused_rope_enabled,
    resolve_fused_rope,
)
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules


def _spec(model_type: str):
    return next(spec for spec in LIGER_FAMILY_SPECS if model_type in spec.model_types)


def test_env_flags_default_on_and_disable_cleanly(monkeypatch):
    monkeypatch.delenv("HALO_FUSED_RMS_NORM", raising=False)
    monkeypatch.delenv("HALO_FUSED_ROPE", raising=False)
    assert fused_rms_norm_enabled() is True
    assert fused_rope_enabled() is True

    monkeypatch.setenv("HALO_FUSED_RMS_NORM", "0")
    monkeypatch.setenv("HALO_FUSED_ROPE", "0")
    assert fused_rms_norm_enabled() is False
    assert fused_rope_enabled() is False


@pytest.mark.parametrize("n_cols", [16, 96, 256, 512, 1024, 2816, 4096, 7168, 8192])
@pytest.mark.parametrize("n_rows", [1, 7, 300, 4096, 65536])
def test_rms_norm_launch_configs_cover_every_row_without_idle_programs(n_cols, n_rows):
    block_n, rows_per_cta, num_warps = _fwd_launch_config(n_cols)
    assert block_n >= n_cols and (block_n & (block_n - 1)) == 0
    assert rows_per_cta >= 1 and num_warps in (4, 8, 16)

    b_block_n, rows_per_step, b_warps, num_programs, rows_per_prog = _bwd_launch_config(n_rows, n_cols, num_sms=148)
    assert b_block_n == block_n
    assert b_warps in (4, 8, 16)
    assert num_programs >= 1
    assert rows_per_prog % rows_per_step == 0
    assert num_programs * rows_per_prog >= n_rows
    assert (num_programs - 1) * rows_per_prog < n_rows


@pytest.mark.parametrize("casting_mode", ["gemma", "llama"])
@pytest.mark.parametrize("with_weight", [True, False])
@pytest.mark.parametrize("offset", [0.0, 1.0])
@pytest.mark.parametrize(
    ("act_dtype", "weight_dtype"),
    [(torch.float32, torch.float32), (torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32)],
)
def test_rms_norm_cpu_fallback_matches_reference(casting_mode, with_weight, offset, act_dtype, weight_dtype):
    torch.manual_seed(0)
    x = (torch.randn(3, 7, 96) * 2.5).to(act_dtype)
    weight = torch.randn(96).to(weight_dtype) if with_weight else None

    x_a = x.clone().requires_grad_(True)
    w_a = weight.clone().requires_grad_(True) if weight is not None else None
    out_a = fused_rms_norm(x_a, w_a, 1e-6, offset=offset, casting_mode=casting_mode)
    grad = torch.randn_like(out_a)
    out_a.backward(grad)

    x_b = x.clone().requires_grad_(True)
    w_b = weight.clone().requires_grad_(True) if weight is not None else None
    out_b = eager_rms_norm(x_b, w_b, 1e-6, offset=offset, casting_mode=casting_mode)
    out_b.backward(grad)

    assert torch.equal(out_a, out_b)
    assert torch.equal(x_a.grad, x_b.grad)
    if with_weight:
        assert torch.equal(w_a.grad, w_b.grad)


def test_rms_norm_rejects_unknown_casting_mode():
    with pytest.raises(ValueError, match="casting_mode"):
        fused_rms_norm(torch.randn(2, 16), None, 1e-6, casting_mode="unknown")


@pytest.mark.parametrize("unsqueeze_dim", [1, 2])
@pytest.mark.parametrize(("head_dim", "rot_dim"), [(16, 16), (16, 8), (24, 8)])
def test_rotary_cpu_single_and_pair_match_reference(unsqueeze_dim, head_dim, rot_dim):
    torch.manual_seed(0)
    b, s, hq, hk = 2, 5, 4, 2
    q_shape = (b, hq, s, head_dim) if unsqueeze_dim == 1 else (b, s, hq, head_dim)
    k_shape = (b, hk, s, head_dim) if unsqueeze_dim == 1 else (b, s, hk, head_dim)
    q = torch.randn(q_shape, dtype=torch.float32)
    k = torch.randn(k_shape, dtype=torch.float32)
    angles = torch.randn(b, s, rot_dim // 2, dtype=torch.float32)
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1)
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1)

    q_out = fused_apply_rotary_pos_emb_single(q, cos, sin, unsqueeze_dim=unsqueeze_dim)
    q_ref = eager_apply_rotary_pos_emb_single(q, cos, sin, unsqueeze_dim=unsqueeze_dim)
    assert torch.equal(q_out, q_ref)
    if rot_dim < head_dim:
        assert torch.equal(q_out[..., rot_dim:], q[..., rot_dim:])

    pq, pk = fused_apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)
    rq, rk = eager_apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)
    assert torch.equal(pq, rq) and torch.equal(pk, rk)


def test_resolve_fused_rope_classifies_real_and_synthetic_rotaries():
    # Gemma 4 takes a single tensor; Laguna takes (q, k) with partial/full rotate_half; Cohere 2 is interleaved.
    assert resolve_fused_rope(gemma4_rope) is fused_apply_rotary_pos_emb_single
    assert resolve_fused_rope(laguna_rope) is fused_apply_rotary_pos_emb
    assert resolve_fused_rope(cohere2_rope) is None

    def with_unused_position_ids(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
        del position_ids
        return eager_apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)

    def with_used_position_ids(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
        if position_ids is not None:
            cos = cos[:, :1].expand_as(cos)
            sin = sin[:, :1].expand_as(sin)
        return eager_apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)

    def half_width_full_rope(q, k, cos, sin, unsqueeze_dim=1):
        # GPT-OSS style: half-width cos/sin rotates the whole head instead of leaving the second half unchanged.
        cos_u = cos.unsqueeze(unsqueeze_dim)
        sin_u = sin.unsqueeze(unsqueeze_dim)
        if cos_u.shape[-1] == q.shape[-1] // 2:
            cos_u = torch.cat((cos_u, cos_u), dim=-1)
            sin_u = torch.cat((sin_u, sin_u), dim=-1)
        return eager_apply_rotary_pos_emb(
            q, k, cos_u.squeeze(unsqueeze_dim), sin_u.squeeze(unsqueeze_dim), unsqueeze_dim
        )

    def sign_flipped_single(x, cos, sin, unsqueeze_dim=1):
        cos = cos.unsqueeze(unsqueeze_dim)
        sin = sin.unsqueeze(unsqueeze_dim)
        half = x.shape[-1] // 2
        rot = torch.cat((x[..., half:], -x[..., :half]), dim=-1)
        return (x * cos) + (rot * sin)

    assert resolve_fused_rope(with_unused_position_ids) is _fused_apply_rotary_pos_emb_with_position_ids
    assert resolve_fused_rope(with_used_position_ids) is None
    assert resolve_fused_rope(half_width_full_rope) is None
    assert resolve_fused_rope(sign_flipped_single) is None
    assert resolve_fused_rope(None) is None
    assert resolve_fused_rope(fused_apply_rotary_pos_emb_single) is None


def test_resolve_fused_rope_preserves_rng_and_works_under_meta_device():
    torch.manual_seed(123)
    state_before = torch.get_rng_state()
    with torch.device("meta"):
        assert resolve_fused_rope(gemma4_rope) is fused_apply_rotary_pos_emb_single
        assert resolve_fused_rope(cohere2_rope) is None
    assert torch.equal(torch.get_rng_state(), state_before)


def test_apply_fused_modules_installs_toolkit_rope_idempotently():
    spec = _spec("gemma4_text")

    def stock_rope(x, cos, sin, unsqueeze_dim=1):
        return gemma4_rope(x, cos, sin, unsqueeze_dim=unsqueeze_dim)

    stock_rope.__module__ = "staged_gemma4_module"
    staged = SimpleNamespace(
        __name__="staged_gemma4_module",
        Gemma4RMSNorm=Gemma4RMSNorm,
        apply_rotary_pos_emb=stock_rope,
    )
    patched = apply_fused_modules(staged, spec, {"rms_norm": True}, toolkit_rope=True)
    assert "HaloRoPE" in patched
    assert staged.apply_rotary_pos_emb is fused_apply_rotary_pos_emb_single

    patched_again = apply_fused_modules(staged, spec, {"rms_norm": True}, toolkit_rope=True)
    assert "HaloRoPE" not in patched_again
    assert staged.apply_rotary_pos_emb is fused_apply_rotary_pos_emb_single


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
