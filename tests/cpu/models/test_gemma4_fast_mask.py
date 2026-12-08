#!/usr/bin/env python
"""CPU tests for ``sdpa_flex_sliding_mask`` and ``_LazyCausalMask``: bit-exact parity with dense ``sdpa_mask``,
zero-materialization on fast paths (document layouts, key intervals, FlexAttention block masks, full-slice
KV-sharing, gradient checkpointing), and conservative fallback on padded / bidirectional / custom masks."""

from __future__ import annotations

import weakref
from unittest.mock import patch

import pytest
import torch
from torch.distributed.fsdp._fully_shard._fsdp_common import _cast_fp_tensor
from torch.nn.attention import flex_attention as flex_attention_module
from torch.nn.attention.flex_attention import flex_attention
from torch.utils.checkpoint import checkpoint
from transformers.masking_utils import (
    ALL_MASK_ATTENTION_FUNCTIONS,
    create_causal_mask,
    create_sliding_window_causal_mask,
)
from transformers.models.gemma4.configuration_gemma4 import Gemma4Config, Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM, Gemma4ForConditionalGeneration

from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.sdpa_flex_sliding import (
    SDPA_FLEX_SLIDING,
    _causal_document_layout,
    _LazyCausalMask,
    _row_key_intervals,
    causal_documents,
    lazy_causal_mask_enabled,
    register_flex_sliding_attention,
    row_block_masks,
    sliding_documents,
)
from tests.common.flex_sliding import flex_sliding_on_cpu, no_device_check
from tests.common.numerics import fro_rel_err


def _gemma4_config(
    attn_impl: str,
    *,
    sliding_window: int = 32,
    num_kv_shared_layers: int = 0,
    hidden_size_per_layer_input: int = 0,
) -> Gemma4TextConfig:
    cfg = Gemma4TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        global_head_dim=16,
        num_global_key_value_heads=1,
        sliding_window=sliding_window,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        enable_moe_block=False,
        hidden_size_per_layer_input=hidden_size_per_layer_input,
        num_kv_shared_layers=num_kv_shared_layers,
    )
    cfg._attn_implementation = attn_impl
    return cfg


def _make_packed_pos_ids(rows: list[list[int]]) -> torch.Tensor:
    return torch.stack([torch.cat([torch.arange(n) for n in row]) for row in rows])


def _dense_ref_mask(creator, cfg, embeds, attention_mask=None, position_ids=None, **kwargs):
    ref_cfg = Gemma4TextConfig(**cfg.to_dict())
    ref_cfg._attn_implementation = "sdpa"
    return creator(
        config=ref_cfg,
        inputs_embeds=embeds,
        attention_mask=attention_mask,
        cache=None,
        position_ids=position_ids,
        **kwargs,
    )


def test_env_flag_defaults_on_and_disables_lazy_mask(monkeypatch):
    register_flex_sliding_attention()
    monkeypatch.delenv("HALO_LAZY_CAUSAL_MASK", raising=False)
    assert lazy_causal_mask_enabled() is True

    cfg = _gemma4_config(SDPA_FLEX_SLIDING, sliding_window=16)
    embeds = torch.zeros(1, 40, 64)
    pos = _make_packed_pos_ids([[25, 15]])

    lazy = create_sliding_window_causal_mask(cfg, embeds, None, None, position_ids=pos)
    assert isinstance(lazy, _LazyCausalMask)
    assert lazy._dense is None

    monkeypatch.setenv("HALO_LAZY_CAUSAL_MASK", "0")
    assert lazy_causal_mask_enabled() is False
    dense = create_sliding_window_causal_mask(cfg, embeds, None, None, position_ids=pos)
    assert type(dense) is torch.Tensor
    assert torch.equal(dense, lazy._materialize())


@pytest.mark.parametrize(
    ("rows", "sliding_window", "all_ones_2d"),
    [
        ([[48]], 16, False),
        ([[48]], 16, True),
        ([[16]], 32, False),
        ([[30, 18]], 16, False),
        ([[10, 1, 1, 20, 8]], 16, False),
        ([[20, 20], [40]], 16, False),
        ([[15, 25], [10, 10, 20]], 64, False),
    ],
)
@pytest.mark.parametrize("kind", ["causal", "sliding"])
def test_lazy_mask_matches_dense_sdpa_mask_and_avoids_materialization(rows, sliding_window, all_ones_2d, kind):
    register_flex_sliding_attention()
    cfg = _gemma4_config(SDPA_FLEX_SLIDING, sliding_window=sliding_window)
    batch, seq = len(rows), sum(rows[0])
    embeds = torch.zeros(batch, seq, 64)
    if all_ones_2d:
        attn_2d = torch.ones(batch, seq, dtype=torch.long)
        pos = torch.arange(seq).unsqueeze(0).expand(batch, -1)
    else:
        attn_2d = None
        pos = _make_packed_pos_ids(rows)

    creator = create_causal_mask if kind == "causal" else create_sliding_window_causal_mask
    got = creator(cfg, embeds, attn_2d, None, position_ids=pos)
    ref = _dense_ref_mask(creator, cfg, embeds, attn_2d, position_ids=pos)

    if ref is None:
        assert got is None
        return

    assert isinstance(got, _LazyCausalMask)
    assert isinstance(got, torch.Tensor)
    assert got.shape == ref.shape == (batch, 1, seq, seq)
    assert got.dtype == ref.dtype == torch.bool
    assert got.device == ref.device
    assert got.ndim == 4 and got.dim() == 4
    assert got.detach() is got
    assert got[:, :, slice(0, None), :] is got  # no-op full slice (Gemma4 logits_to_keep=0)
    assert "materialized=False" in repr(got)
    assert got._dense is None

    req_window = None if kind == "causal" else sliding_window
    got_layout = _causal_document_layout(got, req_window)
    ref_layout = _causal_document_layout(ref, req_window)
    assert got_layout is not None and ref_layout is not None
    assert torch.equal(got_layout.cu_seqlens, ref_layout.cu_seqlens)
    assert got_layout.max_len == ref_layout.max_len
    assert got_layout.single_doc_per_row == ref_layout.single_doc_per_row

    if kind == "sliding":
        got_sd = sliding_documents(got, sliding_window)
        ref_sd = sliding_documents(ref, sliding_window)
        assert got_sd is not None and ref_sd is not None
        assert torch.equal(got_sd[0], ref_sd[0]) and got_sd[1] == ref_sd[1]
    else:
        got_cd = causal_documents(got)
        ref_cd = causal_documents(ref)
        assert got_cd is not None and ref_cd is not None
        assert torch.equal(got_cd[0], ref_cd[0]) and got_cd[1] == ref_cd[1]

    got_intervals = _row_key_intervals(got)
    ref_intervals = _row_key_intervals(ref)
    assert got_intervals is not None and ref_intervals is not None
    for (gf, gl), (rf, rl) in zip(got_intervals, ref_intervals, strict=True):
        assert torch.equal(gf, rf)
        assert torch.equal(gl, rl)

    got_bms = row_block_masks(got)
    ref_bms = row_block_masks(ref)
    assert got_bms is not None and ref_bms is not None
    for gb, rb in zip(got_bms, ref_bms, strict=True):
        assert torch.equal(gb.kv_num_blocks, rb.kv_num_blocks)
        assert torch.equal(gb.kv_indices, rb.kv_indices)
        assert torch.equal(gb.full_kv_num_blocks, rb.full_kv_num_blocks)
        assert torch.equal(gb.full_kv_indices, rb.full_kv_indices)

    # All fast-path queries above must leave the dense O(S^2) matrix unmaterialized.
    assert got._dense is None

    # Real tensor ops materialize lazily and match sdpa_mask bit-for-bit.
    sliced = got[:, :, -3:, :]
    assert type(sliced) is torch.Tensor
    assert torch.equal(sliced, ref[:, :, -3:, :])
    assert got._dense is not None
    assert torch.equal(got, ref)


def test_non_zero_starting_packed_position_ids_match_sdpa_mask():
    """Packed segments whose position_ids jump (e.g. [5, 6, 7, 2, 3]) still match sdpa_mask bit-for-bit."""
    register_flex_sliding_attention()
    cfg = _gemma4_config(SDPA_FLEX_SLIDING, sliding_window=4)
    pos = torch.tensor([[5, 6, 7, 8, 9, 2, 3, 4, 0, 0]])
    embeds = torch.zeros(1, pos.shape[1], 64)
    for creator, win in ((create_causal_mask, None), (create_sliding_window_causal_mask, 4)):
        got = creator(cfg, embeds, None, None, position_ids=pos)
        ref = _dense_ref_mask(creator, cfg, embeds, None, position_ids=pos)
        assert isinstance(got, _LazyCausalMask)
        gl, rl = _causal_document_layout(got, win), _causal_document_layout(ref, win)
        assert gl is not None and rl is not None
        assert torch.equal(gl.cu_seqlens, rl.cu_seqlens) and gl.max_len == rl.max_len
        assert got._dense is None
        assert torch.equal(got, ref)


def test_window_mismatch_returns_none_just_like_dense_mask():
    register_flex_sliding_attention()
    cfg = _gemma4_config(SDPA_FLEX_SLIDING, sliding_window=16)
    embeds = torch.zeros(1, 64, 64)
    pos = _make_packed_pos_ids([[40, 24]])

    sliding_mask = create_sliding_window_causal_mask(cfg, embeds, None, None, position_ids=pos)
    full_mask = create_causal_mask(cfg, embeds, None, None, position_ids=pos)
    assert isinstance(sliding_mask, _LazyCausalMask) and isinstance(full_mask, _LazyCausalMask)

    # max_len=40 > 16, so full vs sliding(16) genuinely differ.
    assert causal_documents(sliding_mask) is None
    assert sliding_documents(full_mask, 16) is None
    assert sliding_documents(sliding_mask, 32) is None
    assert sliding_documents(sliding_mask, 16) is not None
    assert sliding_mask._dense is None and full_mask._dense is None

    # When every doc has length <= window (max_len=12 <= 16), window clips nothing.
    short_pos = _make_packed_pos_ids([[12, 10, 8]])
    short_embeds = torch.zeros(1, 30, 64)
    short_sliding = create_sliding_window_causal_mask(cfg, short_embeds, None, None, position_ids=short_pos)
    assert causal_documents(short_sliding) is not None
    assert short_sliding._dense is None


def test_padded_bidirectional_and_custom_overlay_masks_stay_dense():
    register_flex_sliding_attention()
    cfg = _gemma4_config(SDPA_FLEX_SLIDING, sliding_window=16)
    embeds = torch.zeros(2, 32, 64)

    # 1. Padded 2D attention mask (has zeros) -> falls back to dense sdpa_mask.
    padded = torch.ones(2, 32, dtype=torch.long)
    padded[1, 20:] = 0
    m_pad = create_sliding_window_causal_mask(cfg, embeds, padded, None)
    assert type(m_pad) is torch.Tensor
    assert torch.equal(m_pad, _dense_ref_mask(create_sliding_window_causal_mask, cfg, embeds, padded))

    # 2. Custom or_mask_function (e.g. bidirectional vision tokens) -> dense sdpa_mask.
    def vision_or(b, h, q_idx, kv_idx):
        return (q_idx >= 4) & (q_idx < 10) & (kv_idx >= 4) & (kv_idx < 10)

    m_or = create_causal_mask(cfg, embeds, None, None, or_mask_function=vision_or)
    assert type(m_or) is torch.Tensor
    assert torch.equal(m_or, _dense_ref_mask(create_causal_mask, cfg, embeds, None, or_mask_function=vision_or))

    # 3. block_sequence_ids -> dense sdpa_mask.
    block_ids = torch.full((2, 32), -1, dtype=torch.long)
    block_ids[:, 4:10] = 0
    m_blk = create_causal_mask(cfg, embeds, None, None, block_sequence_ids=block_ids)
    assert type(m_blk) is torch.Tensor
    assert torch.equal(m_blk, _dense_ref_mask(create_causal_mask, cfg, embeds, None, block_sequence_ids=block_ids))

    # 4. Bidirectional config -> dense or None (never _LazyCausalMask).
    bidir_cfg = _gemma4_config(SDPA_FLEX_SLIDING, sliding_window=16)
    bidir_cfg.is_causal = False
    m_bi = create_sliding_window_causal_mask(bidir_cfg, embeds, None, None)
    assert not isinstance(m_bi, _LazyCausalMask)


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_lazy_mask_survives_gradient_checkpointing_without_materializing(use_reentrant):
    register_flex_sliding_attention()
    cfg = _gemma4_config(SDPA_FLEX_SLIDING, sliding_window=16)
    embeds = torch.randn(1, 48, 64, requires_grad=True)
    pos = _make_packed_pos_ids([[30, 18]])
    mask = create_sliding_window_causal_mask(cfg, embeds, None, None, position_ids=pos)
    assert isinstance(mask, _LazyCausalMask)

    seen_types: list[type] = []

    def layer_fn(x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        seen_types.append(type(attn_mask))
        layout = _causal_document_layout(attn_mask, 16)
        assert layout is not None and layout.max_len == 30
        return x * x

    out = checkpoint(layer_fn, embeds, mask, use_reentrant=use_reentrant)
    out.sum().backward()
    assert seen_types == [_LazyCausalMask, _LazyCausalMask]
    assert mask._dense is None


def test_lazy_mask_and_cached_block_masks_are_freed_together():
    register_flex_sliding_attention()
    cfg = _gemma4_config(SDPA_FLEX_SLIDING, sliding_window=16)
    embeds = torch.zeros(1, 200, 64)
    pos = _make_packed_pos_ids([[120, 80]])
    mask = create_sliding_window_causal_mask(cfg, embeds, None, None, position_ids=pos)
    bms = row_block_masks(mask)
    assert bms is not None and mask._dense is None
    bm_ref = weakref.ref(bms[0])
    del mask, bms
    assert bm_ref() is None


@pytest.mark.parametrize(("num_kv_shared_layers", "per_layer_dim"), [(0, 0), (2, 16)])
def test_gemma4_tiny_model_with_lazy_mask_matches_sdpa_and_never_materializes(num_kv_shared_layers, per_layer_dim):
    register_flex_sliding_attention()
    torch.manual_seed(0)
    ref = Gemma4ForCausalLM(
        _gemma4_config(
            "sdpa",
            sliding_window=32,
            num_kv_shared_layers=num_kv_shared_layers,
            hidden_size_per_layer_input=per_layer_dim,
        )
    )
    cand = Gemma4ForCausalLM(
        _gemma4_config(
            SDPA_FLEX_SLIDING,
            sliding_window=32,
            num_kv_shared_layers=num_kv_shared_layers,
            hidden_size_per_layer_input=per_layer_dim,
        )
    )
    cand.load_state_dict(ref.state_dict())

    lengths = [140, 25, 100]
    ids = torch.randint(3, 128, (1, sum(lengths)), generator=torch.Generator().manual_seed(7))
    pos = _make_packed_pos_ids([lengths])
    batch = {"input_ids": ids, "position_ids": pos, "labels": ids, "use_cache": False}

    created_masks: list[_LazyCausalMask] = []
    real_mask_fn = ALL_MASK_ATTENTION_FUNCTIONS[SDPA_FLEX_SLIDING]

    def spy_mask(*args, **kwargs):
        m = real_mask_fn(*args, **kwargs)
        if isinstance(m, _LazyCausalMask):
            created_masks.append(m)
        return m

    with (
        patch.object(flex_attention_module, "_validate_device", no_device_check),
        patch.object(sdpa_flex_sliding, "_compiled_flex", flex_attention),
        patch.dict(sdpa_flex_sliding.ALL_ATTENTION_FUNCTIONS._global_mapping, {SDPA_FLEX_SLIDING: flex_sliding_on_cpu}),
        patch.dict(ALL_MASK_ATTENTION_FUNCTIONS._global_mapping, {SDPA_FLEX_SLIDING: spy_mask}),
    ):
        cand_out = cand(**batch)
        cand_out.loss.backward()

    ref_out = ref(**batch)
    ref_out.loss.backward()

    assert len(created_masks) == 2  # full_attention + sliding_attention
    assert all(m._dense is None for m in created_masks), "fast paths must never materialize the dense O(S^2) mask"
    torch.testing.assert_close(cand_out.loss, ref_out.loss, rtol=1e-5, atol=1e-6)
    for (name, p_ref), (_, p_cand) in zip(ref.named_parameters(), cand.named_parameters(), strict=True):
        if p_ref.grad is not None:
            assert fro_rel_err(p_cand.grad, p_ref.grad) < 1e-4, name


def test_lazy_mask_module_predicates_and_noop_to_do_not_materialize():
    """FSDP2 ``_cast_fp_tensor`` calls ``torch.is_floating_point(x)`` and ``_to_kwargs`` calls ``x.to(device)``;
    neither may materialize the ``O(B * S^2)`` dense mask."""
    register_flex_sliding_attention()
    cfg = _gemma4_config(SDPA_FLEX_SLIDING, sliding_window=16)
    embeds = torch.zeros(1, 48, 64)
    pos = _make_packed_pos_ids([[30, 18]])
    mask = create_sliding_window_causal_mask(cfg, embeds, None, None, position_ids=pos)
    ref = _dense_ref_mask(create_sliding_window_causal_mask, cfg, embeds, None, position_ids=pos)
    assert isinstance(mask, _LazyCausalMask)

    assert torch.is_floating_point(mask) is False
    assert torch.is_complex(mask) is False
    assert torch.is_signed(mask) is False
    assert torch.is_conj(mask) is False
    assert torch.is_neg(mask) is False
    assert torch.numel(mask) == 48 * 48
    assert mask.to(mask.device) is mask
    assert mask.to(torch.bool) is mask
    assert mask.to(device=mask.device, dtype=torch.bool) is mask
    assert mask.to(device=mask.device, non_blocking=True) is mask
    assert mask._dense is None

    # Non-no-op .to() (dtype cast or copy=True) must materialize and match sdpa_mask bit-for-bit.
    as_f32 = mask.to(torch.float32)
    assert type(as_f32) is torch.Tensor
    assert as_f32.dtype == torch.float32
    assert torch.equal(as_f32, ref.to(torch.float32))
    assert mask._dense is not None

    mask2 = create_sliding_window_causal_mask(cfg, embeds, None, None, position_ids=pos)
    assert isinstance(mask2, _LazyCausalMask)
    copied = mask2.to(copy=True)
    assert type(copied) is torch.Tensor
    assert torch.equal(copied, ref)
    assert mask2._dense is not None


def test_gemma4_vision_model_text_only_mm_token_type_ids_stays_lazy_and_vision_stays_dense():
    """``Gemma4Model.forward`` routes ``mm_token_type_ids`` through ``create_masks_for_vision_model``: all-zero
    text-only rows must stay lazy and match ``sdpa_mask``, while vision spans (``mm_token_type_ids != 0``) stay dense."""
    register_flex_sliding_attention()
    text_cfg = _gemma4_config(SDPA_FLEX_SLIDING, sliding_window=16)
    text_cfg.use_bidirectional_attention = "vision"
    vlm_cfg = Gemma4Config(text_config=text_cfg.to_dict())
    vlm_cfg._attn_implementation = SDPA_FLEX_SLIDING
    vlm_cfg.text_config._attn_implementation = SDPA_FLEX_SLIDING
    model = Gemma4ForConditionalGeneration(vlm_cfg)

    ref_text_cfg = _gemma4_config("sdpa", sliding_window=16)
    ref_text_cfg.use_bidirectional_attention = "vision"
    ref_vlm_cfg = Gemma4Config(text_config=ref_text_cfg.to_dict())
    ref_vlm_cfg._attn_implementation = "sdpa"
    ref_vlm_cfg.text_config._attn_implementation = "sdpa"
    ref_model = Gemma4ForConditionalGeneration(ref_vlm_cfg)
    ref_model.load_state_dict(model.state_dict())

    seq = 48
    ids = torch.randint(3, 128, (1, seq), generator=torch.Generator().manual_seed(11))
    zeros_tti = torch.zeros(1, seq, dtype=torch.long)
    pos_packed = _make_packed_pos_ids([[30, 18]])

    seen_masks: list[torch.Tensor | None] = []
    real_mask_fn = ALL_MASK_ATTENTION_FUNCTIONS[SDPA_FLEX_SLIDING]

    def spy_mask(*args, **kwargs):
        m = real_mask_fn(*args, **kwargs)
        seen_masks.append(m)
        return m

    def stub_attn(module, q, k, v, attention_mask, **kwargs):
        return torch.zeros_like(q).transpose(1, 2).contiguous(), None

    with (
        patch.dict(ALL_MASK_ATTENTION_FUNCTIONS._global_mapping, {SDPA_FLEX_SLIDING: spy_mask}),
        patch.dict(sdpa_flex_sliding.ALL_ATTENTION_FUNCTIONS._global_mapping, {SDPA_FLEX_SLIDING: stub_attn}),
        torch.no_grad(),
    ):
        model(input_ids=ids, position_ids=pos_packed, mm_token_type_ids=zeros_tti, use_cache=False)

    assert len(seen_masks) == 2
    assert all(isinstance(m, _LazyCausalMask) and m._dense is None for m in seen_masks)

    # Compare materialized lazy sliding mask against reference sdpa_mask on vision-model path.
    ref_masks: list[torch.Tensor | None] = []
    real_sdpa_mask = ALL_MASK_ATTENTION_FUNCTIONS["sdpa"]

    def spy_sdpa_mask(*args, **kwargs):
        m = real_sdpa_mask(*args, **kwargs)
        ref_masks.append(m)
        return m

    with (
        patch.dict(ALL_MASK_ATTENTION_FUNCTIONS._global_mapping, {"sdpa": spy_sdpa_mask}),
        patch.dict(sdpa_flex_sliding.ALL_ATTENTION_FUNCTIONS._global_mapping, {"sdpa": stub_attn}),
        torch.no_grad(),
    ):
        ref_model(input_ids=ids, position_ids=pos_packed, mm_token_type_ids=zeros_tti, use_cache=False)

    assert len(ref_masks) == 2
    for got_m, ref_m in zip(seen_masks, ref_masks, strict=True):
        assert torch.equal(got_m._materialize(), ref_m)

    # Non-zero mm_token_type_ids (vision tokens = 1) must fall back to dense tensor for sliding_attention.
    vision_tti = torch.zeros(1, seq, dtype=torch.long)
    vision_tti[:, 4:10] = 1
    seen_masks.clear()
    with (
        patch.dict(ALL_MASK_ATTENTION_FUNCTIONS._global_mapping, {SDPA_FLEX_SLIDING: spy_mask}),
        patch.dict(sdpa_flex_sliding.ALL_ATTENTION_FUNCTIONS._global_mapping, {SDPA_FLEX_SLIDING: stub_attn}),
        torch.no_grad(),
    ):
        model(input_ids=ids, mm_token_type_ids=vision_tti, use_cache=False)
    assert any(type(m) is torch.Tensor for m in seen_masks)


def test_lazy_mask_survives_fsdp2_cast_fp_tensor_without_materializing():
    """Directly exercise PyTorch FSDP2's ``_cast_fp_tensor`` on ``_LazyCausalMask`` (the exact pre-forward hook
    that previously materialized ``[B, 1, S, S]`` on layer 0)."""
    register_flex_sliding_attention()
    cfg = _gemma4_config(SDPA_FLEX_SLIDING, sliding_window=16)
    embeds = torch.zeros(1, 64, 64)
    mask = create_sliding_window_causal_mask(cfg, embeds, None, None)
    assert isinstance(mask, _LazyCausalMask)
    out = _cast_fp_tensor(torch.bfloat16, mask)
    assert out is mask
    assert mask._dense is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
