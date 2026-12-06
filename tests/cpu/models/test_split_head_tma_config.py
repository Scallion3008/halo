"""CPU unit tests for Blackwell SM100+ TMA gating and launch configs in ``halo.kernels.split_head_attention``."""

from unittest.mock import patch

import pytest
import torch

from halo.kernels import split_head_attention as sha


def test_use_blackwell_tma_gates_on_sm100_head_dim_and_descriptor():
    cuda = torch.device("cuda:0")
    dummy_desc = object()

    with patch.object(sha, "_TensorDescriptor", dummy_desc), patch.object(sha, "_sm_major", lambda _: 10):
        assert sha._use_blackwell_tma(cuda, 512) is True
        assert sha._use_blackwell_tma(cuda, 256) is True
        assert sha._use_blackwell_tma(cuda, 128) is False
        assert sha._use_blackwell_tma(cuda, 64) is False

    with patch.object(sha, "_TensorDescriptor", dummy_desc), patch.object(sha, "_sm_major", lambda _: 9):
        assert sha._use_blackwell_tma(cuda, 512) is False
        assert sha._use_blackwell_tma(cuda, 256) is False

    with patch.object(sha, "_TensorDescriptor", None), patch.object(sha, "_sm_major", lambda _: 10):
        assert sha._use_blackwell_tma(cuda, 512) is False
        assert sha._use_blackwell_tma(cuda, 256) is False


def test_sm100_launch_configs_for_512_and_256():
    cfg_512 = sha.LAUNCH_CONFIGS[(10, 512)]
    assert (cfg_512.fwd.block_m, cfg_512.fwd.block_n, cfg_512.fwd.stages) == (64, 32, 2)
    assert (cfg_512.bwd_dkdv.block_m, cfg_512.bwd_dkdv.block_n, cfg_512.bwd_dkdv.stages) == (64, 64, 1)
    assert (cfg_512.bwd_dq.block_m, cfg_512.bwd_dq.block_n, cfg_512.bwd_dq.stages) == (64, 64, 1)
    assert cfg_512.bwd_dv is not None
    assert (cfg_512.bwd_dv.block_m, cfg_512.bwd_dv.block_n, cfg_512.bwd_dv.stages) == (32, 64, 2)

    cfg_256 = sha.LAUNCH_CONFIGS[(10, 256)]
    assert (cfg_256.fwd.block_m, cfg_256.fwd.block_n, cfg_256.fwd.stages, cfg_256.fwd.warp_specialize) == (
        128,
        64,
        2,
        False,
    )
    assert (
        cfg_256.bwd_dkdv.block_m,
        cfg_256.bwd_dkdv.block_n,
        cfg_256.bwd_dkdv.stages,
        cfg_256.bwd_dkdv.warp_specialize,
    ) == (32, 128, 2, True)
    assert cfg_256.bwd_dv is not None
    assert (cfg_256.bwd_dv.block_m, cfg_256.bwd_dv.block_n, cfg_256.bwd_dv.stages, cfg_256.bwd_dv.warp_specialize) == (
        32,
        128,
        2,
        True,
    )
    assert (cfg_256.bwd_dq.block_m, cfg_256.bwd_dq.block_n, cfg_256.bwd_dq.stages, cfg_256.bwd_dq.warp_specialize) == (
        128,
        32,
        2,
        True,
    )


def test_gqa_split_floor_covers_32k_global_d512():
    # At 32k x 1 with Hkv=2 and BN=64, single-CTA D=512 produces 1024 KV CTAs; floor must stay above that.
    assert sha._GQA_SPLIT_CTA_FLOOR >= 4096
    assert sha._GQA_SPLIT_WINDOW_CTA_FLOOR < sha._GQA_SPLIT_CTA_FLOOR


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
