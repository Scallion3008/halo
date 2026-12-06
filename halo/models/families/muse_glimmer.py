"""Persistent Triton centered RMSNorm (skipping frozen dW) + native F.rms_norm for Muse Glimmer."""

from __future__ import annotations

import torch
from liger_kernel.transformers import LigerRMSNorm
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import env_flag
from halo.kernels.centered_rmsnorm import centered_rmsnorm_frozen_weight
from halo.models.gradient_checkpointing import patch_layer_forward

UPSTREAM_CENTERED_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
UPSTREAM_RMS_NORM_CLS = getattr(modeling_muse_glimmer, "MuseGlimmerTextRMSNorm", None)
UPSTREAM_RMS_NORM_FORWARD = UPSTREAM_RMS_NORM_CLS.forward if UPSTREAM_RMS_NORM_CLS is not None else None
_MAX_PERSISTENT_COLS = 16384


def _norm_eps(module: torch.nn.Module) -> float:
    eps = getattr(module, "variance_epsilon", None)
    if eps is None:
        eps = getattr(module, "eps", None)
    if eps is None:
        raise AttributeError(f"{type(module).__name__} exposes neither variance_epsilon nor eps")
    return float(eps)


def _centered_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if not hidden_states.is_cuda:
        return UPSTREAM_CENTERED_RMS_NORM_FORWARD(self, hidden_states)
    eps = _norm_eps(self)
    if not self.weight.requires_grad and hidden_states.shape[-1] <= _MAX_PERSISTENT_COLS:
        return centered_rmsnorm_frozen_weight(hidden_states, self.weight, eps)
    if not hasattr(self, "casting_mode"):
        self.variance_epsilon = eps
        self.offset = 1.0
        self.casting_mode = "gemma"
        self.in_place = False
        self.row_mode = None
    return LigerRMSNorm.forward(self, hidden_states)


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if not hidden_states.is_cuda:
        return UPSTREAM_RMS_NORM_FORWARD(self, hidden_states)
    weight = getattr(self, "weight", None)
    shape = (hidden_states.shape[-1],)
    eps = _norm_eps(self)
    if weight is not None and weight.dtype != hidden_states.dtype:
        return torch.nn.functional.rms_norm(hidden_states.float(), shape, weight.float(), eps).type_as(hidden_states)
    return torch.nn.functional.rms_norm(hidden_states, shape, weight, eps)


def apply_muse_glimmer_patches() -> None:
    """Idempotent. Controlled by ``HALO_MUSE_GLIMMER_FUSED_NORM`` (default on)."""
    if not env_flag("HALO_MUSE_GLIMMER_FUSED_NORM", True):
        return
    centered = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
    if centered.forward is not _centered_rms_norm_forward:
        patch_layer_forward(centered, _centered_rms_norm_forward)
    if UPSTREAM_RMS_NORM_CLS is not None and UPSTREAM_RMS_NORM_CLS.forward is not _rms_norm_forward:
        patch_layer_forward(UPSTREAM_RMS_NORM_CLS, _rms_norm_forward)
