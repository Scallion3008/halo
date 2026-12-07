"""Size-gated fused SwiGLU patch for Muse Glimmer's text MLP."""

from __future__ import annotations

import torch
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import env_flag, env_int
from halo.kernels.fused_glu import resolve_fused_glu_mul
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.peft_lora_fast import try_joint_lora_2

UPSTREAM_MLP_FORWARD = modeling_muse_glimmer.MuseGlimmerTextMLP.forward
_GLU_MUL_ATTR = "_halo_glimmer_glu_mul"
_MIN_TOKENS = env_int("HALO_MUSE_GLIMMER_FUSED_MLP_MIN_TOKENS", 1024)


def _fused_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    if not x.is_cuda:
        return UPSTREAM_MLP_FORWARD(self, x)
    joint = try_joint_lora_2(x, self.gate_proj, self.up_proj, self.training)
    if (x.numel() // x.shape[-1]) < _MIN_TOKENS:
        if joint is not None:
            gate, up = joint
            return self.down_proj(self.act_fn(gate) * up)
        return UPSTREAM_MLP_FORWARD(self, x)
    glu_mul = getattr(self, _GLU_MUL_ATTR, False)
    if glu_mul is False:
        glu_mul = resolve_fused_glu_mul(getattr(self, "act_fn", None))
        setattr(self, _GLU_MUL_ATTR, glu_mul)
    if glu_mul is None:
        if joint is not None:
            gate, up = joint
            return self.down_proj(self.act_fn(gate) * up)
        return UPSTREAM_MLP_FORWARD(self, x)
    if joint is not None:
        gate, up = joint
        return self.down_proj(glu_mul(gate, up))
    return self.down_proj(glu_mul(self.gate_proj(x), self.up_proj(x)))


def apply_muse_glimmer_mlp_patches() -> None:
    """Idempotent. Controlled by ``HALO_MUSE_GLIMMER_FUSED_MLP`` (default on)."""
    if not env_flag("HALO_MUSE_GLIMMER_FUSED_MLP", True):
        return
    mlp_cls = modeling_muse_glimmer.MuseGlimmerTextMLP
    if mlp_cls.forward is not _fused_mlp_forward:
        patch_layer_forward(mlp_cls, _fused_mlp_forward)
