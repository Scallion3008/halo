"""Gemma 4's router per-expert scale lookup routed through a deterministic Triton gather-reduce backward instead of
PyTorch's radix-sort ``index_put_`` backward."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers.models.gemma4 import modeling_gemma4

from halo.kernels.indexed_scale import indexed_scale
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters

# The forward transformers ships, before apply_gemma4_patches replaces it.
UPSTREAM_ROUTER_FORWARD = modeling_gemma4.Gemma4TextRouter.forward


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Upstream ``Gemma4TextRouter.forward`` with ``per_expert_scale[top_k_index]`` routed through
    :func:`indexed_scale`, avoiding PyTorch's radix-sort ``index_put_`` backward."""
    hidden_states = self.norm(hidden_states)
    hidden_states = hidden_states * self.scale * self.scalar_root_size
    expert_scores = self.proj(hidden_states)
    router_probabilities = F.softmax(expert_scores, dim=-1, dtype=torch.float32)
    top_k_weights, top_k_index = torch.topk(router_probabilities, k=self.config.top_k_experts, dim=-1)
    top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
    top_k_weights = top_k_weights * indexed_scale(self.per_expert_scale, top_k_index)
    return router_probabilities, top_k_weights, top_k_index


def apply_gemma4_patches() -> None:
    """Idempotent."""
    router = modeling_gemma4.Gemma4TextRouter
    if router.forward is _router_forward:
        return
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    patch_layer_forward(router, _router_forward)
