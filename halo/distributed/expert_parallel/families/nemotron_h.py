"""EP layer for Nemotron-H MoE: gateless experts on a latent, which is what travels between the ranks."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn

from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.fused_relu2 import (
    FusedRelu2,
    fused_relu2,
    fused_relu2_enabled,
    fused_relu2_linear,
    is_relu2_activation,
    warm_relu2_linear,
)
from halo.kernels.moe_router import (
    bf16_to_fp32_linear,
    fused_moe_router_enabled,
    fused_sigmoid_topk_router,
    supports_fused_sigmoid_topk,
    warm_sigmoid_topk_kernels,
)
from halo.models.moe.family_specs import NEMOTRON_H


class EPNemotronHMoELayer(EPGroupLimitedMoELayerBase):
    """EP layer for ``NemotronHMoE``. Routing reads the hidden state, while ``fc1_latent_proj`` and
    ``fc2_latent_proj`` stay replicated around the dispatch, so the wire and the experts run at the latent's width. The
    expert-TP sums sit inside that span: the FFN stays linear over its intermediate axis, whose relu2 is elementwise."""

    HF_MODULE_NAMES = ("NemotronHMoE",)
    FAMILY = NEMOTRON_H

    # The router's module never runs here, and the modeling has no aux loss to lose: the bias is the one balancing.
    SEVERS_AUX_LOSS = True

    @classmethod
    def _detect_hidden_dim(cls, router: nn.Module | None, experts: nn.Module) -> int:
        """The latent; the router's input width is the hidden state's, which never reaches the wire."""
        return experts.up_proj.shape[2]

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        super()._adopt_expert_compute(original_layer, experts)
        self._is_relu2 = is_relu2_activation(self.act_fn)
        shared = getattr(self, self._shared_expert_attr, None)
        if shared is not None and is_relu2_activation(getattr(shared, "act_fn", None)):
            shared.act_fn = FusedRelu2()
        self.fc1_latent_proj = original_layer.fc1_latent_proj
        self.fc2_latent_proj = original_layer.fc2_latent_proj

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False) -> None:
        start, end = self._local_expert_range(weights_already_sharded)
        up = experts.up_proj.data[start:end]  # [E, M, L]
        down = experts.down_proj.data[start:end]  # [E, L, M]
        if self.expert_tp_size > 1:
            up, down = self._etp_narrow(up, 1), self._etp_narrow(down, 2)
        self.up_proj = nn.Parameter(up.transpose(1, 2).contiguous())
        self.down_proj = nn.Parameter(down.transpose(1, 2).contiguous())

    def _expert_activation(self, tokens: torch.Tensor) -> torch.Tensor:
        """Fused ``relu2`` on CUDA when enabled; otherwise autocast off so ``pow(2)`` stays in ``tokens.dtype``."""
        if self._is_relu2:
            return fused_relu2(tokens)
        with torch.amp.autocast("cuda", enabled=False):
            return self.act_fn(tokens)

    def _supports_fused_down_unpermute(self, device: torch.device) -> bool:
        return (
            device.type == "cuda"
            and fused_relu2_enabled()
            and self._is_relu2
            and self._has_standard_grouped_projections()
            and type(self)._glu_ffn is EPNemotronHMoELayer._glu_ffn
        )

    def _warm_fused_router(self, device: torch.device, dtype: torch.dtype) -> None:
        if (
            device.type == "cuda"
            and fused_moe_router_enabled()
            and self.n_group == 1
            and supports_fused_sigmoid_topk(self.num_experts, self.top_k)
            and type(self)._routing_scores is EPGroupLimitedMoELayerBase._routing_scores
        ):
            split_bf16 = dtype == torch.bfloat16 and self.gate.weight.dtype == torch.bfloat16
            warm_sigmoid_topk_kernels(
                self.num_experts,
                self.top_k,
                device=device,
                split_bf16=split_bf16,
                hidden_dim=self.gate.weight.shape[1] if split_bf16 else None,
            )

    def _warm_fused_down_unpermute(self, device: torch.device, dtype: torch.dtype) -> None:
        if self._supports_fused_down_unpermute(device):
            self._warm_fused_relu2_down_unpermute(device, dtype)
        if getattr(self, self._shared_expert_attr, None) is not None and fused_relu2_enabled():
            warm_relu2_linear(device=device, dtype=dtype)
        self._warm_fused_router(device, dtype)

    @staticmethod
    def _can_fuse_shared_relu2_linear(shared: nn.Module, hidden_states: torch.Tensor) -> bool:
        down = getattr(shared, "down_proj", None)
        return (
            hidden_states.is_cuda
            and fused_relu2_enabled()
            and hasattr(shared, "up_proj")
            and isinstance(getattr(shared, "act_fn", None), FusedRelu2)
            and type(down) is nn.Linear
            and not down._forward_pre_hooks
            and not down._forward_hooks
            and not shared._forward_pre_hooks
            and not shared._forward_hooks
        )

    def _shared_expert_output(self, hidden_states: torch.Tensor) -> torch.Tensor:
        shared = getattr(self, self._shared_expert_attr)
        if self._can_fuse_shared_relu2_linear(shared, hidden_states):
            return fused_relu2_linear(shared.up_proj(hidden_states), shared.down_proj.weight, shared.down_proj.bias)
        return shared(hidden_states)

    def _compute_experts_grouped_fused(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
    ) -> torch.Tensor:
        return self._compute_experts_grouped_fused_relu2(
            tokens, experts, weights, output_dtype, recv_counts=recv_counts
        )

    def _glu_ffn(self, x: torch.Tensor, proj: Callable[[torch.Tensor, str], torch.Tensor]) -> torch.Tensor:
        return proj(self._expert_activation(proj(x, "up_proj")), "down_proj")

    def _glu_combine_name(self) -> str:
        return "none (gateless)"

    def _warm_expert_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        return self._expert_activation(gate_up)

    def _can_use_fused_router(self, flat: torch.Tensor) -> bool:
        return (
            self._can_use_fused_sigmoid_routing(flat)
            and flat.dtype == torch.bfloat16
            and self.gate.weight.dtype == torch.bfloat16
            and type(self)._router_logits is EPNemotronHMoELayer._router_logits
            and type(self).route_tokens_to_experts is EPGroupLimitedMoELayerBase.route_tokens_to_experts
        )

    def _route_hidden_states(self, flat: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        if self._can_use_fused_router(flat):
            bias = self._resolve_selection_bias(flat)
            return fused_sigmoid_topk_router(
                flat,
                self.gate.weight,
                bias,
                top_k=self.top_k,
                norm_topk_prob=self.norm_topk_prob,
                scaling_factor=self.routed_scaling_factor,
                eps=self._TOPK_WEIGHT_NORM_EPS,
            )
        return super()._route_hidden_states(flat, **kwargs)

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32 from the router's bf16 weight, as ``NemotronHTopkRouter`` computes them."""
        return bf16_to_fp32_linear(flat, self.gate.weight)

    def _dispatch_compute_combine(
        self, flat: torch.Tensor, experts: torch.Tensor, weights: torch.Tensor, input_dtype: torch.dtype
    ) -> torch.Tensor:
        routed = super()._dispatch_compute_combine(self.fc1_latent_proj(flat), experts, weights, input_dtype)
        return self.fc2_latent_proj(routed)

    def replicated_named_params(self) -> list:
        return super().replicated_named_params() + self._submodule_named_params(
            [("fc1_latent_proj", self.fc1_latent_proj), ("fc2_latent_proj", self.fc2_latent_proj)]
        )
