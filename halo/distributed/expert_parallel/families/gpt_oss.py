"""EP layer for GptOss MoE (interleaved fused experts with bias)."""

from __future__ import annotations

from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.hardware import current_device
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled
from halo.kernels.gptoss_expert_ffn import (
    fused_expert_ffn,
    resolve_fused_expert_ffn_rows,
    supports_fused_expert_ffn,
)
from halo.kernels.lowp.spec import LowpSpec
from halo.kernels.moe_permute import MoEExpertBiasGather
from halo.models.moe.balancing import BALANCING_BIASES_ATTR
from halo.models.moe.expert_layout import split_interleaved_gate_up
from halo.models.moe.family_specs import GPT_OSS

# The fused expert FFN's operands, in its argument order.
_FUSED_FFN_PARAMS = ("gate_up_proj", "gate_up_proj_bias", "down_proj", "down_proj_bias")


class EPGptOssMoELayer(EPMoELayerBase):
    HF_MODULE_NAMES = ("GptOssMLP",)
    FAMILY = GPT_OSS

    SUPPORTS_BIAS_BALANCING = True

    _ROUTER_ATTR = "router"
    # Whether the experts sit in the fused expert FFN's interleaved layout; adoption decides, low precision undoes it.
    _fused_expert_ffn = False

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """GptOss latches its own interleaved clamped-SwiGLU combine instead of an activation. ``alpha`` and ``limit``
        are attributes, since a substituted default corrupts every expert's clamp."""
        self._gptoss_glu = GluCombine.gptoss(experts.alpha, experts.limit)

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False):
        """``gate_up_proj`` is interleaved ``[g0,u0,g1,u1,...]``, as the fused expert FFN and the loop read it. The
        unfused grouped GEMM and ETP store it de-interleaved, because stride-2 slicing on grouped_mm outputs gives NaN
        backward gradients. Expert biases are optional."""
        self._require_fused_experts(experts)
        start, end = self._local_expert_range(weights_already_sharded)

        if self.expert_tp_size > 1:
            self._adopt_expert_params_tp(experts, start, end)
            return

        local_gate_up = experts.gate_up_proj.data[start:end]
        local_gate_up_bias = None
        if getattr(experts, "gate_up_proj_bias", None) is not None:
            local_gate_up_bias = experts.gate_up_proj_bias.data[start:end]
        self._fused_expert_ffn = self._supports_fused_expert_ffn(experts)
        if self._use_grouped_mm and not self._fused_expert_ffn:
            self._store_deinterleaved_gate_up(local_gate_up, local_gate_up_bias, requires_grad=True)
        else:
            self.gate_up_proj = nn.Parameter(local_gate_up.clone())
            if local_gate_up_bias is not None:
                self.gate_up_proj_bias = nn.Parameter(local_gate_up_bias.clone())

        self.down_proj = nn.Parameter(experts.down_proj.data[start:end].clone())
        if getattr(experts, "down_proj_bias", None) is not None:
            self.down_proj_bias = nn.Parameter(experts.down_proj_bias.data[start:end].clone())

    def _supports_fused_expert_ffn(self, experts: nn.Module) -> bool:
        """Grouped GEMM across EP ranks, whose experts are plain tensors outside FSDP, with both expert biases and no
        expert LoRA, which adapts gate and up apart; then the kernel's own device and knob check."""
        if not (self._use_grouped_mm and self.ep_size > 1 and self.ep_config.expert_lora is None):
            return False
        if getattr(experts, "gate_up_proj_bias", None) is None or getattr(experts, "down_proj_bias", None) is None:
            return False
        return supports_fused_expert_ffn(current_device(), self._gptoss_glu.alpha, self._gptoss_glu.limit)

    def _store_deinterleaved_gate_up(
        self, gate_up: torch.Tensor, gate_up_bias: torch.Tensor | None, *, requires_grad: bool
    ) -> None:
        gate, up = split_interleaved_gate_up(gate_up)
        self.gate_proj_gmm = nn.Parameter(gate.contiguous(), requires_grad=requires_grad)
        self.up_proj_gmm = nn.Parameter(up.contiguous(), requires_grad=requires_grad)
        if gate_up_bias is not None:
            gate_bias, up_bias = split_interleaved_gate_up(gate_up_bias)
            self.gate_proj_gmm_bias = nn.Parameter(gate_bias.contiguous(), requires_grad=requires_grad)
            self.up_proj_gmm_bias = nn.Parameter(up_bias.contiguous(), requires_grad=requires_grad)

    def set_lowp_compute(self, lowp: LowpSpec, *, weight_cacheable: bool) -> bool:
        """Low precision runs the unfused grouped GEMMs, so a fused-layout layer returns to their de-interleaved layout
        first, where gate and up are quantized as they always were. The loader applies it before any expert weight is
        registered for gradient sync or with the optimizer."""
        if self._fused_expert_ffn:
            gate_up, gate_up_bias = self.gate_up_proj, self.gate_up_proj_bias
            del self.gate_up_proj, self.gate_up_proj_bias
            self._store_deinterleaved_gate_up(gate_up.data, gate_up_bias.data, requires_grad=gate_up.requires_grad)
            self._fused_expert_ffn = False
        return super().set_lowp_compute(lowp, weight_cacheable=weight_cacheable)

    def _adopt_expert_params_tp(self, experts: nn.Module, start: int, end: int):
        """ETP-sharded params: de-interleave gate_up, shard the intermediate dim; ``down_proj`` shards on dim 1."""
        tp_rank = self.expert_tp_rank

        # [E, H, 2M] → two [E, H, M]; the biases likewise [E, 2M] → two [E, M].
        gate, up = split_interleaved_gate_up(experts.gate_up_proj.data[start:end])
        self.gate_proj = nn.Parameter(self._etp_narrow(gate.contiguous(), 2).clone())
        self.up_proj = nn.Parameter(self._etp_narrow(up.contiguous(), 2).clone())

        if getattr(experts, "gate_up_proj_bias", None) is not None:
            gate_bias, up_bias = split_interleaved_gate_up(experts.gate_up_proj_bias.data[start:end])
            self.gate_proj_bias = nn.Parameter(self._etp_narrow(gate_bias.contiguous(), 1).clone())
            self.up_proj_bias = nn.Parameter(self._etp_narrow(up_bias.contiguous(), 1).clone())

        full_down = experts.down_proj.data[start:end]
        self.down_proj = nn.Parameter(self._etp_narrow(full_down, 1).clone())

        if getattr(experts, "down_proj_bias", None) is not None and tp_rank == 0:
            self.down_proj_bias = nn.Parameter(experts.down_proj_bias.data[start:end].clone())

    def _glu_combine_name(self) -> str:
        """Never reaches the base GLU seam; every path calls its latched combine, eager under ``HALO_FUSED_GLU=0``."""
        return self._gptoss_glu.name if fused_glu_enabled() else "eager"

    def _init_summary_extras(self, original_layer: nn.Module) -> tuple[str, ...]:
        fused = ("expert_ffn=fused",) if self._fused_expert_ffn else ()
        return (*super()._init_summary_extras(original_layer), *fused)

    def _gate_weights_at(self, router_logits: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        """``GptOssTopKRouter`` weights at ``indices``: the softmax over the selected logits."""
        return F.softmax(router_logits.float().gather(-1, indices), dim=-1)

    def _route_with_bias(self, router_input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Balanced routing through the adopted native ``router.bias``, entering via ``F.linear`` as at serving, so
        selection is the native top-k over bias-inclusive logits."""
        # The adopted bias integrates sign-steps in fp32 but F.linear rejects a mixed-dtype bias, and under
        # ep1+fsdp_shard_ep1_experts the router computes in bf16, so cast at the read. ``None``-safe for a
        # transient-fallback route on a bias-less router.
        bias = self.router.bias
        logits = F.linear(router_input, self.router.weight, bias if bias is None else bias.to(router_input.dtype))
        experts, weights = self._biased_route(logits)
        return logits, weights, experts.long()

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        B, S, H = hidden_states.shape
        input_dtype = hidden_states.dtype
        flat = hidden_states.view(-1, H)

        bias = getattr(self, BALANCING_BIASES_ATTR, None)
        # Entering a disabled autocast with autocast already off changes nothing and costs a context per layer.
        with torch.amp.autocast("cuda", enabled=False) if torch.is_autocast_enabled("cuda") else nullcontext():
            router_input = self._router_input(flat)
            if bias is not None:
                logits, weights, experts = self._route_with_bias(router_input)
            else:
                router_out = self.router(router_input)
                if not (isinstance(router_out, tuple) and len(router_out) == 3):
                    raise RuntimeError(
                        f"GptOss router returned {type(router_out)} (expected a 3-tuple of "
                        f"logits/scores/indices) — transformers changed the router contract; "
                        f"update EPGptOssMoELayer."
                    )
                logits, weights, experts = router_out
                experts, weights = self._replay_router_choice(logits, experts.long(), weights.float())

        result = self._dispatch_compute_combine(flat, experts, weights, input_dtype)
        return result.view(B, S, H), logits.to(input_dtype)

    def _expert_forward(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        """One local expert from this rank's layout: ETP keeps gate/up de-interleaved, every other mode interleaved."""
        if self.expert_tp_size > 1:
            gated = self._gptoss_glu(
                self._proj_with_bias(idx, x, "gate_proj"), self._proj_with_bias(idx, x, "up_proj")
            )
        else:
            gated = self._gptoss_glu(*split_interleaved_gate_up(self._proj_with_bias(idx, x, "gate_up_proj")))
        return self._proj_with_bias(idx, gated, "down_proj")

    def _proj_with_bias(self, idx: int, x: torch.Tensor, weight_attr: str) -> torch.Tensor:
        out = self._expert_proj_single(idx, x, weight_attr)
        bias = getattr(self, f"{weight_attr}_bias", None)
        return out if bias is None else out + bias[idx]

    def _deinterleaved_gate_up_attrs(self) -> tuple[str, str]:
        return ("gate_proj_gmm", "up_proj_gmm") if hasattr(self, "gate_proj_gmm") else ("gate_proj", "up_proj")

    def _grouped_expert_ffn(
        self,
        sorted_tokens: torch.Tensor,
        offs: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Grouped GEMMs, each plus its expert bias, around the clamped SwiGLU. On the interleaved layout a bf16 receive
        runs the fused expert FFN; another splits the gate/up GEMM's output into contiguous halves, since a stride-2 view
        of a grouped_mm output gives NaN gradients."""
        if self._runs_fused_expert_ffn(output_dtype):
            weights = (getattr(self, name).to(output_dtype) for name in _FUSED_FFN_PARAMS)
            glu = self._gptoss_glu
            return fused_expert_ffn(
                sorted_tokens.to(output_dtype), *weights, offs, sorted_expert_ids, alpha=glu.alpha, limit=glu.limit
            )
        if self._fused_expert_ffn:
            gate_up = self._grouped_proj_with_bias(
                sorted_tokens, "gate_up_proj", offs, output_dtype, sorted_expert_ids
            )
            gate, up = (half.contiguous() for half in split_interleaved_gate_up(gate_up))
        else:
            gate_attr, up_attr = self._deinterleaved_gate_up_attrs()
            gate = self._grouped_proj_with_bias(sorted_tokens, gate_attr, offs, output_dtype, sorted_expert_ids)
            up = self._grouped_proj_with_bias(sorted_tokens, up_attr, offs, output_dtype, sorted_expert_ids)
        gated = self._gptoss_glu(gate, up)
        return self._grouped_proj_with_bias(gated.to(output_dtype), "down_proj", offs, output_dtype, sorted_expert_ids)

    def _runs_fused_expert_ffn(self, output_dtype: torch.dtype) -> bool:
        return self._fused_expert_ffn and output_dtype == torch.bfloat16

    def _expert_ffn_autocasts(self, output_dtype: torch.dtype) -> bool:
        """The fused expert FFN runs no op autocast casts: QuACK's GEMMs launch outside the dispatcher."""
        return not self._runs_fused_expert_ffn(output_dtype)

    def _receive_rows(self, receive: int, output_dtype: torch.dtype) -> int:
        """The fused expert FFN's, which pads a small receive so QuACK's host launch plans repeat."""
        return resolve_fused_expert_ffn_rows(receive) if self._runs_fused_expert_ffn(output_dtype) else receive

    def _grouped_proj_with_bias(
        self, x: torch.Tensor, weight_attr: str, offs: torch.Tensor, out_dtype: torch.dtype, eids: torch.Tensor
    ) -> torch.Tensor:
        out = self._expert_proj(x, weight_attr, offs, out_dtype)
        bias = getattr(self, f"{weight_attr}_bias", None)
        # MoEExpertBiasGather's backward is an atomic-free GEMM: index_add's value, no bf16 atomic.
        return out if bias is None else out + MoEExpertBiasGather.apply(bias, eids)

    def _warm_expert_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        """Every path runs the same Triton kernel and differs only in how the halves reach it: grouped-GEMM and ETP
        store them contiguous, the per-expert loop splits one interleaved output."""
        if self._use_grouped_mm or self.expert_tp_size > 1:
            gate, up = (half.contiguous() for half in gate_up.chunk(2, dim=-1))
        else:
            gate, up = split_interleaved_gate_up(gate_up)
        return self._gptoss_glu(gate, up)
