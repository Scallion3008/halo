"""Expert compute for EP MoE layers: GLU combine, per-expert loop and grouped-GEMM paths, weights, kernel warm-up."""

from __future__ import annotations

import logging
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.activations import ACT2FN

from halo.distributed.expert_parallel.config import EPConfig
from halo.kernels.expert_gemm import expert_gemm
from halo.kernels.fused_glu import (
    GluCombine,
    fused_glu_enabled,
    glu_bwd_weighted,
    glu_forward,
    resolve_fused_glu_mul,
    warm_glu_bwd_weighted,
)
from halo.kernels.fused_relu2 import (
    relu2_bwd_weighted,
    relu2_forward,
    warm_relu2_bwd_weighted,
)
from halo.kernels.grouped_mm import (
    GROUPED_MM_SMALL_TILE_DIM,
    gather_dual_grouped_mm,
    gather_grouped_mm,
    materialize_grouped_mm_grad,
)
from halo.kernels.lowp.deepgemm import warm_fp8_wgrad
from halo.kernels.lowp.frozen_bank import FrozenExpertBank
from halo.kernels.lowp.spec import LowpSpec
from halo.kernels.moe_permute import (
    MoEGatherPermute,
    MoEWeightedUnpermute,
    gather_reduce_rows,
    gather_rows,
    warm_permute_kernels,
)
from halo.kernels.moe_route_sort import RECEIVE_COUNTS_DISAGREE, sort_routing_by_expert, warm_route_sort_kernels
from halo.models.gradient_checkpointing import active_recompute_scope
from halo.models.moe.expert_layout import ExpertLayoutKind
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Tokens the expert-kernel warmup runs. The kernels do not specialize on their row count
# (``do_not_specialize``), so one count compiles the binary every dispatch size runs.
_WARMUP_TOKENS = 16
# Minimum sorted-token buffer size (bytes) before trading a backward index_select for saving recv tokens instead.
_RECOMPUTE_SORTED_MIN_BYTES = 256 * 1024 * 1024


class _FusedGluDownUnpermute(torch.autograd.Function):
    """Fused ``GLU -> down_proj -> MoEWeightedUnpermute`` using the linear-adjoint identity in backward:
    ``<g_raw, h @ W_down> == <g_raw @ W_down.T, h>`` and ``dL/dW_down == (w * h).T @ g_raw``. Drops both
    ``expert_out`` and ``glu_out`` from saved activations while recomputing ``h`` in registers inside one Triton pass."""

    @staticmethod
    def forward(
        ctx,
        gate_or_gate_up: torch.Tensor,
        up_or_none: torch.Tensor | None,
        down_w: torch.Tensor,
        weights: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        offs: torch.Tensor,
        combine: GluCombine,
        out_padded_hidden: int | None = None,
        on_padded_buf: Callable[[torch.Tensor], None] | None = None,
    ) -> torch.Tensor:
        packed = up_or_none is None
        if gate_or_gate_up.stride(-1) != 1:
            gate_or_gate_up = gate_or_gate_up.contiguous()
        if up_or_none is not None and up_or_none.stride(-1) != 1:
            up_or_none = up_or_none.contiguous()
        if not weights.is_contiguous():
            weights = weights.contiguous()
        if not sorted_token_idx.is_contiguous():
            sorted_token_idx = sorted_token_idx.contiguous()
        if offs.dtype is not torch.int32:
            offs = offs.to(torch.int32)

        if packed:
            width = gate_or_gate_up.shape[-1] // 2
            gate, up = gate_or_gate_up[:, :width], gate_or_gate_up[:, width:]
        else:
            assert up_or_none is not None
            gate, up = gate_or_gate_up, up_or_none

        glu_out = glu_forward(gate, up, combine)
        expert_out = F.grouped_mm(glu_out, down_w, offs=offs)
        out = gather_reduce_rows(
            expert_out, inv_map, weights, out_padded_hidden=out_padded_hidden, on_padded_buf=on_padded_buf
        )

        needs_gate = ctx.needs_input_grad[0]
        needs_up = (not packed) and ctx.needs_input_grad[1]
        needs_glu = needs_gate or needs_up
        needs_down_w = ctx.needs_input_grad[2]
        needs_weights = ctx.needs_input_grad[3]
        needs_any = needs_glu or needs_down_w or needs_weights

        ctx.save_for_backward(
            gate_or_gate_up if needs_any else None,
            up_or_none if (not packed and needs_any) else None,
            down_w if (needs_glu or needs_weights) else None,
            weights if needs_any else None,
            sorted_token_idx,
            offs if needs_any else None,
        )
        ctx.combine = combine
        ctx.packed = packed
        ctx.down_w_shape, ctx.down_w_dtype = down_w.shape, down_w.dtype
        ctx.weights_dtype = weights.dtype
        ctx.gate_shape, ctx.gate_dtype = gate_or_gate_up.shape, gate_or_gate_up.dtype
        ctx.up_shape, ctx.up_dtype = (None, None) if packed else (up_or_none.shape, up_or_none.dtype)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate_or_gate_up, up_or_none, down_w, weights, sorted_token_idx, offs = ctx.saved_tensors
        needs_gate = ctx.needs_input_grad[0]
        needs_up = (not ctx.packed) and ctx.needs_input_grad[1]
        needs_glu = needs_gate or needs_up
        needs_down_w = ctx.needs_input_grad[2]
        needs_weights = ctx.needs_input_grad[3]

        n_sorted = sorted_token_idx.shape[0]
        extra_nones = (None,) * (len(ctx.needs_input_grad) - 4)
        if n_sorted == 0:
            grad_gate = (
                torch.empty(ctx.gate_shape, device=grad_out.device, dtype=ctx.gate_dtype) if needs_gate else None
            )
            grad_up = torch.empty(ctx.up_shape, device=grad_out.device, dtype=ctx.up_dtype) if needs_up else None
            grad_down_w = (
                torch.zeros(ctx.down_w_shape, device=grad_out.device, dtype=ctx.down_w_dtype) if needs_down_w else None
            )
            grad_weights = torch.empty(0, device=grad_out.device, dtype=ctx.weights_dtype) if needs_weights else None
            return (grad_gate, grad_up, grad_down_w, grad_weights, *extra_nones)

        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        g_raw = materialize_grouped_mm_grad(gather_rows(grad_out, sorted_token_idx))

        if ctx.packed:
            width = gate_or_gate_up.shape[-1] // 2
            gate, up = gate_or_gate_up[:, :width], gate_or_gate_up[:, width:]
        else:
            gate, up = gate_or_gate_up, up_or_none

        if not (needs_glu or needs_weights):
            grad_down_w = None
            if needs_down_w:
                h = glu_forward(gate, up, ctx.combine)
                h_weighted = h * weights.unsqueeze(-1).to(h.dtype)
                grad_down_w = F.grouped_mm(h_weighted.transpose(-2, -1), g_raw, offs=offs)
            return (None, None, grad_down_w, None, *extra_nones)

        u = F.grouped_mm(g_raw, down_w.transpose(-2, -1), offs=offs)

        grad_gate = None
        grad_up = None
        dgate = None
        dup = None
        if needs_glu:
            if ctx.packed:
                grad_gate = torch.empty_like(gate_or_gate_up)
                dgate, dup = grad_gate[:, :width], grad_gate[:, width:]
            else:
                dgate = torch.empty_like(gate)
                dup = torch.empty_like(up)
                grad_gate = dgate if needs_gate else None
                grad_up = dup if needs_up else None

        grad_weights, h_weighted = glu_bwd_weighted(
            gate,
            up,
            u,
            weights,
            dgate,
            dup,
            ctx.combine,
            write_glu_grad=needs_glu,
            weight_grad=needs_weights,
            needs_h_weighted=needs_down_w,
        )
        grad_down_w = F.grouped_mm(h_weighted.transpose(-2, -1), g_raw, offs=offs) if needs_down_w else None
        return (grad_gate, grad_up, grad_down_w, grad_weights, *extra_nones)


class _FusedRelu2DownUnpermute(torch.autograd.Function):
    """Fused gateless ``relu2 -> down_proj -> MoEWeightedUnpermute`` using the linear-adjoint identity in backward:
    ``<g_raw, h @ W_down> == <g_raw @ W_down.T, h>`` and ``dL/dW_down == (w * h).T @ g_raw``. Drops both
    ``expert_out`` and ``relu2_out`` from saved activations while recomputing ``h`` in registers in one Triton pass."""

    @staticmethod
    def forward(
        ctx,
        up_out: torch.Tensor,
        down_w: torch.Tensor,
        weights: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        offs: torch.Tensor,
        out_padded_hidden: int | None = None,
        on_padded_buf: Callable[[torch.Tensor], None] | None = None,
    ) -> torch.Tensor:
        if up_out.stride(-1) != 1:
            up_out = up_out.contiguous()
        if not weights.is_contiguous():
            weights = weights.contiguous()
        if not sorted_token_idx.is_contiguous():
            sorted_token_idx = sorted_token_idx.contiguous()
        if offs.dtype is not torch.int32:
            offs = offs.to(torch.int32)

        relu2_out = relu2_forward(up_out)
        expert_out = F.grouped_mm(relu2_out, down_w, offs=offs)
        out = gather_reduce_rows(
            expert_out, inv_map, weights, out_padded_hidden=out_padded_hidden, on_padded_buf=on_padded_buf
        )

        needs_up = ctx.needs_input_grad[0]
        needs_down_w = ctx.needs_input_grad[1]
        needs_weights = ctx.needs_input_grad[2]
        needs_any = needs_up or needs_down_w or needs_weights

        ctx.save_for_backward(
            up_out if needs_any else None,
            down_w if (needs_up or needs_weights) else None,
            weights if needs_any else None,
            sorted_token_idx,
            offs if needs_any else None,
        )
        ctx.down_w_shape, ctx.down_w_dtype = down_w.shape, down_w.dtype
        ctx.weights_dtype = weights.dtype
        ctx.up_shape, ctx.up_dtype = up_out.shape, up_out.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        up_out, down_w, weights, sorted_token_idx, offs = ctx.saved_tensors
        needs_up = ctx.needs_input_grad[0]
        needs_down_w = ctx.needs_input_grad[1]
        needs_weights = ctx.needs_input_grad[2]

        n_sorted = sorted_token_idx.shape[0]
        extra_nones = (None,) * (len(ctx.needs_input_grad) - 3)
        if n_sorted == 0:
            grad_up = torch.empty(ctx.up_shape, device=grad_out.device, dtype=ctx.up_dtype) if needs_up else None
            grad_down_w = (
                torch.zeros(ctx.down_w_shape, device=grad_out.device, dtype=ctx.down_w_dtype) if needs_down_w else None
            )
            grad_weights = torch.empty(0, device=grad_out.device, dtype=ctx.weights_dtype) if needs_weights else None
            return (grad_up, grad_down_w, grad_weights, *extra_nones)

        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        g_raw = materialize_grouped_mm_grad(gather_rows(grad_out, sorted_token_idx))

        if not (needs_up or needs_weights):
            grad_down_w = None
            if needs_down_w:
                h = relu2_forward(up_out)
                h_weighted = h * weights.unsqueeze(-1).to(h.dtype)
                grad_down_w = F.grouped_mm(h_weighted.transpose(-2, -1), g_raw, offs=offs)
            return (None, grad_down_w, None, *extra_nones)

        u = F.grouped_mm(g_raw, down_w.transpose(-2, -1), offs=offs)
        # ``u`` is a fresh backward-only buffer; overwriting it in place for ``dup`` drops one [n_sorted, mid] allocation.
        dup = (
            (
                u
                if (u.dtype == up_out.dtype and u.shape == up_out.shape and u.is_contiguous())
                else torch.empty_like(up_out)
            )
            if needs_up
            else None
        )

        grad_weights, h_weighted = relu2_bwd_weighted(
            up_out,
            u,
            weights,
            dup,
            write_up_grad=needs_up,
            weight_grad=needs_weights,
            needs_h_weighted=needs_down_w,
        )
        del u
        grad_down_w = F.grouped_mm(h_weighted.transpose(-2, -1), g_raw, offs=offs) if needs_down_w else None
        return (dup, grad_down_w, grad_weights, *extra_nones)


class EPExpertComputeMixin:
    """Expert compute, mixed into :class:`EPMoELayerBase`, whose construction builds the state annotated here."""

    ep_config: EPConfig
    ep_size: int
    experts_per_rank: int
    expert_start: int
    expert_end: int
    expert_tp_size: int
    expert_tp_rank: int
    fp32_experts: bool
    act_fn: Callable[[torch.Tensor], torch.Tensor]
    _use_grouped_mm: bool
    _expert_kernels_warmed: bool
    _lowp: LowpSpec | None
    _lowp_weight_cacheable: bool
    _expert_lora_attrs: frozenset[str]
    _expert_adapters_enabled: bool
    expert_lora_scaling: float
    expert_lora_dropout: nn.Module

    # Fused GLU-combine kernel, derived from the resolved activation by ``_resolve_activation``; None = eager.
    _fused_glu_mul: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None

    def set_lowp_compute(self, lowp: LowpSpec, *, weight_cacheable: bool) -> bool:
        """Set this layer's expert-compute precision from ``lowp``; return whether it applies, False on the
        per-expert loop, where the grouped kernels and their fake-quant never run."""
        self._lowp, self._lowp_weight_cacheable = lowp, weight_cacheable
        return self._use_grouped_mm

    def frozen_expert_banks(self) -> tuple[FrozenExpertBank, ...]:
        """The frozen quantized banks this layer computes its experts from: none where its experts are parameters."""
        return ()

    def _resolve_activation(self, source: nn.Module, *, original_layer: nn.Module) -> None:
        """Set ``act_fn`` from ``source``, else by name off ``original_layer`` or its config, and latch the fused combine
        that activation has. Naming none raises, since a default would train another non-linearity."""
        act_fn = getattr(source, "act_fn", None)
        if act_fn is None:
            hidden_act = getattr(original_layer, "hidden_act", None)
            if hidden_act is None:
                hidden_act = getattr(getattr(original_layer, "config", None), "hidden_act", None)
            if hidden_act is None:
                raise AttributeError(
                    f"{type(self).__name__}: neither {type(source).__name__}.act_fn nor a hidden_act on "
                    f"{type(original_layer).__name__} or its config names the expert activation."
                )
            act_fn = ACT2FN[hidden_act]
        self.act_fn = act_fn
        self._fused_glu_mul = resolve_fused_glu_mul(act_fn)

    def _init_fused_glu_params(self, experts: nn.Module, weights_already_sharded: bool = False):
        """Store this rank's fused-GLU experts in matmul convention ``[E, K, N]``: ``gate_up_proj`` + ``down_proj``, or
        gate and up apart under ETP, where sharding fused halves misaligns them, or on a ``SEPARATE_GLU`` family."""
        self._require_fused_experts(experts)
        start, end = self._local_expert_range(weights_already_sharded)
        gate_up = experts.gate_up_proj.data[start:end]  # [E, 2M, H], dim 1 = [gate(M) | up(M)]
        down = experts.down_proj.data[start:end]  # [E, H, M]
        if self.expert_tp_size > 1 or self.FAMILY.expert_layout.kind is ExpertLayoutKind.SEPARATE_GLU:
            self._store_separate_glu_params(*gate_up.chunk(2, dim=1), down)
        else:
            self.gate_up_proj = nn.Parameter(gate_up.transpose(1, 2).contiguous())
            self.down_proj = nn.Parameter(down.transpose(1, 2).contiguous())

    def _local_expert_range(self, weights_already_sharded: bool) -> tuple[int, int]:
        """This rank's ``[start, end)`` in the HF expert container: all of it once the lazy loader sliced it."""
        return (0, self.experts_per_rank) if weights_already_sharded else (self.expert_start, self.expert_end)

    @staticmethod
    def _require_fused_experts(experts: nn.Module) -> nn.Module:
        """Raise rather than register no expert weight and train an empty expert set."""
        missing = [name for name in ("gate_up_proj", "down_proj") if not hasattr(experts, name)]
        if missing:
            raise AttributeError(
                f"Expected fused-GLU experts carrying gate_up_proj and down_proj, but "
                f"{type(experts).__name__} carries no {missing} — the family renamed its expert "
                f"tensors upstream."
            )
        return experts

    def _store_separate_glu_params(self, gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor) -> None:
        """Store this rank's ``F.linear``-convention ``gate``/``up`` ``[E, M, H]`` and ``down`` ``[E, H, M]`` as
        matmul-convention ``gate_proj``/``up_proj``/``down_proj``, ETP-sharded."""
        self.gate_proj = nn.Parameter(self._etp_narrow(gate, 1).transpose(1, 2).contiguous())
        self.up_proj = nn.Parameter(self._etp_narrow(up, 1).transpose(1, 2).contiguous())
        self.down_proj = nn.Parameter(self._etp_narrow(down, 2).transpose(1, 2).contiguous())

    def _etp_narrow(self, tensor: torch.Tensor, dim: int) -> torch.Tensor:
        """A view of this ETP rank's contiguous slice of ``tensor`` along the expert-intermediate axis ``dim``."""
        shard = self._etp_shard_size(tensor.shape[dim])
        return tensor.narrow(dim, self.expert_tp_rank * shard, shard)

    def _etp_shard_size(self, intermediate: int) -> int:
        """Per-rank size of an ETP-sharded expert intermediate dim; raises when ``expert_tp_size`` does not
        divide it, which would drop the top units of every expert."""
        if intermediate % self.expert_tp_size != 0:
            raise ValueError(
                f"Expert TP requires the expert intermediate size ({intermediate}) to be divisible by "
                f"expert_tensor_parallel_size ({self.expert_tp_size}); got remainder "
                f"{intermediate % self.expert_tp_size}. Reduce expert_tensor_parallel_size."
            )
        return intermediate // self.expert_tp_size

    def _upcast_experts_to_fp32(self) -> None:
        """Upcast the expert weights and adapters under ``fp32_experts``, keeping each ``requires_grad`` (the
        LoRA-frozen base stays frozen); skipped where FSDP2 manages the experts and casts them to bf16."""
        if not self.fp32_experts:
            return
        if self.ep_config.experts_fsdp_managed:
            logger.warning(
                f"{type(self).__name__}: fp32_experts has NO effect with fsdp_shard_ep1_experts at "
                f"ep_group_size==1 — FSDP2 manages the replicated experts and its bf16 param_dtype "
                f"policy casts them for compute, so the upcast would only mix fp32 experts into a bf16 "
                f"fully_shard group. Skipping; for fp32 master weights set fp32_non_ep_params: true "
                f"AND fsdp_shard_ep1_experts: false (the managed-experts combination is refused at "
                f"config time)."
            )
            return
        for name, param in self.expert_named_params():
            setattr(self, name, nn.Parameter(param.data.float(), requires_grad=param.requires_grad))
        if is_global_main_process():
            logger.info(f"{type(self).__name__}: FP32 experts (compute stays BF16)")

    def _warm_expert_kernels(self, device: torch.device, dtype: torch.dtype, hidden: int, top_k: int) -> None:
        """Launch this layer's expert kernels, forward and backward, before its first dispatch: a kernel's first launch
        compiles (Triton) and loads (CUDA lazy loading) it, and inside the span either stalls every peer in DeepEP's
        barrier. The grouped path warms at every ``ep_size``: its GEMM tile and ``index_select`` kernel follow the
        receive, and a rank first needing one later still holds up the expert-TP reduce or FSDP's next collective."""
        grouped, dispatched = self._use_grouped_mm, self.ep_size > 1
        if self._expert_kernels_warmed or not (grouped or dispatched):
            return
        self._expert_kernels_warmed = True
        width = 2 * self._expert_intermediate_width()
        # Zeros, not a draw: the recompute restores the RNG to region entry and this latched warmup does not
        # rerun, so a draw would shift expert-LoRA dropout's sample. Grad on and inference mode off, since a
        # first forward under either still has to compile the backward kernels.
        with torch.inference_mode(False):
            # Identity saved-tensor hooks: under a non-reentrant checkpoint the backward below would unpack a
            # packed tensor, run the recompute mid-forward and replay a dispatch the original pass has not made.
            with torch.enable_grad(), torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
                if grouped:
                    self._warm_expert_gemm(device, dtype, hidden)
                    warm_route_sort_kernels(top_k, self.experts_per_rank, device)
                    padded, _ = self._wire_pad_target()
                    if padded is not None:
                        warm_permute_kernels(_WARMUP_TOKENS, hidden, top_k, device, dtype, padded)
                    else:
                        warm_permute_kernels(_WARMUP_TOKENS, hidden, top_k, device, dtype)
                    self._warm_fused_down_unpermute(device, dtype)
                if dispatched:
                    gate_up = torch.zeros((_WARMUP_TOKENS, width), device=device, dtype=dtype, requires_grad=True)
                    torch.autograd.grad(self._warm_expert_activation(gate_up).sum(), gate_up)
            if dispatched:
                with torch.no_grad():
                    self._warm_expert_activation(torch.zeros((_WARMUP_TOKENS, width), device=device, dtype=dtype))

    def _expert_intermediate_width(self) -> int:
        """This rank's expert FFN width ``M``: ``down_proj`` is ``[E, M, H]`` on every layout, ETP included."""
        return self.down_proj.shape[1]

    def _warm_expert_gemm(self, device: torch.device, dtype: torch.dtype, hidden: int) -> None:
        """Run :meth:`_grouped_expert_ffn`, forward and backward, over zero tokens at one row per local expert and at
        one past :data:`GROUPED_MM_SMALL_TILE_DIM`: torch's bf16 grouped GEMM picks its tile by mean rows per group,
        which change with every receive. The backward also covers the expert-bias gather, whose one-hot GEMM cuBLAS
        picks by receive length. The RNG is restored, since expert-LoRA dropout draws; adapters run even if the first
        forward has them off, as training does. Under the native fp8 backward each trainable bank's weight gradient
        also has a kernel for long groups, which these few rows per expert never reach."""
        experts, adapters_enabled = self.experts_per_rank, self._expert_adapters_enabled
        self._expert_adapters_enabled = True
        try:
            trainable = [param for _, param in self.expert_named_params() if param.requires_grad]
            with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                for rows_per_expert in (1, GROUPED_MM_SMALL_TILE_DIM + 1):
                    rows = experts * rows_per_expert
                    tokens = torch.zeros((rows, hidden), device=device, dtype=dtype, requires_grad=True)
                    offs = torch.arange(1, experts + 1, device=device, dtype=torch.int32) * rows_per_expert
                    expert_ids = torch.arange(rows, device=device) // rows_per_expert
                    with torch.amp.autocast("cuda", dtype=dtype):
                        out = self._grouped_expert_ffn(tokens, offs, expert_ids, dtype)
                    torch.autograd.grad(out.sum(), [tokens, *trainable], allow_unused=True)
            if self._lowp is not None and self._lowp.native and self._lowp.backward_precision == "fp8":
                for _, bank in self._base_expert_named_params():
                    if bank.ndim == 3 and bank.requires_grad:  # [E, K, N]; a bias has no GEMM of its own
                        warm_fp8_wgrad(*bank.shape, dtype, device)
        finally:
            self._expert_adapters_enabled = adapters_enabled

    def _warm_expert_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        """The expert activation over a synthetic ``[T, 2M]``, in the operand layout the compute path hands
        it: Triton specializes a launch on its row strides."""
        if self._stores_fused_glu:
            return self._glu_combine_packed(gate_up)
        gate, up = gate_up.chunk(2, dim=-1)
        return self._glu_combine(gate.contiguous(), up.contiguous())

    def _compute_experts(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
    ) -> torch.Tensor:
        """Grouped GEMM when enabled and non-empty, else the per-expert loop. ``experts``/``weights`` are
        ``[T, top_k]`` local ids and gate weights; ``recv_counts`` counts per local expert, None at ``ep_size`` 1."""
        if self._use_grouped_mm and tokens.shape[0] > 0:
            return self._compute_experts_grouped(tokens, experts, weights, output_dtype, recv_counts=recv_counts)
        return self._compute_experts_loop(tokens, experts, weights, output_dtype, recv_counts=recv_counts)

    def _has_standard_grouped_projections(self) -> bool:
        return (
            (self._lowp is None or not self._lowp.enabled)
            and type(self)._grouped_expert_ffn is EPExpertComputeMixin._grouped_expert_ffn
            and type(self)._expert_base_proj is EPExpertComputeMixin._expert_base_proj
        )

    def _supports_fused_glu_down_unpermute(self, device: torch.device) -> bool:
        """Whether this layer's architecture and precision run the fused linear-adjoint ``GLU + down_proj + unpermute``
        backward (independent of per-projection LoRA toggles so warm-up compiles it ahead of dispatch)."""
        return (
            device.type == "cuda"
            and fused_glu_enabled()
            and isinstance(self._fused_glu_mul, GluCombine)
            and self._has_standard_grouped_projections()
            and type(self)._glu_ffn is EPExpertComputeMixin._glu_ffn
        )

    def _supports_fused_down_unpermute(self, device: torch.device) -> bool:
        """Whether this layer runs a fused linear-adjoint ``activation + down_proj + unpermute`` backward."""
        return self._supports_fused_glu_down_unpermute(device)

    def _warm_fused_down_unpermute(self, device: torch.device, dtype: torch.dtype) -> None:
        if self._supports_fused_glu_down_unpermute(device):
            assert isinstance(self._fused_glu_mul, GluCombine)
            warm_glu_bwd_weighted(
                _WARMUP_TOKENS,
                self._expert_intermediate_width(),
                self._fused_glu_mul,
                packed=self._stores_fused_glu,
                device=device,
                dtype=dtype,
            )

    def _warm_fused_relu2_down_unpermute(self, device: torch.device, dtype: torch.dtype) -> None:
        warm_relu2_bwd_weighted(_WARMUP_TOKENS, self._expert_intermediate_width(), device=device, dtype=dtype)

    def _can_fuse_down_unpermute(self, tokens: torch.Tensor) -> bool:
        return self._supports_fused_down_unpermute(tokens.device) and not (
            self._expert_adapters_enabled and "down_proj" in self._expert_lora_attrs
        )

    def _wire_pad_target(self) -> tuple[int | None, Callable[[torch.Tensor], None] | None]:
        """``(padded_hidden, record_fn)`` when this layer's DeepEP backend pads the wire, else ``(None, None)``."""
        backend = getattr(getattr(self, "dispatcher", None), "backend", None)
        padded = getattr(backend, "padded_hidden", None)
        if padded is None:
            return None, None
        return padded, backend.record_zero_padded

    def _combine_pad_target(self) -> tuple[int | None, Callable[[torch.Tensor], None] | None]:
        """Skip pre-padding forward combine outputs during GC recompute, where ``ReplayCombineFunction`` never runs
        DeepEP combine."""
        scope = active_recompute_scope()
        if scope is not None and scope.is_recompute:
            return None, None
        return self._wire_pad_target()

    @staticmethod
    def _should_recompute_sorted_tokens(tokens: torch.Tensor, n_sorted: int, needs_weight_grad: bool) -> bool:
        """Trade one backward ``gather_rows`` for saving ``[recv_N, H]`` instead of ``[n_sorted, H]`` when
        ``sorted_tokens`` is both large and expanded over ``tokens`` (above ~1.05x, matching wire-pad break-even)."""
        if not (needs_weight_grad and torch.is_grad_enabled()):
            return False
        if tokens.shape[0] * 20 >= n_sorted * 19:
            return False
        return n_sorted * tokens.shape[-1] * tokens.element_size() >= _RECOMPUTE_SORTED_MIN_BYTES

    def _compute_experts_grouped(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
    ) -> torch.Tensor:
        """Sort -> :meth:`_grouped_expert_ffn` under autocast -> weighted unpermute. ``F.grouped_mm`` does not autocast,
        so the FFN casts its weights to ``output_dtype``."""
        if self._can_fuse_down_unpermute(tokens):
            return self._compute_experts_grouped_fused(tokens, experts, weights, output_dtype, recv_counts=recv_counts)

        sorted_tokens, offs, sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map = (
            self._sort_tokens_for_grouped_mm(tokens, experts, weights, recv_counts=recv_counts)
        )

        with torch.amp.autocast("cuda", dtype=output_dtype):
            expert_out = self._grouped_expert_ffn(sorted_tokens, offs, sorted_expert_ids, output_dtype)

        fwd_pad, fwd_record = self._combine_pad_target()
        if fwd_pad is not None:
            return MoEWeightedUnpermute.apply(
                expert_out.to(output_dtype).contiguous(),
                sorted_weights.to(output_dtype),
                sorted_token_idx,
                inv_map,
                fwd_pad,
                fwd_record,
            )
        return MoEWeightedUnpermute.apply(
            expert_out.to(output_dtype).contiguous(), sorted_weights.to(output_dtype), sorted_token_idx, inv_map
        )

    def _compute_experts_grouped_fused(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
    ) -> torch.Tensor:
        """Grouped-GEMM path with conditional ``sorted_tokens`` recompute and fused linear-adjoint
        ``GLU + down_proj + weighted unpermute``."""
        counts = self._require_recv_counts(recv_counts) if self.ep_size > 1 else None
        sorted_token_idx, sorted_weights, _, offs, inv_map = sort_routing_by_expert(
            experts, weights, self.experts_per_rank, counts
        )
        n_sorted = sorted_token_idx.shape[0]
        x_tokens = tokens if tokens.dtype is output_dtype else tokens.to(output_dtype)
        pad_target = self._wire_pad_target()
        bwd_pad, bwd_record = pad_target if x_tokens is tokens else (None, None)
        scope = active_recompute_scope()
        fwd_pad, fwd_record = (None, None) if (scope is not None and scope.is_recompute) else pad_target

        if self._stores_fused_glu:
            can_recompute = not (
                self._expert_adapters_enabled and "gate_up_proj" in self._expert_lora_attrs
            ) and self._should_recompute_sorted_tokens(x_tokens, n_sorted, self.gate_up_proj.requires_grad)
            if can_recompute:
                gate_up_w = self.gate_up_proj
                gate_up = gather_grouped_mm(
                    x_tokens,
                    gate_up_w if gate_up_w.dtype is output_dtype else gate_up_w.to(output_dtype),
                    sorted_token_idx,
                    inv_map,
                    offs=offs,
                    out_padded_hidden=bwd_pad,
                    on_padded_buf=bwd_record,
                )
            else:
                sorted_tokens = (
                    MoEGatherPermute.apply(x_tokens, sorted_token_idx, inv_map, bwd_pad, bwd_record)
                    if bwd_pad is not None
                    else MoEGatherPermute.apply(x_tokens, sorted_token_idx, inv_map)
                )
                gate_up = self._expert_proj(sorted_tokens, "gate_up_proj", offs, output_dtype)
            gate_arg, up_arg = gate_up, None
        else:
            can_recompute = not (
                self._expert_adapters_enabled
                and ("gate_proj" in self._expert_lora_attrs or "up_proj" in self._expert_lora_attrs)
            ) and self._should_recompute_sorted_tokens(
                x_tokens, n_sorted, self.gate_proj.requires_grad or self.up_proj.requires_grad
            )
            if can_recompute:
                gate_w, up_w = self.gate_proj, self.up_proj
                gate_arg, up_arg = gather_dual_grouped_mm(
                    x_tokens,
                    gate_w if gate_w.dtype is output_dtype else gate_w.to(output_dtype),
                    up_w if up_w.dtype is output_dtype else up_w.to(output_dtype),
                    sorted_token_idx,
                    inv_map,
                    offs=offs,
                    out_padded_hidden=bwd_pad,
                    on_padded_buf=bwd_record,
                )
            else:
                sorted_tokens = (
                    MoEGatherPermute.apply(x_tokens, sorted_token_idx, inv_map, bwd_pad, bwd_record)
                    if bwd_pad is not None
                    else MoEGatherPermute.apply(x_tokens, sorted_token_idx, inv_map)
                )
                gate_arg = self._expert_proj(sorted_tokens, "gate_proj", offs, output_dtype)
                up_arg = self._expert_proj(sorted_tokens, "up_proj", offs, output_dtype)

        down_w = self.down_proj
        return _FusedGluDownUnpermute.apply(
            gate_arg,
            up_arg,
            down_w if down_w.dtype is output_dtype else down_w.to(output_dtype),
            sorted_weights if sorted_weights.dtype is output_dtype else sorted_weights.to(output_dtype),
            sorted_token_idx,
            inv_map,
            offs,
            self._fused_glu_mul,
            fwd_pad,
            fwd_record,
        )

    def _compute_experts_grouped_fused_relu2(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
    ) -> torch.Tensor:
        """Grouped-GEMM path for gateless ``relu2`` experts with conditional ``sorted_tokens`` recompute and fused
        linear-adjoint ``relu2 + down_proj + weighted unpermute``."""
        counts = self._require_recv_counts(recv_counts) if self.ep_size > 1 else None
        sorted_token_idx, sorted_weights, _, offs, inv_map = sort_routing_by_expert(
            experts, weights, self.experts_per_rank, counts
        )
        n_sorted = sorted_token_idx.shape[0]
        x_tokens = tokens if tokens.dtype is output_dtype else tokens.to(output_dtype)
        pad_target = self._wire_pad_target()
        bwd_pad, bwd_record = pad_target if x_tokens is tokens else (None, None)
        scope = active_recompute_scope()
        fwd_pad, fwd_record = (None, None) if (scope is not None and scope.is_recompute) else pad_target

        can_recompute = not (
            self._expert_adapters_enabled and "up_proj" in self._expert_lora_attrs
        ) and self._should_recompute_sorted_tokens(x_tokens, n_sorted, self.up_proj.requires_grad)
        if can_recompute:
            up_w = self.up_proj
            up_out = gather_grouped_mm(
                x_tokens,
                up_w if up_w.dtype is output_dtype else up_w.to(output_dtype),
                sorted_token_idx,
                inv_map,
                offs=offs,
                out_padded_hidden=bwd_pad,
                on_padded_buf=bwd_record,
            )
        else:
            sorted_tokens = (
                MoEGatherPermute.apply(x_tokens, sorted_token_idx, inv_map, bwd_pad, bwd_record)
                if bwd_pad is not None
                else MoEGatherPermute.apply(x_tokens, sorted_token_idx, inv_map)
            )
            up_out = self._expert_proj(sorted_tokens, "up_proj", offs, output_dtype)

        down_w = self.down_proj
        return _FusedRelu2DownUnpermute.apply(
            up_out,
            down_w if down_w.dtype is output_dtype else down_w.to(output_dtype),
            sorted_weights if sorted_weights.dtype is output_dtype else sorted_weights.to(output_dtype),
            sorted_token_idx,
            inv_map,
            offs,
            fwd_pad,
            fwd_record,
        )

    def _grouped_expert_ffn(
        self,
        sorted_tokens: torch.Tensor,
        offs: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        """The expert FFN over tokens sorted by expert; ``offs`` are their int32 group ends."""
        return self._glu_ffn(sorted_tokens, lambda x, attr: self._expert_proj(x, attr, offs, output_dtype))

    def _require_recv_counts(self, recv_counts: tuple[int, ...] | None) -> tuple[int, ...]:
        """``recv_counts`` when it holds one count per local expert; at ``ep_size > 1`` it sizes the index reads."""
        if recv_counts is None or len(recv_counts) != self.experts_per_rank:
            raise RuntimeError(
                f"{type(self).__name__}: the expert compute at ep_size={self.ep_size} needs the dispatch's "
                f"per-local-expert receive counts ({self.experts_per_rank} of them), got {recv_counts!r}."
            )
        return recv_counts

    def _sort_tokens_for_grouped_mm(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        *,
        recv_counts: tuple[int, ...] | None,
    ):
        """``(sorted_tokens, offs, sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map)`` over the valid local
        assignments; DeepEP's -1 padding is dropped (it would misalign the groups). At ``ep_size > 1`` the host-side
        counts size the sort, so it reads nothing back from the device."""
        counts = self._require_recv_counts(recv_counts) if self.ep_size > 1 else None
        sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map = sort_routing_by_expert(
            experts, weights, self.experts_per_rank, counts
        )
        # Atomic-free in both directions: the bf16 ``index_add_`` of the default gather backward and the
        # scatter-back is a CAS-loop atomic, ~1.5 ms per call on the gpt-oss-20b ep8 shape.
        # Unbound call so test stubs passed to ``EPMoELayerBase._sort_tokens_for_grouped_mm`` work.
        bwd_pad, bwd_record = EPExpertComputeMixin._wire_pad_target(self)
        sorted_tokens = (
            MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map, bwd_pad, bwd_record)
            if bwd_pad is not None
            else MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map)
        )
        return sorted_tokens, offs, sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map

    def _expert_proj(
        self, x: torch.Tensor, weight_attr: str, offs: torch.Tensor, out_dtype: torch.dtype
    ) -> torch.Tensor:
        """Grouped-GEMM expert projection ``x @ W[weight_attr]``, plus the LoRA delta where it is adapted."""
        out = self._expert_base_proj(x, weight_attr, offs, out_dtype)
        if self._expert_adapters_enabled and weight_attr in self._expert_lora_attrs:
            # Adapters stay bf16 under lowp: block-scaling along rank r is unrepresentable (r < block size).
            lora_a = getattr(self, f"{weight_attr}_lora_A").to(out_dtype)
            lora_b = getattr(self, f"{weight_attr}_lora_B").to(out_dtype)
            hidden = self._grouped_mm(self.expert_lora_dropout(x), lora_a, offs=offs, lowp=False)
            out = out + self.expert_lora_scaling * self._grouped_mm(hidden, lora_b, offs=offs, lowp=False)
        return out

    def _expert_base_proj(
        self, x: torch.Tensor, weight_attr: str, offs: torch.Tensor, out_dtype: torch.dtype
    ) -> torch.Tensor:
        """``x @ W[weight_attr]`` over the base weight alone; a layer whose base is no parameter overrides it."""
        weight = getattr(self, weight_attr)
        return self._grouped_mm(x, weight if weight.dtype is out_dtype else weight.to(out_dtype), offs=offs)

    def _grouped_mm(
        self,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        *,
        offs: torch.Tensor | None = None,
        lowp: bool = True,
    ) -> torch.Tensor:
        """Grouped GEMM at this layer's quantization format; ``lowp=False`` keeps bf16 (the LoRA adapters).
        Expert biases go through ``MoEExpertBiasGather``, never a fused bias."""
        return expert_gemm(
            mat_a,
            mat_b,
            offs=offs,
            lowp=self._lowp if lowp else None,
            weight_cacheable=self._lowp_weight_cacheable,
        )

    def _compute_experts_loop(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
    ) -> torch.Tensor:
        """The per-expert loop: :meth:`_expert_forward` per expert, outputs weighted and accumulated."""
        if tokens.shape[0] == 0:
            return torch.zeros((0, tokens.shape[-1]), device=tokens.device, dtype=output_dtype)

        counts = self._require_recv_counts(recv_counts) if self.ep_size > 1 else None
        output = torch.zeros(tokens.shape, device=tokens.device, dtype=output_dtype)

        with torch.amp.autocast("cuda", dtype=output_dtype, enabled=self.fp32_experts):
            for local_idx in range(self.experts_per_rank):
                slots = (experts == local_idx).t()
                if counts is None:
                    top_k_pos, token_idx = torch.where(slots)
                else:
                    # Sized off the host count, where torch.where would read the size back per expert. A
                    # wrong count would drop slots or pad with -1, which indexes the last row.
                    torch._assert_async(slots.sum() == counts[local_idx], RECEIVE_COUNTS_DISAGREE)
                    top_k_pos, token_idx = torch.nonzero_static(slots, size=counts[local_idx]).unbind(1)
                if token_idx.numel() == 0:
                    continue
                expert_weights = weights[token_idx, top_k_pos]
                out = self._expert_forward(local_idx, tokens.index_select(0, token_idx))
                expert_output = out.to(output_dtype) * expert_weights.unsqueeze(-1).to(output_dtype)
                output.index_add_(0, token_idx, expert_output)

        return output

    def _expert_forward(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        return self._glu_ffn(x, lambda t, attr: self._expert_proj_single(idx, t, attr))

    @property
    def _stores_fused_glu(self) -> bool:
        """Whether the GLU halves are stored fused as ``gate_up_proj``, not apart (Qwen3, Bailing, any ETP run)."""
        return hasattr(self, "gate_up_proj")

    def _glu_ffn(self, x: torch.Tensor, proj: Callable[[torch.Tensor, str], torch.Tensor]) -> torch.Tensor:
        """The GLU FFN through ``proj(x, weight_attr)`` on either stored layout, for the loop and grouped paths."""
        if self._stores_fused_glu:
            return proj(self._glu_combine_packed(proj(x, "gate_up_proj")), "down_proj")
        return proj(self._glu_combine(proj(x, "gate_proj"), proj(x, "up_proj")), "down_proj")

    def _expert_proj_single(self, idx: int, x: torch.Tensor, weight_attr: str) -> torch.Tensor:
        out = self._expert_base_proj_single(idx, x, weight_attr)
        if self._expert_adapters_enabled and weight_attr in self._expert_lora_attrs:
            lora_a = getattr(self, f"{weight_attr}_lora_A")[idx]
            lora_b = getattr(self, f"{weight_attr}_lora_B")[idx]
            out = out + self.expert_lora_scaling * (self.expert_lora_dropout(x) @ lora_a @ lora_b)
        return out

    def _expert_base_proj_single(self, idx: int, x: torch.Tensor, weight_attr: str) -> torch.Tensor:
        """One expert's ``x @ W[weight_attr][idx]`` over the base weight alone (the per-expert loop)."""
        return x @ getattr(self, weight_attr)[idx]

    def _glu_combine(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        """``act_fn(gate) * up`` through the latched fused kernel where one exists; a family with its own combine
        latches it in ``_fused_glu_mul``."""
        if self._fused_glu_mul is not None:
            return self._fused_glu_mul(gate, up)
        return self.act_fn(gate) * up

    def _glu_combine_packed(self, gate_up: torch.Tensor) -> torch.Tensor:
        """:meth:`_glu_combine` over a fused ``[gate | up]`` output, in place for a :class:`GluCombine` latch."""
        if isinstance(self._fused_glu_mul, GluCombine):
            return self._fused_glu_mul.packed(gate_up)
        gate, up = gate_up.chunk(2, dim=-1)
        return self._glu_combine(gate, up)

    def _glu_combine_name(self) -> str:
        """The combine this layer runs, read off the latch; ``eager`` under ``HALO_FUSED_GLU=0``."""
        combine = self._fused_glu_mul
        if combine is None or not fused_glu_enabled():
            return "eager"
        if isinstance(combine, GluCombine):
            return combine.name
        combine = getattr(combine, "func", combine)
        return getattr(combine, "__name__", type(combine).__name__)
