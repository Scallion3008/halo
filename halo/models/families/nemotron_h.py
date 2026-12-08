"""Toolkit patches for upstream Nemotron-H and its Radio vision tower: the Mamba scan rewritten per group and per
document, and the two values no serving engine reads the way upstream's trainer does. Idempotent; a moved upstream
signature fails loud. The composite's head accessors, which change no forward, are set at import."""

import functools
import logging
from types import ModuleType
from typing import NamedTuple

import peft.tuners.tuners_utils as peft_tuners_utils
import torch
import torch.nn.functional as F
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
import transformers.models.nemotron_h_omni.modeling_nemotron_h_omni as omni_modeling
import transformers.models.radio.modeling_radio as radio_modeling
from torch import nn
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.causal_conv1d_bwd import (
    causal_conv1d_bwd_w4_silu,
    causal_conv1d_fn_triton_bwd,
    causal_conv1d_fwd_w4_silu,
    copy_last_dim_slice,
    has_causal_conv1d_cuda,
    supports_triton_causal_conv1d_bwd,
)
from halo.kernels.grouped_rms_norm_gated import (
    grouped_rms_norm_gated,
    grouped_rms_norm_gated_bwd,
    grouped_rms_norm_gated_fwd,
    supports_grouped_rms_norm_gated_spec,
)
from halo.kernels.mamba2_ssd import mamba2_ssd_bwd, mamba2_ssd_chunk_scan, mamba2_ssd_fwd, supports_mamba2_ssd_kernel
from halo.models.attention.tensor_memo import TensorMemo
from halo.models.gradient_checkpointing import in_memory_probe, patch_layer_forward
from halo.models.row_documents import row_documents
from halo.models.upstream.conversion_overrides import NEMOTRON_H_COMPOSITE_CLASS
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Documents share a scan while the padded batch they make costs at most this over their tokens. A short document's cost
# is mostly the scan's own, so a row of them gains from sharing, and a skewed row pays the longest for every member.
_MAX_PADDED_AREA = 1.25


class _RowLayout(NamedTuple):
    """Every document in row-major order: each row's lengths, and the documents sharing a padded batch, longest
    first."""

    lengths_per_row: tuple[tuple[int, ...], ...]
    batches: tuple[tuple[int, ...], ...]


def _padded_batches(lengths: list[int]) -> tuple[tuple[int, ...], ...]:
    batches: list[list[int]] = []
    tokens = 0
    for index in sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True):
        if batches and lengths[batches[-1][0]] * (len(batches[-1]) + 1) <= _MAX_PADDED_AREA * (
            tokens + lengths[index]
        ):
            batches[-1].append(index)
            tokens += lengths[index]
        else:
            batches.append([index])
            tokens = lengths[index]
    return tuple(tuple(batch) for batch in batches)


def _resolve_row_layout(seq_idx: torch.Tensor) -> _RowLayout:
    batch, length = seq_idx.shape
    per_row: list[list[int]] = [[] for _ in range(batch)]
    for document in row_documents(seq_idx, None, batch, length, seq_idx.device):
        per_row[document.row].append(document.stop - document.start)
    return _RowLayout(
        tuple(tuple(lengths) for lengths in per_row),
        _padded_batches([length for lengths in per_row for length in lengths]),
    )


# Every Mamba layer of a forward and its recompute read one host copy of the row's boundaries.
_row_layout = TensorMemo(_resolve_row_layout)


def _grouped_chunk_scan(hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit):
    """Upstream's chunk scan, with the state contractions per group, as a group's heads share B and C and upstream
    copies them per head. Letters as upstream's: batch, chunk, l and s positions in a chunk, head, p head_dim, n state;
    g a group and q a head within it. Returns the output and the state past the last chunk."""
    batch, length, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2:]
    heads_per_group = heads // groups

    dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1]).float()

    hidden_states = hidden_states.float()
    pad_size = (chunk_size - length % chunk_size) % chunk_size
    residual = D[..., None] * nemotron_modeling.pad_tensor_by_size(hidden_states, pad_size)

    x, A, B, C = (
        nemotron_modeling.reshape_into_chunks(tensor, pad_size, chunk_size)
        for tensor in (hidden_states * dt[..., None], A.to(hidden_states.dtype) * dt, B.float(), C.float())
    )
    chunks = x.shape[1]
    A = A.permute(0, 3, 1, 2)
    A_cumsum = torch.cumsum(A, dim=-1)

    L = torch.exp(nemotron_modeling.segment_sum(A))
    G = torch.einsum("bclgn,bcsgn->bclsg", C, B)
    M = G.repeat_interleave(heads_per_group, dim=-1) * L.permute(0, 2, 3, 4, 1)
    del G, L
    y_diag = torch.einsum("bclsh,bcshp->bclhp", M, x)
    del M

    decay = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum).permute(0, 2, 3, 1)[..., None]
    x_decay = (x * decay).reshape(batch, chunks, chunk_size, groups, heads_per_group, head_dim)
    states = torch.einsum("bclgn,bclgqp->bcgqpn", B, x_decay).reshape(batch, chunks, heads, head_dim, state_size)
    del x_decay

    previous = (
        torch.zeros_like(states[:, :1])
        if initial_states is None
        else initial_states[:, None].to(dtype=states.dtype, device=states.device)
    )
    decay_chunk = nemotron_modeling.segment_sum(F.pad(A_cumsum[:, :, :, -1], (1, 0)))
    joined = torch.cat([previous, states], dim=1)
    new_states = torch.einsum("bzch,bzhpn->bchpn", torch.exp(decay_chunk).transpose(1, 3), joined)
    states, final_state = new_states[:, :-1], new_states[:, -1]

    grouped_states = states.reshape(batch, chunks, groups, heads_per_group, head_dim, state_size)
    y_off = (
        torch.einsum("bclgn,bcgqpn->bclgqp", C, grouped_states).reshape(batch, chunks, chunk_size, heads, head_dim)
        * torch.exp(A_cumsum).permute(0, 2, 3, 1)[..., None]
    )

    output = (y_diag + y_off).reshape(batch, -1, heads, head_dim) + residual
    return (output[:, :length] if pad_size > 0 else output), final_state


def _split_documents(tensor: torch.Tensor, lengths_per_row: tuple[tuple[int, ...], ...]) -> list[torch.Tensor]:
    """One split per row, as one slice per document would zero-fill the whole row per document in the backward."""
    return [
        piece for row, lengths in zip(tensor.unbind(0), lengths_per_row, strict=True) for piece in row.split(lengths)
    ]


def _padded_stack(pieces: list[torch.Tensor]) -> torch.Tensor:
    longest = pieces[0].shape[0]
    return torch.stack(
        [
            piece
            if piece.shape[0] == longest
            else F.pad(piece, (0, 0) * (piece.dim() - 1) + (0, longest - piece.shape[0]))
            for piece in pieces
        ]
    )


def _scan_documents(layout: _RowLayout, hidden_states, dt, A, B, C, **scan_arguments) -> torch.Tensor:
    """Each document alone from a zero state, chunks counted from its first token, whichever row and batch it takes."""
    pieces = [_split_documents(tensor, layout.lengths_per_row) for tensor in (hidden_states, dt, B, C)]
    lengths = [length for row in layout.lengths_per_row for length in row]
    outputs: list[torch.Tensor | None] = [None] * len(lengths)
    for batch in layout.batches:
        hidden_batch, dt_batch, b_batch, c_batch = (_padded_stack([part[i] for i in batch]) for part in pieces)
        scanned, _ = _grouped_chunk_scan(hidden_batch, dt_batch, A, b_batch, c_batch, **scan_arguments)
        for index, row in zip(batch, scanned.unbind(0), strict=True):
            outputs[index] = row[: lengths[index]]
    return torch.cat(outputs).reshape(hidden_states.shape)


@functools.wraps(nemotron_modeling.mamba2_chunk_scan)
def _document_chunk_scan(
    hidden_states,
    dt,
    A,
    B,
    C,
    chunk_size,
    D,
    dt_bias,
    initial_states,
    dt_softplus,
    dt_limit,
    return_final_states,
    seq_idx=None,
    **_kwargs,
):
    """Dispatches CUDA inputs to the fused Triton SSD kernel when enabled, falling back to the fp32 grouped PyTorch
    body on CPU or when disabled."""
    if (
        hidden_states.dtype in (torch.bfloat16, torch.float16)
        and env_flag("HALO_MAMBA2_SSD_KERNEL", default=True)
        and supports_mamba2_ssd_kernel(hidden_states, B, C, chunk_size)
    ):
        if seq_idx is not None and (initial_states is not None or return_final_states):
            layout = _row_layout(seq_idx)
            if sum(map(len, layout.lengths_per_row)) > hidden_states.shape[0]:
                raise ValueError(
                    "A row holding several documents has no one state to carry through a cache; seq_idx marks "
                    "training rows, which take none."
                )
        return mamba2_ssd_chunk_scan(
            hidden_states,
            dt,
            A,
            B,
            C,
            chunk_size=chunk_size,
            D=D,
            dt_bias=dt_bias,
            initial_states=initial_states,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
            return_final_states=return_final_states,
            seq_idx=seq_idx,
            allow_checkpoint_save=not in_memory_probe(),
        )
    scan_arguments = {
        "chunk_size": chunk_size,
        "D": D,
        "dt_bias": dt_bias,
        "dt_softplus": dt_softplus,
        "dt_limit": dt_limit,
    }
    with torch.autocast(hidden_states.device.type, enabled=False):
        layout = None if seq_idx is None else _row_layout(seq_idx)
        if layout is not None and sum(map(len, layout.lengths_per_row)) > hidden_states.shape[0]:
            if initial_states is not None or return_final_states:
                raise ValueError(
                    "A row holding several documents has no one state to carry through a cache; seq_idx marks "
                    "training rows, which take none."
                )
            return _scan_documents(layout, hidden_states, dt, A, B, C, initial_states=None, **scan_arguments)
        output, final_state = _grouped_chunk_scan(
            hidden_states, dt, A, B, C, initial_states=initial_states, **scan_arguments
        )
    return (output, final_state) if return_final_states else output


def _no_fused_scan(*_args, **_kwargs) -> None:
    """The mixer's own path, so the fused kernel a later ``mamba-ssm`` install would select cannot read ``in_proj`` and
    ``out_proj`` past their adapters, or refuse ``seq_idx``."""
    return None


class _Mamba2CausalConv1dSSDFunction(torch.autograd.Function):
    """Fused autograd boundary across ``causal_conv1d``, Mamba-2 SSD, and grouped gated RMSNorm that eliminates backward
    ``aten::cat`` and strided slice copies by writing ``(dx, dB, dC)`` directly into ``d_conv_out`` and
    ``(dgate, dx_conv, ddt)`` directly into ``d_projected``."""

    @staticmethod
    def forward(
        ctx,
        projected_states: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_bias: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        A_log: torch.Tensor,
        D: torch.Tensor | None,
        norm_weight: torch.Tensor | None,
        seq_idx: torch.Tensor | None,
        intermediate_size: int,
        conv_dim: int,
        num_heads: int,
        head_dim: int,
        n_groups: int,
        ssm_state_size: int,
        chunk_size: int,
        dt_min: float,
        dt_max: float,
        norm_group_size: int,
        norm_eps: float,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, _ = projected_states.shape
        gn_dim = n_groups * ssm_state_size
        gate = projected_states[..., :intermediate_size]
        x_bc_in = projected_states[..., intermediate_size : intermediate_size + conv_dim].transpose(1, 2)
        dt = projected_states[..., intermediate_size + conv_dim :]

        conv_out, _, conv_bias_c, seq_conv = causal_conv1d_fwd_w4_silu(x_bc_in, conv_weight, conv_bias, seq_idx)
        conv_out_t = conv_out.transpose(1, 2)
        x_ssd = conv_out_t[..., :intermediate_size].view(batch_size, seq_len, num_heads, head_dim)
        B_ssd = conv_out_t[..., intermediate_size : intermediate_size + gn_dim].view(
            batch_size, seq_len, n_groups, ssm_state_size
        )
        C_ssd = conv_out_t[..., intermediate_size + gn_dim :].view(batch_size, seq_len, n_groups, ssm_state_size)

        scan_out, _, A_c, D_c, dt_bias_c, seq_ssd, dt_out, dA_cs, states, cb_ls, meta = mamba2_ssd_fwd(
            x_ssd,
            dt,
            A_log,
            B_ssd,
            C_ssd,
            D,
            dt_bias,
            None,
            seq_idx,
            chunk_size=chunk_size,
            dt_softplus=True,
            dt_min=dt_min,
            dt_max=dt_max,
            return_final_states=False,
            cb_in_tf32=False,
            states_fp32=False,
            A_is_log=True,
            allow_checkpoint_save=not in_memory_probe(),
        )
        scan_out_3d = scan_out.view(batch_size, seq_len, intermediate_size)
        has_norm = norm_weight is not None
        if has_norm:
            norm_out, scan_out_2d, norm_weight_c, norm_rstd, _ = grouped_rms_norm_gated_fwd(
                scan_out_3d, norm_weight, norm_group_size, norm_eps, gate
            )
            ctx.norm_group_size = norm_group_size
            ctx.norm_weight_dtype = norm_weight.dtype
        else:
            norm_out = None
            scan_out_2d = None
            norm_weight_c = None
            norm_rstd = None

        ctx.meta = meta
        ctx.dims = (intermediate_size, conv_dim, num_heads, head_dim, n_groups, ssm_state_size)
        ctx.has_conv_bias = conv_bias is not None
        ctx.has_norm = has_norm
        ctx.save_for_backward(
            projected_states,
            conv_weight,
            conv_bias_c,
            dt_bias_c,
            A_c,
            D_c,
            norm_weight_c,
            seq_conv,
            seq_ssd,
            conv_out,
            dt_out,
            dA_cs,
            states,
            cb_ls,
            scan_out_2d,
            norm_rstd,
        )
        if has_norm:
            return norm_out
        return scan_out_3d, gate

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outputs):
        (
            projected_states,
            conv_weight,
            conv_bias_c,
            dt_bias_c,
            A_c,
            D_c,
            norm_weight_c,
            seq_conv,
            seq_ssd,
            conv_out,
            dt_out,
            dA_cs,
            states,
            cb_ls,
            scan_out_2d,
            norm_rstd,
        ) = ctx.saved_tensors
        intermediate_size, conv_dim, num_heads, head_dim, n_groups, ssm_state_size = ctx.dims
        batch_size, seq_len, _ = projected_states.shape
        gn_dim = n_groups * ssm_state_size

        d_projected = torch.empty_like(projected_states)
        if ctx.has_norm:
            d_out = grad_outputs[0]
            gate_2d = projected_states[..., :intermediate_size].view(batch_size * seq_len, intermediate_size)
            d_scan_out, d_norm_weight, _ = grouped_rms_norm_gated_bwd(
                d_out,
                scan_out_2d,
                norm_weight_c,
                norm_rstd,
                gate_2d,
                ctx.norm_group_size,
                (batch_size, seq_len, intermediate_size),
                ctx.norm_weight_dtype,
                dgate_out=d_projected[..., :intermediate_size],
            )
            del scan_out_2d, norm_rstd, gate_2d, d_out
        else:
            d_scan_out, d_gate = grad_outputs[0], grad_outputs[1]
            d_norm_weight = None
            if d_gate is not None:
                copy_last_dim_slice(
                    d_projected[..., :intermediate_size],
                    d_gate if d_gate.stride(-1) == 1 else d_gate.contiguous(),
                )
            else:
                d_projected[..., :intermediate_size].zero_()
            del d_gate

        d_conv_out_cl = torch.empty(
            (batch_size, seq_len, conv_dim), device=projected_states.device, dtype=projected_states.dtype
        )
        conv_out_t = conv_out.transpose(1, 2)
        x_ssd = conv_out_t[..., :intermediate_size].view(batch_size, seq_len, num_heads, head_dim)
        B_ssd = conv_out_t[..., intermediate_size : intermediate_size + gn_dim].view(
            batch_size, seq_len, n_groups, ssm_state_size
        )
        C_ssd = conv_out_t[..., intermediate_size + gn_dim :].view(batch_size, seq_len, n_groups, ssm_state_size)
        dt = projected_states[..., intermediate_size + conv_dim :]

        dx_out = d_conv_out_cl[..., :intermediate_size].view(batch_size, seq_len, num_heads, head_dim)
        dB_out = d_conv_out_cl[..., intermediate_size : intermediate_size + gn_dim].view(
            batch_size, seq_len, n_groups, ssm_state_size
        )
        dC_out = d_conv_out_cl[..., intermediate_size + gn_dim :].view(batch_size, seq_len, n_groups, ssm_state_size)

        _, _, dA_log, _, _, dD, ddt_bias, _ = mamba2_ssd_bwd(
            d_scan_out.reshape(batch_size, seq_len, num_heads, head_dim),
            None,
            x_ssd,
            dt,
            A_c,
            B_ssd,
            C_ssd,
            D_c,
            dt_bias_c,
            None,
            seq_ssd,
            dt_out,
            dA_cs,
            states,
            ctx.meta,
            cb_ls=cb_ls,
            dx_out=dx_out,
            dB_out=dB_out,
            dC_out=dC_out,
            ddt_out=d_projected[..., intermediate_size + conv_dim :],
        )
        del d_scan_out, conv_out, conv_out_t, x_ssd, B_ssd, C_ssd, dt_out, dA_cs, states, cb_ls

        x_bc_in = projected_states[..., intermediate_size : intermediate_size + conv_dim].transpose(1, 2)
        dx_conv_out = d_projected[..., intermediate_size : intermediate_size + conv_dim].transpose(1, 2)
        _, d_conv_weight, d_conv_bias = causal_conv1d_bwd_w4_silu(
            x_bc_in,
            conv_weight,
            conv_bias_c,
            d_conv_out_cl.transpose(1, 2),
            seq_conv,
            dx_out=dx_conv_out,
            use_triton=env_flag("HALO_NEMOTRON_TRITON_CONV1D_BWD", default=True),
        )
        del d_conv_out_cl
        return (
            d_projected,
            d_conv_weight,
            d_conv_bias if ctx.has_conv_bias else None,
            ddt_bias,
            dA_log,
            dD,
            d_norm_weight,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _can_use_fused_conv_ssd(mixer, hidden_states, cache, attention_mask, kwargs) -> bool:
    return (
        torch.is_grad_enabled()
        and cache is None
        and attention_mask is None
        and hidden_states.is_cuda
        and hidden_states.dtype in (torch.bfloat16, torch.float16)
        and hidden_states.numel() > 0
        and (
            not kwargs
            or (
                "cache_params" not in kwargs
                and kwargs.get("initial_states") is None
                and kwargs.get("final_states_out") is None
                and not kwargs.get("return_final_states", False)
            )
        )
        and mixer.conv_kernel_size == 4
        and mixer.head_dim <= 64
        and 1 <= mixer.chunk_size <= 128
        and mixer.activation in ("silu", "swish")
        and mixer.conv1d.weight.dtype == hidden_states.dtype
        and not hasattr(mixer.conv1d, "_hf_hook")
        and has_causal_conv1d_cuda()
        and nemotron_modeling.mamba2_chunk_scan is _document_chunk_scan
        and getattr(nemotron_modeling.causal_conv1d_fn, "_halo_triton_conv1d_bwd", False)
        and env_flag("HALO_MAMBA2_SSD_KERNEL", default=True)
        and env_flag("HALO_NEMOTRON_FUSED_CONV_SSD", default=True)
    )


def _can_fuse_norm_in_conv_ssd(mixer) -> bool:
    norm = mixer.norm
    return (
        type(norm) is nemotron_modeling.NemotronHRMSNormGated
        and not norm._forward_hooks
        and not norm._forward_pre_hooks
        and not norm._backward_hooks
        and not norm._backward_pre_hooks
        and not hasattr(norm, "_hf_hook")
        and supports_grouped_rms_norm_gated_spec(mixer.intermediate_size, norm.weight, norm.group_size)
        and env_flag("HALO_NEMOTRON_FUSED_GATED_NORM", default=True)
    )


def _patch_mamba_mixer() -> None:
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    original_init, original_forward = mixer_cls.__init__, mixer_cls.forward

    @functools.wraps(original_init)
    def __init__(self, config, *args, **kwargs):
        original_init(self, config, *args, **kwargs)
        # Upstream clamps at ``time_step_min``; both engines apply (0, inf) whether a release declares it or not.
        self.time_step_limit = (float(config.time_step_limit[0]), float(config.time_step_limit[1]))

    @functools.wraps(original_forward)
    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        if not isinstance(self.conv1d, nn.Conv1d):
            raise TypeError(
                f"Nemotron-H's Mamba mixer reads conv1d.weight directly, so the {type(self.conv1d).__name__} on it "
                f"would be bypassed. Leave conv1d out of lora_target_modules; in_proj and out_proj take adapters."
            )
        if _can_use_fused_conv_ssd(self, hidden_states, cache, attention_mask, kwargs):
            projected_states = self.in_proj(hidden_states)
            if projected_states.stride(-1) != 1:
                projected_states = projected_states.contiguous()
            fuse_norm = _can_fuse_norm_in_conv_ssd(self)
            norm = self.norm
            result = _Mamba2CausalConv1dSSDFunction.apply(
                projected_states,
                self.conv1d.weight.squeeze(1),
                self.conv1d.bias,
                self.dt_bias,
                self.A_log,
                self.D,
                norm.weight if fuse_norm else None,
                kwargs.get("seq_idx") if kwargs else None,
                self.intermediate_size,
                self.conv_dim,
                self.num_heads,
                self.head_dim,
                self.n_groups,
                self.ssm_state_size,
                self.chunk_size,
                self.time_step_limit[0],
                self.time_step_limit[1],
                norm.group_size if fuse_norm else 0,
                norm.variance_epsilon if fuse_norm else 0.0,
            )
            if fuse_norm:
                scan_output = result
            else:
                scan_output, gate = result
                scan_output = norm(scan_output, gate)
            if scan_output.dtype != hidden_states.dtype:
                scan_output = scan_output.to(hidden_states.dtype)
            return self.out_proj(scan_output)
        return original_forward(self, hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)

    mixer_cls.__init__ = __init__
    patch_layer_forward(mixer_cls, forward)


def _patch_gated_rms_norm() -> None:
    norm_cls = nemotron_modeling.NemotronHRMSNormGated
    original_forward = norm_cls.forward

    @functools.wraps(original_forward)
    def forward(self, hidden_states, gate=None):
        if hidden_states.is_cuda and env_flag("HALO_NEMOTRON_FUSED_GATED_NORM", default=True):
            return grouped_rms_norm_gated(hidden_states, self.weight, self.group_size, self.variance_epsilon, gate)
        return original_forward(self, hidden_states, gate)

    patch_layer_forward(norm_cls, forward)


def _patch_causal_conv1d() -> None:
    original_fn = nemotron_modeling.causal_conv1d_fn
    if getattr(original_fn, "_halo_triton_conv1d_bwd", False):
        return

    @functools.wraps(original_fn)
    def causal_conv1d_fn_patched(x, weight, bias=None, activation=None, **kwargs):
        if supports_triton_causal_conv1d_bwd(
            x,
            weight,
            activation,
            initial_states=kwargs.get("initial_states"),
            return_final_states=bool(kwargs.get("return_final_states", False)),
            final_states_out=kwargs.get("final_states_out"),
        ) and env_flag("HALO_NEMOTRON_TRITON_CONV1D_BWD", default=True):
            return causal_conv1d_fn_triton_bwd(x, weight, bias, seq_idx=kwargs.get("seq_idx"))
        return original_fn(x, weight, bias=bias, activation=activation, **kwargs)

    causal_conv1d_fn_patched._halo_triton_conv1d_bwd = True
    nemotron_modeling.causal_conv1d_fn = causal_conv1d_fn_patched


def _require_peft_mamba_target_check():
    check = getattr(peft_tuners_utils, "_check_lora_target_modules_mamba", None)
    if check is None:
        raise RuntimeError(
            "peft.tuners.tuners_utils defines no _check_lora_target_modules_mamba in this peft release, but the "
            "toolkit's replacement (apply_nemotron_h_patches) wraps it to let LoRA on Nemotron-H's out_proj past "
            "PEFT's Mamba target check: re-derive it on this release's target check."
        )
    return check


def _patch_peft_mamba_target_check(stock_check) -> None:
    """PEFT refuses LoRA on ``out_proj`` of every Mamba model type, as a fused scan reads its weight past the adapter;
    with that scan pinned off (:func:`_no_fused_scan`) the mixer calls it as a module. ``conv1d`` stays refused."""

    @functools.wraps(stock_check)
    def check(peft_config, model, target_name):
        if target_name == "out_proj" and getattr(getattr(model, "config", None), "model_type", None) == "nemotron_h":
            return
        stock_check(peft_config, model, target_name)

    peft_tuners_utils._check_lora_target_modules_mamba = check


def _patch_radio_layer_scale() -> None:
    """The release stores no ``lambda1`` and neither engine reads one, so a trained value would serve as 1.0. A buffer,
    since an eager load of a checkpoint carrying it would turn a frozen parameter trainable again."""
    scale_cls = radio_modeling.RadioLayerScale
    original_init = scale_cls.__init__

    @functools.wraps(original_init)
    def __init__(self, config):
        original_init(self, config)
        self.register_buffer("lambda1", self._parameters.pop("lambda1").data)

    scale_cls.__init__ = __init__


def _composite_output_embeddings(self) -> nn.Module:
    return self.language_model.get_output_embeddings()


def _set_composite_output_embeddings(self, new_embeddings: nn.Module) -> None:
    self.language_model.set_output_embeddings(new_embeddings)


def set_composite_head_accessors(module: ModuleType) -> None:
    """On the composite ``module`` defines, transformers' or the release's own file an export carries. Upstream's
    accessors look for ``lm_head`` on the composite, which holds it under ``language_model``: a reader would find no
    head, and a resize would grow the embedding alone."""
    composite = getattr(module, NEMOTRON_H_COMPOSITE_CLASS, None)
    if isinstance(composite, type):
        composite.get_output_embeddings = _composite_output_embeddings
        composite.set_output_embeddings = _set_composite_output_embeddings


# At import, as a tool resizing a checkpoint takes no family patch.
set_composite_head_accessors(omni_modeling)


def apply_nemotron_h_patches() -> None:
    if nemotron_modeling.mamba2_chunk_scan is _document_chunk_scan:
        return
    patch = "apply_nemotron_h_patches"
    verify_upstream_parameters(
        nemotron_modeling.mamba2_chunk_scan,
        (
            "hidden_states",
            "dt",
            "A",
            "B",
            "C",
            "chunk_size",
            "D",
            "dt_bias",
            "initial_states",
            "dt_softplus",
            "dt_limit",
            "return_final_states",
            "kwargs",
        ),
        patch,
    )
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    verify_upstream_parameters(mixer_cls.__init__, ("self", "config", "layer_idx", "initialize_mixer_weights"), patch)
    verify_upstream_parameters(
        mixer_cls.forward, ("self", "hidden_states", "cache", "attention_mask", "kwargs"), patch
    )
    verify_upstream_parameters(
        nemotron_modeling.NemotronHRMSNormGated.forward, ("self", "hidden_states", "gate"), patch
    )
    verify_upstream_parameters(radio_modeling.RadioLayerScale.__init__, ("self", "config"), patch)
    peft_mamba_check = _require_peft_mamba_target_check()
    verify_upstream_parameters(peft_mamba_check, ("peft_config", "model", "target_name"), patch)
    nemotron_modeling.mamba2_chunk_scan = _document_chunk_scan
    nemotron_modeling.mamba2_split_conv1d_scan_combined = _no_fused_scan
    _patch_mamba_mixer()
    _patch_gated_rms_norm()
    _patch_causal_conv1d()
    _patch_radio_layer_scale()
    _patch_peft_mamba_target_check(peft_mamba_check)
    if is_global_main_process():
        logger.info(
            "Patched Nemotron-H's Mamba scan (Triton SSD on CUDA), grouped gated RMSNorm, causal_conv1d backward, "
            "time-step limit, Radio's lambda1, and PEFT's Mamba target check to admit out_proj"
        )
