"""Fused GLU combines for MoE expert compute: one row-strided Triton kernel pair serves SiLU, tanh-GELU and the clamped
SwiGLU family. :meth:`GluCombine.packed` reads a fused ``[gate | up]`` projection in place and returns its gradient as
one buffer, so the expert path copies on neither side of the activation."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.env import env_flag

logger = logging.getLogger(__name__)

# ``HALO_FUSED_GLU=0`` runs every combine eagerly on CUDA too, for a GPU where a GLU kernel fails to build.
_FUSED_GLU_ENABLED = env_flag("HALO_FUSED_GLU", True)

_SILU = 0
_GELU_TANH = 1
_CLAMPED_SILU = 2  # alpha-scaled SiLU with the clamps of the GptOss/DeepSeek-V4/Step-3.7 family

# torch's tanh-GELU, 0.5*x*(1 + tanh(sqrt(2/pi)*(x + k*x^3))); ``tl.constexpr`` because a ``@triton.jit``
# body reads only constexpr module globals.
_GELU_SQRT_2_OVER_PI = tl.constexpr(0.7978845608028654)
_GELU_TANH_COEFF = tl.constexpr(0.044715)

# Both saturating tails, both signs, zero and near-zero; it separates every registered ``ACT2FN`` activation.
_ACTIVATION_PROBE_INPUT = (-64.0, -8.0, -1.0, -0.5, -1e-3, 0.0, 1e-3, 0.5, 1.0, 8.0, 64.0)

_BWD_WEIGHTED_MIN_BLOCK_M = 256
_BWD_WEIGHTED_MAX_BLOCK_M = 4096
_INT32_MAX = 0x7FFFFFFF

_get_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_glu_fwd_cache: dict[tuple, tuple] = {}
_glu_bwd_cache: dict[tuple, tuple] = {}
_glu_bwd_weighted_cache: dict[tuple, tuple] = {}


def _cuda_stream_ptr(device: torch.device, dev_idx: int) -> int:
    if _get_raw_stream is not None:
        return _get_raw_stream(dev_idx)
    return torch.cuda.current_stream(device).cuda_stream


def _lookup_compiled(kernel, dev_idx: int, cache: dict[tuple, tuple], key: tuple) -> tuple | None:
    entry = cache.get(key)
    if entry is not None:
        dev_caches = getattr(kernel, "device_caches", None)
        if dev_caches is not None:
            dev_entry = dev_caches.get(dev_idx)
            if dev_entry is not None and dev_entry[0] is entry[0] and dev_entry[0]:
                return entry
    return None


def _store_compiled(kernel, dev_idx: int, cache: dict[tuple, tuple], key: tuple, ck) -> None:
    if hasattr(ck, "run") and hasattr(ck, "function") and hasattr(ck, "packed_metadata"):
        dev_caches = getattr(kernel, "device_caches", None)
        if dev_caches is not None:
            dev_entry = dev_caches.get(dev_idx)
            if dev_entry is not None:
                cache[key] = (dev_entry[0], ck.run, ck.function, ck.packed_metadata)


def _computes_exactly(act_fn: object, reference_fn: Callable[[torch.Tensor], torch.Tensor], name: str) -> bool:
    """Bit for bit over the probe vector; behavioural, as ``ACT2FN["silu"]`` is neither ``nn.SiLU`` nor ``F.silu``.
    Callers latch the result at construction, so an activation whose parameters train away keeps the kernel."""
    if not callable(act_fn):
        return False
    try:
        probe = torch.tensor(_ACTIVATION_PROBE_INPUT, dtype=torch.float32, device="cpu")
        expected = reference_fn(probe)
        with torch.no_grad():
            out = act_fn(probe)
        return (
            isinstance(out, torch.Tensor)
            and out.shape == expected.shape
            and out.dtype == expected.dtype
            and torch.equal(out, expected)
        )
    except Exception:
        logger.warning(f"Activation {act_fn!r} could not be probed against {name}; treating it as non-{name}.")
        return False


def is_silu_activation(act_fn: object) -> bool:
    return _computes_exactly(act_fn, torch.nn.functional.silu, "F.silu")


def is_gelu_tanh_activation(act_fn: object) -> bool:
    """Exact (erf) GELU is a different function from the tanh-GELU the kernel hardcodes."""
    return _computes_exactly(act_fn, lambda x: torch.nn.functional.gelu(x, approximate="tanh"), "tanh-GELU")


def silu_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.silu(gate) * up


def gelu_tanh_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.gelu(gate, approximate="tanh") * up


def gptoss_glu_eager(gate: torch.Tensor, up: torch.Tensor, alpha: float, limit: float) -> torch.Tensor:
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    return (up + 1) * (gate * torch.sigmoid(gate * alpha))


def clamped_silu_mul_eager(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """DeepSeek-V4 and GLM-5 Next."""
    return torch.nn.functional.silu(gate.clamp(max=limit)) * up.clamp(min=-limit, max=limit)


def silu_then_clamp_mul_eager(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """Step-3.7. Saturates at ``limit`` rather than ``silu(limit)``, and its gate gradient vanishes elsewhere."""
    return torch.nn.functional.silu(gate).clamp(max=limit) * up.clamp(min=-limit, max=limit)


@triton.jit
def _gelu_tanh_terms(gate):
    """tanh-GELU of ``gate``, and the tanh its derivative reuses."""
    tanh_inner = tanh(_GELU_SQRT_2_OVER_PI * (gate + _GELU_TANH_COEFF * gate * gate * gate))
    return 0.5 * gate * (1.0 + tanh_inner), tanh_inner


@triton.jit
def _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED: tl.constexpr, UP_PLUS_ONE: tl.constexpr):
    up_g = tl.minimum(tl.maximum(up, -limit), limit)
    if UP_PLUS_ONE:
        up_g = up_g + 1.0
    gate_a = gate if CLAMP_ACTIVATED else tl.minimum(gate, limit)
    s = tl.sigmoid(gate_a * alpha)
    glu = gate_a * s
    activated = tl.minimum(glu, limit) if CLAMP_ACTIVATED else glu
    return activated, up_g, gate_a, s, glu


# ``n_rows`` changes every step; specialized, each class of it (1, a multiple of 16, neither) would compile
# its own binary, an unseen one between an EP dispatch and its combine.
@triton.jit(do_not_specialize=["n_rows"])
def _glu_fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    alpha,
    limit,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    # int64, as rows * stride can exceed 2**31.
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask).to(tl.float32)
        if ACTIVATION == 0:
            out = gate * tl.sigmoid(gate) * up
        elif ACTIVATION == 1:
            activated, _ = _gelu_tanh_terms(gate)
            out = activated * up
        else:
            activated, up_g, _, _, _ = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
            out = activated * up_g
        tl.store(out_ptr + row * width + cols, out, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _glu_bwd_kernel(
    gate_ptr,
    up_ptr,
    dout_ptr,
    dgate_ptr,
    dup_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    stride_dgate,
    stride_dup,
    alpha,
    limit,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask).to(tl.float32)
        dout = tl.load(dout_ptr + row * width + cols, mask=mask).to(tl.float32)
        if ACTIVATION == 0:
            sigmoid = tl.sigmoid(gate)
            activated = gate * sigmoid
            dgate = dout * up * (sigmoid * (1.0 + gate * (1.0 - sigmoid)))
            dup = dout * activated
        elif ACTIVATION == 1:
            activated, tanh_inner = _gelu_tanh_terms(gate)
            inner_grad = _GELU_SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_TANH_COEFF * (gate * gate))
            activation_grad = 0.5 * (1.0 + tanh_inner) + 0.5 * gate * (1.0 - tanh_inner * tanh_inner) * inner_grad
            dgate = dout * up * activation_grad
            dup = dout * activated
        else:
            activated, up_g, gate_a, s, glu = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
            dglu = s + gate_a * alpha * s * (1.0 - s)
            # As in torch, the bound itself is inside the clamp's pass-through interval.
            up_in = tl.where((up >= -limit) & (up <= limit), 1.0, 0.0)
            gate_in = tl.where(glu <= limit, 1.0, 0.0) if CLAMP_ACTIVATED else tl.where(gate <= limit, 1.0, 0.0)
            dgate = dout * up_g * dglu * gate_in
            dup = dout * activated * up_in
        tl.store(dgate_ptr + row * stride_dgate + cols, dgate, mask=mask)
        tl.store(dup_ptr + row * stride_dup + cols, dup, mask=mask)


@triton.jit
def _glu_bwd_weighted_step(
    gate,
    up,
    u,
    weight,
    alpha,
    limit,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
):
    dout = weight * u
    if ACTIVATION == 0:
        sigmoid = tl.sigmoid(gate)
        activated = gate * sigmoid
        h = activated * up
        dgate = dout * up * (sigmoid * (1.0 + gate * (1.0 - sigmoid)))
        dup = dout * activated
    elif ACTIVATION == 1:
        activated, tanh_inner = _gelu_tanh_terms(gate)
        h = activated * up
        inner_grad = _GELU_SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_TANH_COEFF * (gate * gate))
        activation_grad = 0.5 * (1.0 + tanh_inner) + 0.5 * gate * (1.0 - tanh_inner * tanh_inner) * inner_grad
        dgate = dout * up * activation_grad
        dup = dout * activated
    else:
        activated, up_g, gate_a, s, glu = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
        h = activated * up_g
        dglu = s + gate_a * alpha * s * (1.0 - s)
        # As in torch, the bound itself is inside the clamp's pass-through interval.
        up_in = tl.where((up >= -limit) & (up <= limit), 1.0, 0.0)
        gate_in = tl.where(glu <= limit, 1.0, 0.0) if CLAMP_ACTIVATED else tl.where(gate <= limit, 1.0, 0.0)
        dgate = dout * up_g * dglu * gate_in
        dup = dout * activated * up_in
    return dgate, dup, h


# Runtime flags stay unspecialized so the one binary warmed before dispatch serves every grad combination and row count.
@triton.jit(do_not_specialize=["write_glu_grad", "weight_grad", "write_h_weighted"])
def _glu_bwd_weighted_kernel(
    gate_ptr,
    up_ptr,
    u_ptr,
    weight_ptr,
    dgate_ptr,
    dup_ptr,
    h_weighted_ptr,
    grad_weight_ptr,
    width,
    stride_gate,
    stride_up,
    stride_u,
    stride_dgate,
    stride_dup,
    alpha,
    limit,
    write_glu_grad,
    weight_grad,
    write_h_weighted,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
):
    # One program per sorted row j: u[j] = g_raw[j] @ down_w.T; recomputes h[j] in registers for grad_w[j] = <u[j], h[j]>,
    # dgate/dup under dout = w[j] * u[j], and optionally h_weighted[j] = w[j] * h[j] for down_proj wgrad.
    row = tl.program_id(0).to(tl.int64)
    weight = tl.load(weight_ptr + row).to(tl.float32)
    if SINGLE_TILE:
        cols = tl.arange(0, BLOCK_M)
        mask = cols < width
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        u = tl.load(u_ptr + row * stride_u + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        dgate, dup, h = _glu_bwd_weighted_step(
            gate, up, u, weight, alpha, limit, ACTIVATION, CLAMP_ACTIVATED, UP_PLUS_ONE
        )
        if write_glu_grad:
            tl.store(dgate_ptr + row * stride_dgate + cols, dgate, mask=mask)
            tl.store(dup_ptr + row * stride_dup + cols, dup, mask=mask)
        if write_h_weighted:
            tl.store(h_weighted_ptr + row * width + cols, weight * h, mask=mask)
        if weight_grad:
            tl.store(grad_weight_ptr + row, tl.sum(tl.where(mask, u * h, 0.0), axis=0).to(grad_weight_ptr.dtype.element_ty))
    else:
        dot = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for start in range(0, width, BLOCK_M):
            cols = start + tl.arange(0, BLOCK_M)
            mask = cols < width
            gate = tl.load(
                gate_ptr + row * stride_gate + cols, mask=mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            up = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            u = tl.load(u_ptr + row * stride_u + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            dgate, dup, h = _glu_bwd_weighted_step(
                gate, up, u, weight, alpha, limit, ACTIVATION, CLAMP_ACTIVATED, UP_PLUS_ONE
            )
            if write_glu_grad:
                tl.store(dgate_ptr + row * stride_dgate + cols, dgate, mask=mask)
                tl.store(dup_ptr + row * stride_dup + cols, dup, mask=mask)
            if write_h_weighted:
                tl.store(h_weighted_ptr + row * width + cols, weight * h, mask=mask)
            if weight_grad:
                dot += tl.where(mask, u * h, 0.0)
        if weight_grad:
            tl.store(grad_weight_ptr + row, tl.sum(dot, axis=0).to(grad_weight_ptr.dtype.element_ty))


def _as_rows(t: torch.Tensor) -> torch.Tensor:
    if t.stride(-1) != 1:
        t = t.contiguous()
    return t.reshape(-1, t.shape[-1])


def _glu_forward(gate: torch.Tensor, up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
    n_rows, width = gate.shape
    out = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype)
    if n_rows == 0 or width == 0:
        return out
    block_m, rows = (1024, 4) if width <= 1024 else (512, 8)
    gx = (n_rows + rows - 1) // rows
    gy = (width + block_m - 1) // block_m
    sg = gate.stride(0)
    su = up.stride(0)
    can_direct = (
        ((gate.data_ptr() | up.data_ptr() | out.data_ptr()) & 15) == 0
        and width != 1
        and sg != 1
        and su != 1
        and 0 <= sg <= _INT32_MAX
        and 0 <= su <= _INT32_MAX
        and n_rows <= _INT32_MAX
        and not torch.compiler.is_compiling()
    )
    if can_direct:
        dev_idx = gate.get_device()
        key = (
            dev_idx,
            gate.dtype,
            up.dtype,
            out.dtype,
            (width & 15) == 0,
            (sg & 15) == 0,
            (su & 15) == 0,
            combine.activation,
            combine.clamp_activated,
            combine.up_plus_one,
            block_m,
            rows,
        )
        entry = _lookup_compiled(_glu_fwd_kernel, dev_idx, _glu_fwd_cache, key)
        if entry is not None:
            st = _cuda_stream_ptr(gate.device, dev_idx)
            entry[1](
                gx, gy, 1, st, entry[2], entry[3], None, None, None,
                gate, up, out, n_rows, width, sg, su, combine.alpha, combine.limit,
            )  # fmt: skip
            return out
    ck = _glu_fwd_kernel[(gx, gy)](
        gate,
        up,
        out,
        n_rows,
        width,
        sg,
        su,
        combine.alpha,
        combine.limit,
        ACTIVATION=combine.activation,
        CLAMP_ACTIVATED=combine.clamp_activated,
        UP_PLUS_ONE=combine.up_plus_one,
        BLOCK_M=block_m,
        ROWS=rows,
    )
    if can_direct:
        _store_compiled(_glu_fwd_kernel, dev_idx, _glu_fwd_cache, key, ck)
    return out


def glu_forward(gate: torch.Tensor, up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
    """Raw GLU forward without an autograd node, for callers that own the fused backward."""
    if gate.is_cuda and fused_glu_enabled():
        return _glu_forward(gate, up, combine)
    return combine._eager(gate, up)


def glu_bwd_weighted(
    gate: torch.Tensor,
    up: torch.Tensor,
    u: torch.Tensor,
    weights: torch.Tensor,
    dgate: torch.Tensor | None,
    dup: torch.Tensor | None,
    combine: GluCombine,
    *,
    write_glu_grad: bool = True,
    weight_grad: bool = True,
    needs_h_weighted: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Fused linear-adjoint GLU backward from ``u = g_raw @ down_w.T`` and routing ``weights``.
    Writes ``dgate``/``dup`` in place when ``write_glu_grad`` is True and returns ``(grad_weights, h_weighted)``."""
    n_rows, width = gate.shape
    if n_rows == 0:
        grad_w = torch.empty(0, device=gate.device, dtype=weights.dtype) if weight_grad else None
        h_w = torch.empty((0, width), device=gate.device, dtype=gate.dtype) if needs_h_weighted else None
        return grad_w, h_w
    if not gate.is_cuda:
        with torch.enable_grad():
            g = gate.detach().requires_grad_(write_glu_grad)
            p = up.detach().requires_grad_(write_glu_grad)
            h = combine._eager(g, p)
            if write_glu_grad:
                grad_g, grad_p = torch.autograd.grad(h, (g, p), u * weights.unsqueeze(-1).to(u.dtype))
                assert dgate is not None and dup is not None
                dgate.copy_(grad_g)
                dup.copy_(grad_p)
        accumulate = torch.promote_types(u.dtype, torch.float32)
        grad_w = (u.to(accumulate) * h.detach().to(accumulate)).sum(-1).to(weights.dtype) if weight_grad else None
        h_w = (h.detach() * weights.unsqueeze(-1).to(h.dtype)).to(gate.dtype) if needs_h_weighted else None
        return grad_w, h_w

    if not u.is_contiguous():
        u = u.contiguous()
    if not weights.is_contiguous():
        weights = weights.contiguous()
    dev = gate.device
    h_weighted = torch.empty((n_rows, width), device=dev, dtype=gate.dtype) if needs_h_weighted else None
    grad_weights = torch.empty(n_rows, device=dev, dtype=weights.dtype) if weight_grad else None
    # Typed, aligned dummy pointers when a branch is off keep pointer dtype/alignment identical to the warmed binary.
    dgate_buf = dgate if write_glu_grad and dgate is not None else gate
    dup_buf = dup if write_glu_grad and dup is not None else up
    h_w_buf = h_weighted if h_weighted is not None else gate
    grad_w_buf = grad_weights if grad_weights is not None else weights
    block_m = min(_BWD_WEIGHTED_MAX_BLOCK_M, max(_BWD_WEIGHTED_MIN_BLOCK_M, triton.next_power_of_2(width)))
    single_tile = width <= block_m
    num_warps = 8 if block_m >= 2048 else 4
    sg = gate.stride(0)
    su = up.stride(0)
    s_u = u.stride(0)
    sdg = dgate_buf.stride(0)
    sdu = dup_buf.stride(0)
    wg_i = 1 if write_glu_grad else 0
    wgrad_i = 1 if weight_grad else 0
    wh_i = 1 if needs_h_weighted else 0
    ptr_or = (
        gate.data_ptr()
        | up.data_ptr()
        | u.data_ptr()
        | weights.data_ptr()
        | dgate_buf.data_ptr()
        | dup_buf.data_ptr()
        | h_w_buf.data_ptr()
        | grad_w_buf.data_ptr()
    )
    stride_or = sg | su | s_u | sdg | sdu
    can_direct = (
        (ptr_or & 15) == 0
        and width != 1
        and sg != 1
        and su != 1
        and s_u != 1
        and sdg != 1
        and sdu != 1
        and 0 <= stride_or <= _INT32_MAX
        and not torch.compiler.is_compiling()
    )
    if can_direct:
        dev_idx = gate.get_device()
        key = (
            dev_idx,
            gate.dtype,
            up.dtype,
            u.dtype,
            weights.dtype,
            dgate_buf.dtype,
            dup_buf.dtype,
            h_w_buf.dtype,
            grad_w_buf.dtype,
            (width & 15) == 0,
            (sg & 15) == 0,
            (su & 15) == 0,
            (s_u & 15) == 0,
            (sdg & 15) == 0,
            (sdu & 15) == 0,
            combine.activation,
            combine.clamp_activated,
            combine.up_plus_one,
            block_m,
            single_tile,
            num_warps,
        )
        entry = _lookup_compiled(_glu_bwd_weighted_kernel, dev_idx, _glu_bwd_weighted_cache, key)
        if entry is not None:
            st = _cuda_stream_ptr(dev, dev_idx)
            entry[1](
                n_rows, 1, 1, st, entry[2], entry[3], None, None, None,
                gate, up, u, weights, dgate_buf, dup_buf, h_w_buf, grad_w_buf,
                width, sg, su, s_u, sdg, sdu, combine.alpha, combine.limit,
                wg_i, wgrad_i, wh_i,
            )  # fmt: skip
            return grad_weights, h_weighted
    ck = _glu_bwd_weighted_kernel[(n_rows,)](
        gate,
        up,
        u,
        weights,
        dgate_buf,
        dup_buf,
        h_w_buf,
        grad_w_buf,
        width,
        sg,
        su,
        s_u,
        sdg,
        sdu,
        combine.alpha,
        combine.limit,
        wg_i,
        wgrad_i,
        wh_i,
        ACTIVATION=combine.activation,
        CLAMP_ACTIVATED=combine.clamp_activated,
        UP_PLUS_ONE=combine.up_plus_one,
        BLOCK_M=block_m,
        SINGLE_TILE=single_tile,
        num_warps=num_warps,
    )
    if can_direct:
        _store_compiled(_glu_bwd_weighted_kernel, dev_idx, _glu_bwd_weighted_cache, key, ck)
    return grad_weights, h_weighted


def warm_glu_bwd_weighted(
    num_rows: int,
    width: int,
    combine: GluCombine,
    *,
    packed: bool,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    """Precompile :func:`_glu_bwd_weighted_kernel` on zero operands in the layer's exact stride layout."""
    if packed:
        gate_up = torch.zeros((num_rows, 2 * width), device=device, dtype=dtype)
        dgate_up = torch.empty_like(gate_up)
        gate, up = gate_up.narrow(1, 0, width), gate_up.narrow(1, width, width)
        dgate, dup = dgate_up.narrow(1, 0, width), dgate_up.narrow(1, width, width)
    else:
        gate = torch.zeros((num_rows, width), device=device, dtype=dtype)
        up = torch.zeros((num_rows, width), device=device, dtype=dtype)
        dgate = torch.empty_like(gate)
        dup = torch.empty_like(up)
    u = torch.zeros((num_rows, width), device=device, dtype=dtype)
    weights = torch.zeros((num_rows,), device=device, dtype=dtype)
    glu_bwd_weighted(gate, up, u, weights, dgate, dup, combine)


def _glu_backward(
    gate: torch.Tensor,
    up: torch.Tensor,
    grad_out: torch.Tensor,
    dgate: torch.Tensor,
    dup: torch.Tensor,
    combine: GluCombine,
) -> None:
    n_rows, width = gate.shape
    if n_rows == 0 or width == 0:
        return
    dout = grad_out if (grad_out.is_contiguous() and grad_out.ndim == 2) else grad_out.contiguous().view(n_rows, width)
    block_m, rows = (1024, 4) if width <= 1024 else (512, 8)
    gx = (n_rows + rows - 1) // rows
    gy = (width + block_m - 1) // block_m
    sg = gate.stride(0)
    su = up.stride(0)
    sdg = dgate.stride(0)
    sdu = dup.stride(0)
    ptr_or = gate.data_ptr() | up.data_ptr() | dout.data_ptr() | dgate.data_ptr() | dup.data_ptr()
    stride_or = sg | su | sdg | sdu
    can_direct = (
        (ptr_or & 15) == 0
        and width != 1
        and sg != 1
        and su != 1
        and sdg != 1
        and sdu != 1
        and 0 <= stride_or <= _INT32_MAX
        and n_rows <= _INT32_MAX
        and not torch.compiler.is_compiling()
    )
    if can_direct:
        dev_idx = gate.get_device()
        key = (
            dev_idx,
            gate.dtype,
            up.dtype,
            dout.dtype,
            dgate.dtype,
            dup.dtype,
            (width & 15) == 0,
            (sg & 15) == 0,
            (su & 15) == 0,
            (sdg & 15) == 0,
            (sdu & 15) == 0,
            combine.activation,
            combine.clamp_activated,
            combine.up_plus_one,
            block_m,
            rows,
        )
        entry = _lookup_compiled(_glu_bwd_kernel, dev_idx, _glu_bwd_cache, key)
        if entry is not None:
            st = _cuda_stream_ptr(gate.device, dev_idx)
            entry[1](
                gx, gy, 1, st, entry[2], entry[3], None, None, None,
                gate, up, dout, dgate, dup, n_rows, width, sg, su, sdg, sdu, combine.alpha, combine.limit,
            )  # fmt: skip
            return
    ck = _glu_bwd_kernel[(gx, gy)](
        gate,
        up,
        dout,
        dgate,
        dup,
        n_rows,
        width,
        sg,
        su,
        sdg,
        sdu,
        combine.alpha,
        combine.limit,
        ACTIVATION=combine.activation,
        CLAMP_ACTIVATED=combine.clamp_activated,
        UP_PLUS_ONE=combine.up_plus_one,
        BLOCK_M=block_m,
        ROWS=rows,
    )
    if can_direct:
        _store_compiled(_glu_bwd_kernel, dev_idx, _glu_bwd_cache, key, ck)


class _FusedGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
        shape = gate.shape
        gate2d, up2d = _as_rows(gate), _as_rows(up)
        ctx.save_for_backward(gate2d, up2d)
        ctx.combine, ctx.shape = combine, shape
        return _glu_forward(gate2d, up2d, combine).view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate, up = ctx.saved_tensors
        dgate, dup = (
            torch.empty_like(gate, memory_format=torch.contiguous_format),
            torch.empty_like(up, memory_format=torch.contiguous_format),
        )
        _glu_backward(gate, up, grad_out, dgate, dup, ctx.combine)
        return dgate.view(ctx.shape), dup.view(ctx.shape), None


class _FusedPackedGLU(torch.autograd.Function):
    """Over a ``[..., 2M]`` ``[gate | up]`` output, read in place with the gradient written as one buffer, so no
    ``.contiguous()`` copies of the halves and no ``cat`` behind ``chunk``."""

    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
        shape = gate_up.shape
        rows2d = _as_rows(gate_up)
        width = shape[-1] // 2
        ctx.save_for_backward(rows2d)
        ctx.combine, ctx.shape = combine, shape
        out = _glu_forward(rows2d.narrow(1, 0, width), rows2d.narrow(1, width, width), combine)
        return out.view(*shape[:-1], width)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (rows2d,) = ctx.saved_tensors
        width = rows2d.shape[-1] // 2
        grad = torch.empty(rows2d.shape, device=rows2d.device, dtype=rows2d.dtype)
        _glu_backward(
            rows2d.narrow(1, 0, width),
            rows2d.narrow(1, width, width),
            grad_out,
            grad.narrow(1, 0, width),
            grad.narrow(1, width, width),
            ctx.combine,
        )
        return grad.view(ctx.shape), None


def fused_glu_enabled() -> bool:
    return _FUSED_GLU_ENABLED


@dataclass(frozen=True)
class GluCombine:
    """``alpha`` and ``limit`` are runtime kernel arguments and the rest ``tl.constexpr``, so every layer with one
    combine shares one compilation."""

    activation: int
    alpha: float = 1.0
    limit: float = 0.0
    clamp_activated: bool = False
    up_plus_one: bool = False

    @classmethod
    def silu(cls) -> GluCombine:
        return cls(_SILU)

    @classmethod
    def gelu_tanh(cls) -> GluCombine:
        return cls(_GELU_TANH)

    @classmethod
    def clamped_silu(cls, limit: float, *, clamp_activated: bool = False) -> GluCombine:
        """The gate clamped before SiLU (DeepSeek-V4, GLM-5 Next) or, with ``clamp_activated``, after (Step-3.7)."""
        return cls(_CLAMPED_SILU, limit=float(limit), clamp_activated=clamp_activated)

    @classmethod
    def gptoss(cls, alpha: float, limit: float) -> GluCombine:
        return cls(_CLAMPED_SILU, alpha=float(alpha), limit=float(limit), up_plus_one=True)

    @property
    def name(self) -> str:
        if self.activation != _CLAMPED_SILU:
            return "silu" if self.activation == _SILU else "gelu_tanh"
        if self.up_plus_one:
            return "gptoss"
        return "silu_then_clamp" if self.clamp_activated else "clamped_silu"

    def __call__(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if gate.is_cuda and fused_glu_enabled():
            return _FusedGLU.apply(gate, up, self)
        return self._eager(gate, up)

    def packed(self, gate_up: torch.Tensor) -> torch.Tensor:
        if gate_up.is_cuda and fused_glu_enabled():
            return _FusedPackedGLU.apply(gate_up, self)
        return self._eager(*gate_up.chunk(2, dim=-1))

    def _eager(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if self.activation == _SILU:
            return silu_mul_eager(gate, up)
        if self.activation == _GELU_TANH:
            return gelu_tanh_mul_eager(gate, up)
        if self.up_plus_one:
            return gptoss_glu_eager(gate, up, self.alpha, self.limit)
        if self.clamp_activated:
            return silu_then_clamp_mul_eager(gate, up, self.limit)
        return clamped_silu_mul_eager(gate, up, self.limit)


def resolve_fused_glu_mul(act_fn: object) -> GluCombine | None:
    """The fused combine computing ``act_fn(gate) * up``, or None for the eager ``act_fn`` combine."""
    if is_silu_activation(act_fn):
        return GluCombine.silu()
    if is_gelu_tanh_activation(act_fn):
        return GluCombine.gelu_tanh()
    return None


def resolve_clamped_glu_mul(
    act_fn: object, limit: float, *, clamp_activated: bool
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Fused for a SiLU gate; any other activation runs the same clamps eagerly."""
    if is_silu_activation(act_fn):
        return GluCombine.clamped_silu(limit, clamp_activated=clamp_activated)

    def clamped_glu_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        activated = act_fn(gate).clamp(max=limit) if clamp_activated else act_fn(gate.clamp(max=limit))
        return activated * up.clamp(min=-limit, max=limit)

    return clamped_glu_mul_eager
