"""A weighted RMSNorm in the Gemma casting mode, ``x * rsqrt(mean(x²) + eps) * w`` with the normalize and the weight
multiply in fp32 and one cast to the input's dtype, as Triton kernels, and their load-time warm-up. The backward keeps
per-program weight-gradient partials in registers, which a second kernel sums: torch's fused backward reduces the
weight gradient over too few blocks at narrow widths."""

import functools

import torch
import triton
import triton.language as tl

# (forward, backward) launch shapes per width, tuned on H200 at Gemma 4's norms over 8k to 131k rows; a width's one
# entry is within 0.3 us of each of its shapes' best. ``waves``: backward programs per SM.
_TUNED = {
    2816: ({"BLOCK_M": 1, "num_warps": 4}, {"BLOCK_M": 1, "num_warps": 4, "NUM_STAGES": 3, "waves": 2}),
    512: ({"BLOCK_M": 4, "num_warps": 4}, {"BLOCK_M": 8, "num_warps": 2, "NUM_STAGES": 3, "waves": 2}),
    256: ({"BLOCK_M": 8, "num_warps": 2}, {"BLOCK_M": 32, "num_warps": 4, "NUM_STAGES": 3, "waves": 1}),
}
# The weight-gradient sum's [partials, columns] tile.
_SUM_PARTIALS, _SUM_COLUMNS = 64, 16
RMS_NORM_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# A call costs about 110 us more host time than torch's fused kernel, forward and backward (Python's autograd.Function
# and three launches), which a launch-bound step pays in full. On H200 the kernels save more than that on the GPU from
# 32768 rows at Gemma 4's widths.
MIN_ROWS = 32768

# (device index, width, input dtype, weight dtype) of every launch the warm-up compiled.
_warmed: set[tuple[int, int, torch.dtype, torch.dtype]] = set()


# A weight may be a view into FSDP2's gathered buffer, so its alignment selects no variant.
@triton.jit(do_not_specialize=["rows"], do_not_specialize_on_alignment=["weight"])
def _rms_norm_forward(
    x, weight, y, rstd, rows, eps, N: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr
):  # fmt: skip
    """``BLOCK_M`` rows per program into ``y``, and each row's reciprocal RMS into ``rstd`` for the backward."""
    row = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    col = tl.arange(0, BLOCK_N)
    mask = (row < rows)[:, None] & (col < N)[None, :]
    offset = row.to(tl.int64)[:, None] * N + col[None, :]
    value = tl.load(x + offset, mask=mask, other=0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(value * value, axis=1) / N + eps)
    out = value * inv_rms[:, None] * tl.load(weight + col, mask=col < N, other=0.0).to(tl.float32)[None, :]
    tl.store(y + offset, out.to(y.dtype.element_ty), mask=mask)
    tl.store(rstd + row, inv_rms, mask=row < rows)


@triton.jit(do_not_specialize=["rows"], do_not_specialize_on_alignment=["weight"])
def _rms_norm_backward(
    x, weight, grad_out, rstd, grad_x, partials, rows,
    N: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, WEIGHT_GRAD: tl.constexpr, NUM_STAGES: tl.constexpr,
):  # fmt: skip
    """A persistent grid over ``BLOCK_M``-row blocks: each block's input gradient, and under ``WEIGHT_GRAD`` the
    program's sum of ``grad_out * x_hat`` over its rows into its row of ``partials``."""
    program = tl.program_id(0)
    col = tl.arange(0, BLOCK_N)
    scale = tl.load(weight + col, mask=col < N, other=0.0).to(tl.float32)
    if WEIGHT_GRAD:
        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for start in tl.range(program * BLOCK_M, rows, tl.num_programs(0) * BLOCK_M, num_stages=NUM_STAGES):
        row = start + tl.arange(0, BLOCK_M)
        mask = (row < rows)[:, None] & (col < N)[None, :]
        offset = row.to(tl.int64)[:, None] * N + col[None, :]
        inv_rms = tl.load(rstd + row, mask=row < rows, other=0.0)
        x_hat = tl.load(x + offset, mask=mask, other=0.0).to(tl.float32) * inv_rms[:, None]
        grad = tl.load(grad_out + offset, mask=mask, other=0.0).to(tl.float32)
        if WEIGHT_GRAD:
            acc += grad * x_hat
        grad = grad * scale[None, :]
        mean = tl.sum(grad * x_hat, axis=1) / N
        tl.store(
            grad_x + offset, ((grad - x_hat * mean[:, None]) * inv_rms[:, None]).to(grad_x.dtype.element_ty), mask=mask
        )
    if WEIGHT_GRAD:
        tl.store(partials + program * N + col, tl.sum(acc, axis=0), mask=col < N)


@triton.jit(do_not_specialize=["programs"])
def _weight_grad_sum(partials, grad_weight, programs, N: tl.constexpr, BLOCK_P: tl.constexpr, BLOCK_C: tl.constexpr):
    """``BLOCK_C`` columns of the weight gradient per program: the column sums of the backward's fp32 partials."""
    col = tl.program_id(0) * BLOCK_C + tl.arange(0, BLOCK_C)
    acc = tl.zeros([BLOCK_P, BLOCK_C], dtype=tl.float32)
    for first in range(0, programs, BLOCK_P):
        part = first + tl.arange(0, BLOCK_P)
        mask = (part < programs)[:, None] & (col < N)[None, :]
        acc += tl.load(partials + part.to(tl.int64)[:, None] * N + col[None, :], mask=mask, other=0.0)
    tl.store(grad_weight + col, tl.sum(acc, axis=0).to(grad_weight.dtype.element_ty), mask=col < N)


def _launch_config(width: int) -> tuple[dict, dict]:
    tuned = _TUNED.get(width)
    if tuned is not None:
        return tuned
    block = triton.next_power_of_2(width)
    if block >= 2048:
        return {"BLOCK_M": 1, "num_warps": 8}, {"BLOCK_M": 1, "num_warps": 8, "NUM_STAGES": 2, "waves": 2}
    if block >= 512:
        return {"BLOCK_M": 8, "num_warps": 4}, {"BLOCK_M": 4, "num_warps": 4, "NUM_STAGES": 2, "waves": 4}
    return {"BLOCK_M": 16, "num_warps": 4}, {"BLOCK_M": 8, "num_warps": 4, "NUM_STAGES": 2, "waves": 4}


@functools.cache
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _rows_of(tensor: torch.Tensor, width: int) -> torch.Tensor:
    """``[rows, width]``, contiguous and 16-byte aligned: Triton specializes on a pointer's alignment, so a misaligned
    view would compile a new variant mid-run."""
    rows = tensor.reshape(-1, width).contiguous()
    return rows if rows.data_ptr() % 16 == 0 else rows.clone()


def supports_rms_norm(hidden_states: torch.Tensor, weight: torch.Tensor | None) -> bool:
    """A plain CUDA input of at least :data:`MIN_ROWS` rows and a plain weight, at a width and dtypes
    :func:`warm_rms_norm_kernels` compiled on its device: the kernels take no tensor subclass such as a DTensor, and no
    step compiles one."""
    return (
        type(hidden_states) is torch.Tensor
        and type(weight) in (torch.Tensor, torch.nn.Parameter)
        and hidden_states.is_cuda
        and hidden_states.numel() >= MIN_ROWS * hidden_states.shape[-1]
        and (hidden_states.device.index, hidden_states.shape[-1], hidden_states.dtype, weight.dtype) in _warmed
    )


class RMSNormFunction(torch.autograd.Function):
    """An input ``[..., N]`` and an ``[N]`` weight, at a width and dtypes :func:`warm_rms_norm_kernels` compiled;
    returns the input's shape and dtype. The weight gradient comes back in the weight's dtype, and only when it is
    needed."""

    @staticmethod
    def forward(ctx, hidden_states: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        width = hidden_states.shape[-1]
        x = _rows_of(hidden_states, width)
        rows = x.shape[0]
        # The input's shape, not a view of ``x``: a view a Function returns cannot be modified in place.
        y = torch.empty(hidden_states.shape, dtype=x.dtype, device=x.device)
        rstd = torch.empty(rows, dtype=torch.float32, device=x.device)
        config, _ = _launch_config(width)
        _rms_norm_forward[(triton.cdiv(rows, config["BLOCK_M"]),)](
            x, weight, y, rstd, rows, eps,
            N=width, BLOCK_N=triton.next_power_of_2(width), BLOCK_M=config["BLOCK_M"], num_warps=config["num_warps"],
        )  # fmt: skip
        ctx.save_for_backward(x, weight, rstd)
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight, rstd = ctx.saved_tensors
        rows, width = x.shape
        _, config = _launch_config(width)
        programs = max(1, min(triton.cdiv(rows, config["BLOCK_M"]), _sm_count(x.device.index) * config["waves"]))
        weight_grad = ctx.needs_input_grad[1]
        grad_x = torch.empty(grad_out.shape, dtype=x.dtype, device=x.device)
        partials = torch.empty(programs, width, dtype=torch.float32, device=x.device) if weight_grad else rstd
        _rms_norm_backward[(programs,)](
            x, weight, _rows_of(grad_out, width), rstd, grad_x, partials, rows,
            N=width, BLOCK_N=triton.next_power_of_2(width), BLOCK_M=config["BLOCK_M"], WEIGHT_GRAD=weight_grad,
            NUM_STAGES=config["NUM_STAGES"], num_warps=config["num_warps"],
        )  # fmt: skip
        grad_weight = None
        if weight_grad:
            grad_weight = torch.empty_like(weight)
            _weight_grad_sum[(triton.cdiv(width, _SUM_COLUMNS),)](
                partials, grad_weight, programs, N=width, BLOCK_P=_SUM_PARTIALS, BLOCK_C=_SUM_COLUMNS, num_warps=4
            )
        return grad_x, grad_weight, None


def warm_rms_norm_kernels(device: torch.device, width: int, dtype: torch.dtype) -> None:
    """Compile every launch at ``width`` for a ``dtype`` input and weight, forward and backward, with the weight trained
    and frozen, which :func:`supports_rms_norm` then takes. Rank-local."""
    x = torch.zeros(16, width, device=device, dtype=dtype, requires_grad=True)
    for weight in (torch.ones(width, device=device, dtype=dtype, requires_grad=trained) for trained in (True, False)):
        RMSNormFunction.apply(x, weight, 1e-6).sum().backward()
    _warmed.add((x.device.index, width, dtype, dtype))
