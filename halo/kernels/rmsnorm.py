"""Blackwell CuTe-DSL RMSNorm dispatch (via pre-installed ``quack.rmsnorm``) for Gemma-mode RMSNorms, falling back
cleanly to ``torch.nn.functional.rms_norm`` on small shapes, weightless/frozen norms, and non-Blackwell devices."""

from __future__ import annotations

import functools
from collections.abc import Callable

import torch
import torch.nn.functional as F

from halo.env import env_flag
from halo.hardware import is_blackwell_gpu

_QUACK_SUPPORTED_ACT_DTYPES = frozenset({torch.bfloat16, torch.float16})
_QUACK_SUPPORTED_WEIGHT_DTYPES = frozenset({torch.bfloat16, torch.float16, torch.float32})

# Tuned on B300 (148 SMs): PyTorch's GammaBetaBackward launches 88 CTAs (0.30 waves), whereas quack's persistent
# 148-CTA backward has ~90 us fixed launch overhead. Below these floors F.rms_norm is faster (zero 1k*1 regression).
_QUACK_MIN_NUMEL = 24_000_000
_QUACK_SMALL_HEAD_MIN_ROWS = 32_768
_QUACK_SMALL_HEAD_MIN_NUMEL = 8_000_000


def quack_rms_norm_enabled() -> bool:
    """Whether Blackwell ``quack.rmsnorm`` dispatch is enabled (``HALO_QUACK_RMSNORM``, default on)."""
    return env_flag("HALO_QUACK_RMSNORM", True)


@functools.lru_cache(maxsize=1)
def _is_blackwell_cuda() -> bool:
    return is_blackwell_gpu()


@functools.lru_cache(maxsize=1)
def _load_quack_rmsnorm() -> Callable | None:
    try:
        from quack.rmsnorm import rmsnorm  # noqa: PLC0415 - optional Blackwell dependency
    except ImportError:
        return None
    return rmsnorm


def _should_use_quack(hidden_states: torch.Tensor, weight: torch.Tensor | None) -> bool:
    # Fast-path out before env/device checks so small shapes (e.g. 1k*1) pay negligible Python overhead.
    if weight is None or not hidden_states.is_cuda:
        return False
    numel = hidden_states.numel()
    if numel < _QUACK_SMALL_HEAD_MIN_NUMEL:
        return False
    if (
        hidden_states.dtype not in _QUACK_SUPPORTED_ACT_DTYPES
        or weight.dtype not in _QUACK_SUPPORTED_WEIGHT_DTYPES
        or weight.ndim != 1
        or weight.shape[0] != hidden_states.shape[-1]
        or not _is_blackwell_cuda()
        or not quack_rms_norm_enabled()
    ):
        return False

    grad_active = torch.is_grad_enabled() and (hidden_states.requires_grad or weight.requires_grad)
    if grad_active:
        # When weight is frozen (e.g. LoRA), PyTorch skips GammaBetaBackward and stays faster than quack.
        if not weight.requires_grad:
            return False
        rows = numel // hidden_states.shape[-1]
        return numel >= _QUACK_MIN_NUMEL or rows >= _QUACK_SMALL_HEAD_MIN_ROWS

    # Forward-only (eval / grad-checkpoint outer pass): quack is ~1.3x faster at large hidden sizes.
    return numel >= _QUACK_MIN_NUMEL


def rms_norm_gemma(hidden_states: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """``x * rsqrt(mean(x^2) + eps) * w`` with fp32 statistics and fp32 weight multiply (Gemma casting mode).

    Routes large Blackwell (SM100+) weighted norms through ``quack.rmsnorm`` to avoid PyTorch's 88-CTA
    ``GammaBetaBackward`` bottleneck; all other shapes, dtypes, and devices run ``F.rms_norm``.
    """
    if _should_use_quack(hidden_states, weight):
        quack_fn = _load_quack_rmsnorm()
        if quack_fn is not None:
            return quack_fn(hidden_states, weight, eps=eps)

    shape = (hidden_states.shape[-1],)
    if weight is not None and weight.dtype != hidden_states.dtype:
        return F.rms_norm(hidden_states.float(), shape, weight.float(), eps).type_as(hidden_states)
    return F.rms_norm(hidden_states, shape, weight, eps)
