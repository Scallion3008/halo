"""Sync-free integer histograms for MoE routing. ``torch.bincount`` sizes its output from the largest index, so CUDA
reads that value back to the host, a full device sync per MoE layer per forward."""

from __future__ import annotations

import torch

# Cached 0-d unit tensors per (device, dtype) so unweighted bincounts expand a scalar instead of allocating ones_like.
_unit_scalars: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _unit_scalar(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if torch.compiler.is_compiling() or device.type == "meta":
        return torch.ones((), dtype=dtype, device=device)
    key = (device, dtype)
    scalar = _unit_scalars.get(key)
    if scalar is None:
        scalar = torch.ones((), dtype=dtype, device=device)
        _unit_scalars[key] = scalar
    return scalar


def _scatter_bincount_into(
    target: torch.Tensor, flat: torch.Tensor, *, weights: torch.Tensor | None = None
) -> torch.Tensor:
    occurrences = (
        _unit_scalar(flat.device, target.dtype).expand(flat.shape)
        if weights is None
        else weights.reshape(-1).to(target.dtype)
    )
    target.scatter_add_(0, flat, occurrences)
    return target


def sync_free_bincount(
    indices: torch.Tensor, size: int, *, dtype: torch.dtype = torch.float32, weights: torch.Tensor | None = None
) -> torch.Tensor:
    """The caller filters out-of-range values, which ``scatter_add_`` would write out of bounds. ``dtype`` is fp32
    where counts feed metric math, int64 where they become offsets (integer adds are exactly associative)."""
    flat = indices.reshape(-1)
    if flat.dtype != torch.long:
        flat = flat.long()
    counts = torch.zeros(size, dtype=dtype, device=flat.device)
    if flat.numel() == 0:
        return counts
    return _scatter_bincount_into(counts, flat, weights=weights)


def accumulate_bincount(
    counter: torch.Tensor | None, indices: torch.Tensor, size: int, *, weights: torch.Tensor | None = None
) -> torch.Tensor:
    """``counter`` is ``None`` until the first forward that routes and is added into in place afterwards."""
    if counter is None:
        return sync_free_bincount(indices, size, weights=weights)
    flat = indices.reshape(-1)
    if flat.numel() == 0:
        return counter
    if flat.dtype != torch.long:
        flat = flat.long()
    return _scatter_bincount_into(counter, flat, weights=weights)
