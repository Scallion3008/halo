"""Sync-free integer histograms for MoE routing. ``torch.bincount`` sizes its output from the largest index, so CUDA
reads that value back to the host, a full device sync per MoE layer per forward."""

from __future__ import annotations

import functools

import torch


def sync_free_bincount(
    indices: torch.Tensor, size: int, *, dtype: torch.dtype = torch.float32, weights: torch.Tensor | None = None
) -> torch.Tensor:
    """The caller filters out-of-range values, which ``scatter_add_`` would write out of bounds. ``dtype`` is fp32
    where counts feed metric math, int64 where they become offsets (integer adds are exactly associative)."""
    return bincount_into(torch.zeros(size, dtype=dtype, device=indices.device), indices, weights=weights)


def bincount_into(counts: torch.Tensor, indices: torch.Tensor, *, weights: torch.Tensor | None = None) -> torch.Tensor:
    """Add the histogram of ``indices`` into ``counts`` in place, the one ``scatter_add_`` of :func:`sync_free_bincount`:
    into a zeroed ``counts`` it is that histogram."""
    flat = indices.flatten().long()
    # A broadcast one, not a ones tensor per call: every slot adds exactly 1 either way.
    occurrences = _one(counts.dtype, flat.device).expand(flat.shape) if weights is None else weights.flatten()
    return counts.scatter_add_(0, flat, occurrences.to(counts.dtype))


def bincount_rows_into(counts: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Add the histogram of each row of ``indices`` ``[rows, n]`` into that row of ``counts`` ``[rows, size]`` in place,
    one ``scatter_add_`` for every row: per row the adds :func:`bincount_into` makes."""
    index = indices.long()
    return counts.scatter_add_(1, index, _one(counts.dtype, index.device).expand(index.shape))


@functools.cache
def _one(dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """A normal tensor even when first asked for under inference mode."""
    with torch.inference_mode(False):
        return torch.ones((), dtype=dtype, device=device)


def accumulate_bincount(
    counter: torch.Tensor | None, indices: torch.Tensor, size: int, *, weights: torch.Tensor | None = None
) -> torch.Tensor:
    """``counter`` is ``None`` until the first forward that routes and is added into in place afterwards."""
    counts = sync_free_bincount(indices, size, weights=weights)
    return counts if counter is None else counter.add_(counts)
