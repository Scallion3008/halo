"""Whether a batch's 2D padding mask pads anything, read ahead of the forward. transformers' flash mask
(``flash_attention_mask``) reads ``mask.all()`` back in each mask builder at the top of the forward, where the read
waits for the parameter all-gathers FSDP's root pre-forward has just queued: ~3.5 ms of host time per gpt-oss step at
1k tokens. :func:`queue_padding_read` queues the same reduction and its copy to host before the forward; the flash mask
then waits for that copy alone and answers as the read it replaces."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Mapping

import torch
from transformers import masking_utils

_READ_ATTR = "_halo_padding_read"
_STOCK_FLASH_MASK = masking_utils.flash_attention_mask


def _queued_read(mask: torch.Tensor) -> bool | None:
    """``bool(mask.all())`` from a read queued for this mask at its current version, else ``None``."""
    read = getattr(mask, _READ_ATTR, None)
    if read is None or read[0] != mask._version:
        return None
    read[2].synchronize()
    return bool(read[1])


@functools.wraps(_STOCK_FLASH_MASK)
def flash_attention_mask(
    batch_size,
    q_length,
    kv_length,
    q_offset=0,
    kv_offset=0,
    mask_function=masking_utils.causal_mask_function,
    attention_mask=None,
    **kwargs,
):
    if attention_mask is not None and attention_mask.shape[1] >= kv_length:
        pads_nothing = _queued_read(attention_mask)
        # The stock rule: no mask where the last kv_length columns pad nothing, else those columns.
        if pads_nothing:
            return None
        if pads_nothing is False and attention_mask.shape[1] == kv_length:
            return attention_mask[:, -kv_length:]
    return _STOCK_FLASH_MASK(
        batch_size,
        q_length,
        kv_length,
        q_offset=q_offset,
        kv_offset=kv_offset,
        mask_function=mask_function,
        attention_mask=attention_mask,
        **kwargs,
    )


def queue_padding_read(inputs, config) -> None:
    """Queue ``inputs["attention_mask"].all()`` and its copy to pinned host memory on the current stream, for a 2D CUDA
    mask that a model masking through :func:`flash_attention_mask` will read; nothing waits here."""
    mask = inputs.get("attention_mask") if isinstance(inputs, Mapping) else None
    impl = getattr(config, "_attn_implementation", None)
    if (
        not isinstance(mask, torch.Tensor)
        or mask.dim() != 2
        or not mask.is_cuda
        or mask.is_inference()
        or masking_utils.ALL_MASK_ATTENTION_FUNCTIONS._global_mapping.get(impl) is not flash_attention_mask
    ):
        return
    flag = torch.empty((), dtype=torch.bool, pin_memory=True)
    flag.copy_(mask.all(), non_blocking=True)
    copied = torch.cuda.Event()
    copied.record()
    setattr(mask, _READ_ATTR, (mask._version, flag, copied))


def hand_on_padding_read(attention_mask, converted) -> None:
    """Carry a read queued for a 2D mask over to the bool copy transformers' mask preprocessing builds of it, which is
    the mask elementwise (nonzero is True) and so pads exactly where it does."""
    read = getattr(attention_mask, _READ_ATTR, None)
    if read is not None and read[0] == attention_mask._version and isinstance(converted, torch.Tensor):
        setattr(converted, _READ_ATTR, (converted._version, *read[1:]))


def patch_transformers_flash_mask_padding_read() -> None:
    """Idempotent. :func:`flash_attention_mask` in place of transformers' for every label that maps to it; the reads
    reach it through ``patch_transformers_packed_sequence_probe``'s preprocessing, which hands them on."""
    expected = [
        (p.name, p.default) for p in inspect.signature(flash_attention_mask, follow_wrapped=False).parameters.values()
    ]
    found = [(p.name, p.default) for p in inspect.signature(_STOCK_FLASH_MASK).parameters.values()]
    if found != expected or masking_utils.flash_attention_mask not in (_STOCK_FLASH_MASK, flash_attention_mask):
        raise RuntimeError(
            f"transformers' flash_attention_mask takes ({', '.join(name for name, _ in found)}) or was replaced, so "
            f"the padding read cannot stand in for it; update padding_mask_read.flash_attention_mask."
        )
    masking_utils.flash_attention_mask = flash_attention_mask
    mapping = masking_utils.ALL_MASK_ATTENTION_FUNCTIONS._global_mapping
    for label, mask_interface in list(mapping.items()):
        if mask_interface is _STOCK_FLASH_MASK:
            mapping[label] = flash_attention_mask
