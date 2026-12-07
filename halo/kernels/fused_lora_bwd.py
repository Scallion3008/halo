"""Vectorized Triton in-place ``dx_base += dx_lora * mask * inv_keep_p`` for LoRA backward."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _add_masked_scale_inplace_kernel(
    dx_base_ptr,
    dx_lora_ptr,
    mask_ptr,
    n_elements,
    inv_keep_p,
    BLOCK_SIZE: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if EVEN_N:
        base = tl.load(dx_base_ptr + offs).to(tl.float32)
        lora = tl.load(dx_lora_ptr + offs).to(tl.float32)
        keep = tl.load(mask_ptr + offs).to(tl.float32)
        out = base + lora * keep * inv_keep_p
        tl.store(dx_base_ptr + offs, out.to(dx_base_ptr.dtype.element_ty))
    else:
        m = offs < n_elements
        base = tl.load(dx_base_ptr + offs, mask=m, other=0.0).to(tl.float32)
        lora = tl.load(dx_lora_ptr + offs, mask=m, other=0.0).to(tl.float32)
        keep = tl.load(mask_ptr + offs, mask=m, other=0).to(tl.float32)
        out = base + lora * keep * inv_keep_p
        tl.store(dx_base_ptr + offs, out.to(dx_base_ptr.dtype.element_ty), mask=m)


def fused_add_masked_scale_(
    dx_base: torch.Tensor,
    dx_lora: torch.Tensor,
    mask: torch.Tensor,
    inv_keep_p: float,
) -> torch.Tensor:
    """Fuse ``dx_base += dx_lora * mask * inv_keep_p`` in one vectorized Triton pass."""
    n_elements = dx_base.numel()
    block_size = 2048
    grid = (triton.cdiv(n_elements, block_size),)
    _add_masked_scale_inplace_kernel[grid](
        dx_base,
        dx_lora,
        mask,
        n_elements,
        float(inv_keep_p),
        BLOCK_SIZE=block_size,
        EVEN_N=(n_elements % block_size == 0),
        num_warps=8,
    )
    return dx_base
