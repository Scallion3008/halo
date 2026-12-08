"""FA3 without the Python stack above its kernels. transformers' flash interface reaches ``flash_attn_3::fwd`` through
its kwargs processing, FA3's autograd Function and a ``torch.library`` custom op (autograd, redispatch, dynamo-disable
and aliasing layers), and its backward the same way: 541 us of host time per call forward and backward at
gpt-oss-20b's 1k-token shape, against 367 us here, at 24 calls a step. :func:`fa3_direct_attention` calls the two C++
ops with the arguments that stack hands them, so every kernel and its inputs stay as they were; any call outside the
plain causal training shapes takes the stock interface."""

from __future__ import annotations

import torch
from transformers.integrations import flash_attention as flash_integration
from transformers.modeling_utils import AttentionInterface

from halo.models.attention.selection import flash_attention_deterministic

FA3_IMPLEMENTATION = "flash_attention_3"
# The interface the direct path stands in for and falls back to.
_STOCK_FLASH_ATTENTION = flash_integration.flash_attention_forward

# Keywords that move transformers' flash path off the plain dense or varlen call: a paged cache, an explicit seqlen
# (which would clash with the varlen set's) or a request for the probabilities.
_STOCK_ONLY_KWARGS = ("block_table", "k_cache", "v_cache", "cache_seqlens", "max_seqlen_q", "max_seqlen_k")
_VARLEN_KWARGS = ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k")


def _maybe_contiguous(x: torch.Tensor | None) -> torch.Tensor | None:
    """FA3's own rule: a copy only where the last dim is strided."""
    return x.contiguous() if x is not None and x.stride(-1) != 1 else x


def _fa3_forward(q, k, v, cu_q, cu_k, max_q, max_k, scale, causal, window_left, window_right):
    """``flash_attn_3::_flash_attn_forward`` as FA3's dense and varlen Functions call it, minus the custom op."""
    q, k = _maybe_contiguous(q), _maybe_contiguous(k)
    v = v.contiguous() if v.stride(-1) != 1 and v.stride(-3) != 1 else v
    cu_q, cu_k = _maybe_contiguous(cu_q), _maybe_contiguous(cu_k)
    out, softmax_lse, *_ = torch.ops.flash_attn_3.fwd.default(
        q, k, v,
        None, None, None, None,  # k_new, v_new, qv, out
        cu_q, cu_k, None,  # cu_seqlens_q/k/k_new
        None, None,  # seqused_q/k
        max_q, max_k,
        None, None, None,  # page_table, kv_batch_idx, leftpad_k
        None, None, None,  # rotary_cos/sin, seqlens_rotary
        None, None, None,  # q/k/v_descale
        scale, causal, window_left, window_right,
        0, 0.0,  # attention_chunk, softcap
        True, None,  # rotary_interleaved, scheduler_metadata
        1, None, 0,  # num_splits, pack_gqa, sm_margin
    )  # fmt: skip
    return out, softmax_lse


class _FA3Direct(torch.autograd.Function):
    """FA3's ``FlashAttnFunc``/``FlashAttnVarlenFunc`` with the C++ ops called in place of the custom ops; the saved
    tensors, the gradient buffers and the kernels' arguments are theirs."""

    @staticmethod
    def forward(ctx, q, k, v, cu_q, cu_k, max_q, max_k, scale, causal, window_left, window_right, deterministic):
        out, softmax_lse = _fa3_forward(q, k, v, cu_q, cu_k, max_q, max_k, scale, causal, window_left, window_right)
        ctx.save_for_backward(q, k, v, out, softmax_lse, cu_q, cu_k)
        ctx.max_q, ctx.max_k, ctx.scale, ctx.causal = max_q, max_k, scale, causal
        ctx.window_left, ctx.window_right, ctx.deterministic = window_left, window_right, deterministic
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, softmax_lse, cu_q, cu_k = ctx.saved_tensors
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        torch.ops.flash_attn_3.bwd.default(
            _maybe_contiguous(dout), _maybe_contiguous(q), _maybe_contiguous(k), _maybe_contiguous(v),
            _maybe_contiguous(out), softmax_lse, dq, dk, dv,
            cu_q, cu_k, None, None,  # cu_seqlens_q/k, seqused_q/k
            ctx.max_q, ctx.max_k, ctx.scale, ctx.causal, ctx.window_left, ctx.window_right,
            0.0, ctx.deterministic, 0,  # softcap, deterministic, sm_margin
        )  # fmt: skip
        return dq, dk, dv, None, None, None, None, None, None, None, None, None


def fa3_direct_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    sliding_window: int | None = None,
    softcap: float | None = None,
    is_causal: bool | None = None,
    s_aux: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """transformers' ``flash_attention_forward`` for FA3 on a call without a padding mask: the varlen kernel over a
    handed-over varlen set, else the dense kernel. A call whose position_ids transformers would probe for packed
    documents, a padded, paged, softcapped, dropout, fp32 or mixed-width call takes the stock interface. FA3 takes no
    sink (``s_aux``), as the stock path drops it too."""
    varlen = [kwargs.get(name) for name in _VARLEN_KWARGS]
    has_varlen = all(x is not None for x in varlen)
    batch_size, seq_len = query.shape[0], query.shape[2]
    if (
        attention_mask is not None
        or torch.compiler.is_compiling()
        or softcap is not None
        or dropout != 0.0
        or kwargs.get("output_attentions", False)
        or any(kwargs.get(name) is not None for name in _STOCK_ONLY_KWARGS)
        or query.dtype == torch.float32
        or not (query.dtype == key.dtype == value.dtype)
        or query.shape[-1] != value.shape[-1]
        or 0 in query.shape
        or (has_varlen and not (isinstance(varlen[2], int) and isinstance(varlen[3], int)))
        # transformers' packed-row probe: a batch of one row with position_ids and no varlen set.
        or (not has_varlen and kwargs.get("position_ids") is not None and batch_size == 1 and seq_len != 1)
    ):
        return _STOCK_FLASH_ATTENTION(
            module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, sliding_window=sliding_window,
            softcap=softcap, is_causal=is_causal, s_aux=s_aux, **kwargs,
        )  # fmt: skip
    causal = is_causal if is_causal is not None else module.is_causal
    # flash_attention_forward's top-left rule, which FA3 builds leave off.
    causal = causal and not (flash_integration._use_top_left_mask and seq_len == 1)
    q, k, v = query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
    window = (-1, -1)
    if sliding_window is not None and k.size(1) > sliding_window:
        window = (sliding_window - 1, sliding_window - 1)
    deterministic = kwargs.get("deterministic")
    if deterministic is None:
        deterministic = flash_attention_deterministic()
    # FA3's Functions' default scale.
    scale = scaling if scaling is not None else query.shape[-1] ** (-0.5)
    if has_varlen:
        cu_q, cu_k, max_q, max_k = varlen
        q, k, v = (x.reshape(-1, *x.shape[-2:]) for x in (q, k, v))
        out = _FA3Direct.apply(q, k, v, cu_q, cu_k, max_q, max_k, scale, causal, *window, deterministic)
        return out.view(batch_size, -1, *out.shape[-2:]), None
    return _FA3Direct.apply(q, k, v, None, None, None, None, scale, causal, *window, deterministic), None


def fa3_direct_available() -> bool:
    """FA3's CUDA build is what transformers' ``flash_attention_3`` runs: its interface over ``torch.ops.flash_attn_3``
    (not the ROCm Triton port), with the two ops this module calls."""
    try:
        import flash_attn_interface  # noqa: PLC0415
    except ImportError:
        return False
    ops = getattr(torch.ops, "flash_attn_3", None)
    return (
        ops is not None
        and getattr(flash_attn_interface, "flash_attn_3_gpu", None) is ops
        and hasattr(ops, "fwd")
        and hasattr(ops, "bwd")
    )


def ensure_fa3_direct_interface() -> bool:
    """Idempotent; returns whether this call registered :func:`fa3_direct_attention` as transformers' process-wide
    ``flash_attention_3``. An entry other than the stock one stays, as does a build without FA3's CUDA ops."""
    mapping = AttentionInterface._global_mapping
    if mapping.get(FA3_IMPLEMENTATION) is not _STOCK_FLASH_ATTENTION or not fa3_direct_available():
        return False
    AttentionInterface.register(FA3_IMPLEMENTATION, fa3_direct_attention)
    return True
