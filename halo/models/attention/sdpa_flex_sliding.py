"""The ``sdpa_flex_sliding`` attention: wide-head global layers on Halo's wide-head kernels or chunked matmul attention
on Hopper, off Hopper on Triton split-head FlashAttention, else on matmul or per-document mem-efficient attention;
sliding-window layers on FA3 varlen on Hopper; masked causal and sliding-window layers on Triton, FA2 or compiled
FlexAttention; and everything else on ``sdpa``."""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable, Iterator
from typing import Any, NamedTuple

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.flex_attention import BlockMask, flex_attention
from transformers.masking_utils import (
    ALL_MASK_ATTENTION_FUNCTIONS,
    _ignore_causal_mask_sdpa,
    causal_mask_function,
    is_tracing,
    prepare_padding_mask,
    sdpa_mask,
)
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import env_flag, env_pinned, env_str
from halo.hardware import is_blackwell_gpu, is_hopper_gpu
from halo.kernels.cute_attention import (
    _cute_attention_unchecked,
    _cute_stack_available,
    _use_hd256_fused_bwd,
    cute_attention,
    cute_attention_unsupported,
    warm_cute_attention_kernels,
)
from halo.kernels.cute_d512_mla import (
    cute_d512_gemma4_mla_attention,
    cute_d512_mla_unsupported,
    warm_cute_d512_mla_kernels,
)
from halo.kernels.fp32_matmul import bmm_fp32, to_autocast_dtype, wide_dtype
from halo.kernels.jit_cache import ensure_fa4_kernel_cache_env
from halo.kernels.split_head_attention import (
    SUPPORTED_DTYPES as SPLIT_HEAD_DTYPES,
)
from halo.kernels.split_head_attention import (
    split_head_attention,
    split_head_unsupported,
    warm_split_head_kernels,
)
from halo.kernels.wide_head_attention import (
    MAX_SEQ,
    WideHeadCausalAttention,
    supports_wide_head_causal_attention,
)
from halo.log import warn_once
from halo.models.attention.backend_setup import (
    _FA4_QUERY_TILE_ROWS,
    FA4_BWD_PACK_GQA_ENV,
    WARMUP_MIN_SEQ_LEN,
    _fa4_bwd_pack_gqa_choices,
)
from halo.models.attention.gpt_oss_sinks import uses_gpt_oss_sinks
from halo.models.attention.layout import AttentionCall, attention_call, attention_calls, has_sliding_window_layers
from halo.models.attention.selection import (
    FLASH_MAX_HEAD_DIM,
    declared_model_class,
    effective_attn_implementation,
    flash_attention_deterministic,
    flash_kernel,
    has_attention_logit_softcap,
    has_head_dim_beyond_flash,
)

logger = logging.getLogger(__name__)

SDPA_FLEX_SLIDING = "sdpa_flex_sliding"

# A call carrying any of these keeps SDPA.
_SDPA_ONLY_KWARGS = ("s_aux", "softcap", "position_bias")

# Saved for backward per score: the fp32 softmax output and the 16-bit weights.
_SAVED_BYTES_PER_SCORE = 6
# 16 heads at 4,096 tokens per row; past it a global layer moves to mem-efficient SDPA.
MATMUL_GLOBAL_BUDGET_BYTES = 2 * 2**30
# Query rows per step of the chunked causal path; 512 measured fastest on H200 at Gemma 4's global shape, 4k-32k.
CHUNKED_CAUSAL_QUERY_ROWS = 512
# Batch rows x tokens below which matmul attention beats the wide-head kernels on H200 (1 x 1,024: 0.73 against 0.89 ms
# forward and backward at Gemma 4's global shape; 1 x 2,048: 2.51 against 1.48).
WIDE_HEAD_MIN_ROWS = 2048
# Batch rows x tokens below which sliding layers keep FlexAttention, whose rounding the base trains with. A step of so
# few tokens amplifies any other: at 1 x 1,024 FA3's moved Gemma 4's step-2 loss 4.8% on H200, where the same code
# scatters 0.3%.
FA3_SLIDING_MIN_ROWS = 2048

# Tuned on Gemma 4's head_dim-256 sliding layers on SM100+. A length-dependent choice would be a guard the compiled
# kernel recompiles on.
_SM100_SLIDING_KERNEL_OPTIONS = {
    "BLOCK_M": 128,
    "BLOCK_N": 64,
    "BLOCK_M1": 32,
    "BLOCK_N1": 64,
    "BLOCK_M2": 64,
    "BLOCK_N2": 32,
    "num_warps": 8,
    "num_stages": 2,
}
_TUNED_HEAD_DIM = 256

# FlexAttention's block-sparsity tile.
_TILE = 128
# The narrowest query/key or value head Inductor's FlexAttention kernel takes (``tl.dot``'s minimum); a narrower
# one keeps SDPA, as a head wider than FLASH_MAX_HEAD_DIM does.
FLEX_MIN_HEAD_DIM = 16
# Query rows of a dense mask reduced to key runs per pass, to bound the temporaries.
_INTERVAL_ROWS = 256

# On the dense mask (empty for a mask SDPA serves), so every layer of a forward shares them and they are freed with it.
_KEY_INTERVALS_ATTR = "_flex_sliding_key_intervals"
_BLOCK_MASKS_ATTR = "_flex_sliding_block_masks"
_DOCUMENTS_ATTR = "_flex_sliding_documents"
_WINDOW_DOCUMENTS_ATTR = "_flex_sliding_window_documents"
_LAZY_BASE_LAYOUT_ATTR = "_flex_sliding_lazy_base_layout"
# ``custom_mask_type`` of the mem-efficient kernel: causal from each document's first query and key.
_CAUSAL_FROM_TOP_LEFT = 1
_WIDE_HEAD_BACKENDS = frozenset({"auto", "cute", "triton", "legacy"})
_SLIDING_BACKENDS = frozenset({"auto", "cute", "flex", "triton", "fa2"})
# Head widths served by FA4's SM100 windowless causal CuTe kernel when ``seq_len <= sliding_window``.
_FA4_SHORT_CAUSAL_HEAD_DIMS = frozenset({128, 256})
# Minimum B * S tokens before routing wide-head global calls to CuTe/tcgen05 over cuBLAS matmul (keeps tiny 1k×1 on
# cuBLAS matmul while capturing CuTe's 3-5× speedup from 1k×16 / 2k×1 / 4k×1 upward).
_CUTE_GLOBAL_MIN_TOKENS = 2048

# Every call has one shape family per attention signature (one padded row, a block mask, autocast off, all
# inputs requiring grad or none), so it compiles twice, a training and a forward-only graph, both at warm-up.
_compiled_flex = torch.compile(flex_attention, dynamic=True)

# The deterministic-algorithms mode the warm-up compiled under, ``None`` in a process that ran none.
_warmed_deterministic: bool | None = None

_warned_unwarmed_calls: set[tuple] = set()
_warned_env_values: set[tuple] = set()

_ORIG_IS_BLACKWELL_GPU = is_blackwell_gpu
_ORIG_IS_HOPPER_GPU = is_hopper_gpu
_ORIG_CUTE_ATTENTION = cute_attention
_SINGLE_DOC_CU_SEQLENS_CACHE: dict[tuple[int, int, torch.device], torch.Tensor] = {}
_SINGLE_DOC_CU_SEQLENS_CACHE_MAX = 64
_LAZY_MASK_BASE_CACHE: dict[torch.device, torch.Tensor] = {}


@functools.lru_cache(maxsize=16)
def _cached_sm_major(device_index: int) -> int:
    return torch.cuda.get_device_capability(device_index)[0]


def _is_blackwell_fast(device: torch.device | None = None) -> bool:
    if is_blackwell_gpu is not _ORIG_IS_BLACKWELL_GPU:
        return is_blackwell_gpu()
    if device is not None and device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        return _cached_sm_major(idx) >= 10
    return torch.cuda.is_available() and _cached_sm_major(torch.cuda.current_device()) >= 10


def _is_hopper_fast(device: torch.device | None = None) -> bool:
    if is_hopper_gpu is not _ORIG_IS_HOPPER_GPU:
        return is_hopper_gpu()
    if device is not None and device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        return _cached_sm_major(idx) == 9
    return torch.cuda.is_available() and _cached_sm_major(torch.cuda.current_device()) == 9


def _cached_single_doc_cu_seqlens(batch: int, seq: int, device: torch.device) -> torch.Tensor:
    key = (batch, seq, device)
    cu = _SINGLE_DOC_CU_SEQLENS_CACHE.get(key)
    if cu is None:
        cu = torch.arange(0, (batch + 1) * seq, seq, dtype=torch.int32, device=device)
        if len(_SINGLE_DOC_CU_SEQLENS_CACHE) >= _SINGLE_DOC_CU_SEQLENS_CACHE_MAX:
            _SINGLE_DOC_CU_SEQLENS_CACHE.clear()
        _SINGLE_DOC_CU_SEQLENS_CACHE[key] = cu
    return cu


def _call_without_autocast(fn: Callable, autocast_on: bool, device_type: str, *args, **kwargs):
    if autocast_on:
        with torch.autocast(device_type, enabled=False):
            return fn(*args, **kwargs)
    return fn(*args, **kwargs)


def _call_cute_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scale: float,
    window_size: int | None,
    cu_seqlens: torch.Tensor | None,
    max_seqlen: int | None,
    autocast_on: bool,
) -> torch.Tensor:
    fn = _cute_attention_unchecked if cute_attention is _ORIG_CUTE_ATTENTION else cute_attention
    return _call_without_autocast(
        fn,
        autocast_on,
        query.device.type,
        query,
        key,
        value,
        scale=scale,
        window_size=window_size,
        cu_seqlens=cu_seqlens,
        max_seqlen=max_seqlen,
    )


class _DocumentLayout(NamedTuple):
    cu_seqlens: torch.Tensor
    max_len: int
    single_doc_per_row: bool


class _CausalMaskSpec(NamedTuple):
    sliding_window: int | None
    packed_sequence_mask: torch.Tensor | None
    from_vmap_vision_overlay: bool = False


_LAZY_MASK_METADATA_FUNCS = frozenset(
    {
        torch.Tensor.shape.__get__,
        torch.Tensor.dtype.__get__,
        torch.Tensor.device.__get__,
        torch.Tensor.ndim.__get__,
        torch.Tensor.requires_grad.__get__,
        torch.Tensor.requires_grad.__set__,
        torch.Tensor.is_leaf.__get__,
        torch.Tensor.grad_fn.__get__,
        torch.Tensor.grad.__get__,
        torch.Tensor.retains_grad.__get__,
        torch.Tensor.layout.__get__,
        torch.Tensor._version.__get__,
        torch.Tensor.is_cuda.__get__,
        torch.Tensor.is_cpu.__get__,
        torch.Tensor.is_meta.__get__,
        torch.Tensor.is_quantized.__get__,
        torch.Tensor.is_sparse.__get__,
        torch.Tensor.is_nested.__get__,
        torch.Tensor.size,
        torch.Tensor.dim,
        torch.Tensor.numel,
        torch.Tensor.nelement,
        torch.Tensor.element_size,
        torch.Tensor.get_device,
        torch.Tensor.is_contiguous,
        torch.Tensor.is_floating_point,
        torch.Tensor.is_complex,
        torch.Tensor.is_signed,
        torch.Tensor.is_inference,
        torch.Tensor.is_conj,
        torch.Tensor.is_neg,
        torch.Tensor.is_pinned,
        torch.Tensor.stride,
        torch.Tensor.storage_offset,
        torch.Tensor.record_stream,
        # Module-level metadata predicates (e.g. FSDP2 _cast_fp_tensor calls torch.is_floating_point(x)).
        torch.is_floating_point,
        torch.is_complex,
        torch.is_signed,
        torch.is_conj,
        torch.is_neg,
        torch.is_inference,
        torch.numel,
    }
)


def lazy_causal_mask_enabled() -> bool:
    """Whether ``sdpa_flex_sliding`` represents pure causal, sliding-window, and packed-document masks lazily without
    materializing the ``O(B * S^2)`` dense boolean tensor unless a fallback path needs it
    (``HALO_LAZY_CAUSAL_MASK``, default on)."""
    return env_flag("HALO_LAZY_CAUSAL_MASK", True)


def _closure_var(fn: Callable, name: str) -> Any:
    code = getattr(fn, "__code__", None)
    closure = getattr(fn, "__closure__", None)
    if code is None or closure is None:
        return None
    try:
        idx = code.co_freevars.index(name)
    except ValueError:
        return None
    return closure[idx].cell_contents


def _is_noop_blockwise_overlay(fn: Callable) -> bool:
    """True when ``fn`` is ``blockwise_overlay(block_sequence_ids)`` with every token marked causal (``-1``)."""
    if getattr(fn, "__qualname__", None) != "blockwise_overlay.<locals>.inner_mask":
        return False
    block_ids = _closure_var(fn, "block_sequence_ids")
    return isinstance(block_ids, torch.Tensor) and not is_tracing(block_ids) and bool((block_ids == -1).all())


def _match_base_causal_mask(fn: Callable) -> tuple[bool, int | None, bool]:
    if fn is causal_mask_function:
        return True, None, False
    if getattr(fn, "__qualname__", None) == "and_masks.<locals>.and_mask":
        fns = _closure_var(fn, "mask_functions")
        if isinstance(fns, tuple) and len(fns) == 2:
            if (
                getattr(fns[0], "__qualname__", None) == "sliding_window_overlay.<locals>.inner_mask"
                and fns[1] is causal_mask_function
            ):
                window = _closure_var(fns[0], "sliding_window")
                if isinstance(window, int) and window >= 2:
                    return True, window, False
            # Gemma4Model.create_masks_for_vision_model emits AND(OR(causal, blockwise_overlay), sliding_window)
            # with use_vmap=True, local_size=None; when block_sequence_ids is all -1 (text-only), the OR is pure causal.
            if (
                getattr(fns[0], "__qualname__", None) == "or_masks.<locals>.or_mask"
                and getattr(fns[1], "__qualname__", None) == "sliding_window_overlay.<locals>.inner_mask"
            ):
                or_fns = _closure_var(fns[0], "mask_functions")
                window = _closure_var(fns[1], "sliding_window")
                if (
                    isinstance(or_fns, tuple)
                    and len(or_fns) == 2
                    and or_fns[0] is causal_mask_function
                    and isinstance(window, int)
                    and window >= 2
                    and _is_noop_blockwise_overlay(or_fns[1])
                ):
                    return True, window, True
    return False, None, False


def _match_causal_mask_spec(fn: Callable) -> _CausalMaskSpec | None:
    """Recognize the standard causal mask functions emitted by ``transformers.masking_utils``: pure causal,
    sliding-window causal, their packed-document forms, and text-only ``create_masks_for_vision_model`` sliding
    overlays whose ``block_sequence_ids`` are all ``-1``. Anything else (bidirectional, vision spans, custom overlays)
    returns ``None`` and keeps dense ``sdpa_mask``."""
    matched, window, from_vision = _match_base_causal_mask(fn)
    if matched:
        return _CausalMaskSpec(window, None, from_vision)
    if getattr(fn, "__qualname__", None) == "and_masks.<locals>.and_mask":
        fns = _closure_var(fn, "mask_functions")
        if isinstance(fns, tuple) and len(fns) == 2:
            remapped, packed_fn = fns
            if (
                getattr(remapped, "__qualname__", None) == "remap_positions_for_packed_sequence.<locals>.inner_mask"
                and getattr(packed_fn, "__qualname__", None) == "packed_sequence_mask_function.<locals>.inner_mask"
            ):
                inner = _closure_var(remapped, "mask_function")
                psm = _closure_var(packed_fn, "packed_sequence_mask")
                matched, window, from_vision = _match_base_causal_mask(inner)
                if matched and isinstance(psm, torch.Tensor):
                    return _CausalMaskSpec(window, psm, from_vision)
    return None


def _is_full_slice(key: Any, shape: tuple[int, ...]) -> bool:
    if not isinstance(key, tuple):
        key = (key,)
    if len(key) > len(shape):
        return False
    for idx, size in zip(key, shape, strict=False):
        if not isinstance(idx, slice):
            return False
        start, stop, step = idx.indices(size)
        if start != 0 or stop != size or step != 1:
            return False
    return True


def _is_noop_to(mask: _LazyCausalMask, args: tuple[Any, ...], kwargs: dict[str, Any] | None) -> bool:
    """Whether ``mask.to(*args[1:], **kwargs)`` keeps the same device, ``torch.bool`` dtype, and ``copy=False``."""
    kw = kwargs or {}
    if kw.get("copy", False):
        return False
    if kw.get("memory_format") is not None:
        return False
    target_device = kw.get("device")
    target_dtype = kw.get("dtype")
    for arg in args[1:]:
        if isinstance(arg, torch.Tensor):
            target_device = arg.device
            target_dtype = arg.dtype
        elif isinstance(arg, torch.dtype):
            target_dtype = arg
        elif isinstance(arg, (torch.device, str, int)):
            target_device = arg
        elif isinstance(arg, bool):
            # Positional non_blocking / copy: be conservative if ambiguous.
            return False
        else:
            return False
    if target_dtype is not None and target_dtype != torch.bool:
        return False
    return target_device is None or torch.device(target_device) == mask.device


def _unwrap_lazy_masks(obj: Any) -> Any:
    if isinstance(obj, _LazyCausalMask):
        return obj._materialize()
    if isinstance(obj, tuple):
        return tuple(_unwrap_lazy_masks(x) for x in obj)
    if isinstance(obj, list):
        return [_unwrap_lazy_masks(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _unwrap_lazy_masks(v) for k, v in obj.items()}
    return obj


def _materialize_mask(attention_mask: torch.Tensor | None) -> torch.Tensor | None:
    return attention_mask._materialize() if isinstance(attention_mask, _LazyCausalMask) else attention_mask


class _LazyCausalMask(torch.Tensor):
    """Zero-materialization 4D boolean mask view for pure causal, sliding-window, and packed-document masks.

    Backed by a 1-byte expanded tensor with exact ``(B, 1, S, S)`` shape, dtype, and device so CuTe, Triton, FA4, FA3,
    FA2, FlexAttention, and varlen paths read document boundaries and key intervals in ``O(B * S)`` without allocating
    ``O(B * S^2)`` bytes. Any fallback tensor op materializes the exact ``sdpa_mask`` output lazily on first access.
    """

    @staticmethod
    def __new__(
        cls,
        *,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        sliding_window: int | None,
        packed_sequence_mask: torch.Tensor | None,
        sdpa_kwargs: dict[str, Any],
    ) -> _LazyCausalMask:
        base_scalar = _LAZY_MASK_BASE_CACHE.get(device)
        if base_scalar is None:
            base_scalar = torch.empty(1, dtype=torch.bool, device=device)
            _LAZY_MASK_BASE_CACHE[device] = base_scalar
        base = base_scalar.expand(batch_size, 1, seq_len, seq_len)
        obj = torch.Tensor._make_subclass(cls, base, require_grad=False)
        obj._lazy_shape = (batch_size, 1, seq_len, seq_len)
        obj._lazy_device = device
        obj._sliding_window = sliding_window
        obj._packed_sequence_mask = packed_sequence_mask
        obj._sdpa_kwargs = sdpa_kwargs
        obj._dense: torch.Tensor | None = None
        return obj

    def _materialize(self) -> torch.Tensor:
        if self._dense is None:
            self._dense = sdpa_mask(**self._sdpa_kwargs)
        return self._dense

    def __repr__(self) -> str:
        return (
            f"_LazyCausalMask(shape={self._lazy_shape}, device={self.device}, "
            f"sliding_window={self._sliding_window}, packed={self._packed_sequence_mask is not None}, "
            f"materialized={self._dense is not None})"
        )

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if func in _LAZY_MASK_METADATA_FUNCS:
            return super().__torch_function__(func, types, args, kwargs)
        if func is torch.Tensor.detach and args and isinstance(args[0], _LazyCausalMask):
            return args[0]
        if func is torch.Tensor.to and args and isinstance(args[0], _LazyCausalMask) and _is_noop_to(args[0], args, kwargs):
            return args[0]
        if (
            func is torch.Tensor.__getitem__
            and len(args) == 2
            and isinstance(args[0], _LazyCausalMask)
            and _is_full_slice(args[1], args[0]._lazy_shape)
        ):
            return args[0]
        new_args = _unwrap_lazy_masks(args)
        new_kwargs = _unwrap_lazy_masks(kwargs) if kwargs else {}
        return func(*new_args, **new_kwargs)


def sdpa_flex_sliding_mask(
    batch_size: int,
    q_length: int,
    kv_length: int,
    q_offset: int = 0,
    kv_offset: int = 0,
    mask_function: Callable = causal_mask_function,
    attention_mask: torch.Tensor | None = None,
    local_size: int | None = None,
    allow_is_causal_skip: bool = True,
    allow_is_bidirectional_skip: bool = False,
    use_vmap: bool = False,
    device: torch.device | str = "cpu",
    **kwargs,
) -> torch.Tensor | None:
    """Mask interface for ``sdpa_flex_sliding``: avoids ``O(B * S^2)`` boolean mask allocation for unpadded causal,
    sliding-window causal, and packed-document causal training batches while delegating every other pattern (padding,
    KV-cache decoding, bidirectional, custom overlays) to :func:`sdpa_mask`."""
    sdpa_kwargs = {
        "batch_size": batch_size,
        "q_length": q_length,
        "kv_length": kv_length,
        "q_offset": q_offset,
        "kv_offset": kv_offset,
        "mask_function": mask_function,
        "attention_mask": attention_mask,
        "local_size": local_size,
        "allow_is_causal_skip": allow_is_causal_skip,
        "allow_is_bidirectional_skip": allow_is_bidirectional_skip,
        "use_vmap": use_vmap,
        "device": device,
        **kwargs,
    }
    if (
        not lazy_causal_mask_enabled()
        or batch_size < 1
        or q_length < 1
        or q_length != kv_length
        or isinstance(q_offset, torch.Tensor)
        or isinstance(kv_offset, torch.Tensor)
        or q_offset != 0
        or kv_offset != 0
        or torch.jit.is_tracing()
        or torch.compiler.is_exporting()
    ):
        return sdpa_mask(**sdpa_kwargs)

    spec = _match_causal_mask_spec(mask_function)
    if spec is None:
        return sdpa_mask(**sdpa_kwargs)
    if spec.from_vmap_vision_overlay:
        if local_size is not None and local_size != spec.sliding_window:
            return sdpa_mask(**sdpa_kwargs)
    elif use_vmap or spec.sliding_window != local_size:
        return sdpa_mask(**sdpa_kwargs)

    all_ones_hint = (
        isinstance(attention_mask, torch.Tensor)
        and getattr(attention_mask, "_halo_all_ones_mask", False)
        and not is_tracing(attention_mask)
        and attention_mask.ndim == 2
        and attention_mask.shape == (batch_size, kv_length)
        and kv_offset == 0
    )
    padding_mask = None if all_ones_hint else prepare_padding_mask(attention_mask, kv_length, kv_offset)
    if allow_is_causal_skip and _ignore_causal_mask_sdpa(
        padding_mask, q_length, kv_length, q_offset, kv_offset, spec.sliding_window
    ):
        return None
    if padding_mask is not None and (
        is_tracing(padding_mask)
        or padding_mask.ndim != 2
        or padding_mask.shape != (batch_size, kv_length)
        or not bool(padding_mask.all())
    ):
        return sdpa_mask(**sdpa_kwargs)

    psm = spec.packed_sequence_mask
    if psm is not None and (is_tracing(psm) or psm.ndim != 2 or psm.shape != (batch_size, q_length)):
        return sdpa_mask(**sdpa_kwargs)

    target_device = torch.device(device)
    if psm is not None and psm.device != target_device:
        psm = psm.to(target_device)

    materialize_kwargs = {**sdpa_kwargs, "allow_is_causal_skip": False, "device": target_device}
    return _LazyCausalMask(
        batch_size=batch_size,
        seq_len=q_length,
        device=target_device,
        sliding_window=spec.sliding_window,
        packed_sequence_mask=psm,
        sdpa_kwargs=materialize_kwargs,
    )


def _lazy_document_layout(mask: _LazyCausalMask, sliding_window: int | None = None) -> _DocumentLayout | None:
    """Derive ``_DocumentLayout`` in ``O(B * S)`` from a ``_LazyCausalMask`` without materializing its dense tensor."""
    batch, _, seq, _ = mask._lazy_shape
    base_layout = getattr(mask, _LAZY_BASE_LAYOUT_ATTR, None)
    if base_layout is None:
        device = mask._lazy_device
        psm = mask._packed_sequence_mask
        if psm is None:
            cu_seqlens = _cached_single_doc_cu_seqlens(batch, seq, device)
            base_layout = _DocumentLayout(cu_seqlens, seq, True)
        else:
            begins = torch.ones((batch, seq), dtype=torch.bool, device=device)
            if seq > 1:
                begins[:, 1:] = psm[:, 1:] != psm[:, :-1]
            flat_starts = begins.view(-1).nonzero(as_tuple=False).squeeze(-1).to(torch.int32)
            cu_seqlens = torch.cat([flat_starts, flat_starts.new_tensor([batch * seq])])
            max_len = int(cu_seqlens.diff().max())
            base_layout = _DocumentLayout(cu_seqlens, max_len, cu_seqlens.numel() == batch + 1)
        setattr(mask, _LAZY_BASE_LAYOUT_ATTR, base_layout)

    mask_w = mask._sliding_window
    if mask_w == sliding_window:
        return base_layout
    eff_mask_w = None if (mask_w is None or base_layout.max_len <= mask_w) else mask_w
    eff_req_w = None if (sliding_window is None or base_layout.max_len <= sliding_window) else sliding_window
    return base_layout if eff_mask_w == eff_req_w else None


def _lazy_row_key_intervals(mask: _LazyCausalMask) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Derive exact per-row ``(first, last)`` key intervals in ``O(B * S)`` for FlexAttention block-mask building."""
    batch, _, seq, _ = mask._lazy_shape
    device = mask.device
    positions = torch.arange(seq, dtype=torch.int32, device=device)
    window = mask._sliding_window
    psm = mask._packed_sequence_mask
    if psm is None:
        first = (
            torch.clamp_min(positions - (window - 1), 0)
            if window is not None
            else torch.zeros_like(positions)
        )
        return [(first, positions) for _ in range(batch)]
    rows: list[tuple[torch.Tensor, torch.Tensor]] = []
    for b in range(batch):
        begins = torch.ones(seq, dtype=torch.bool, device=device)
        if seq > 1:
            begins[1:] = psm[b, 1:] != psm[b, :-1]
        doc_start = torch.where(begins, positions, 0).cummax(dim=0).values
        first = torch.maximum(doc_start, positions - (window - 1)) if window is not None else doc_start
        rows.append((first, positions))
    return rows


def _wide_head_attn_backend() -> str:
    raw = (env_str("HALO_WIDE_HEAD_ATTN") or "auto").strip().lower()
    if raw in _WIDE_HEAD_BACKENDS:
        return raw
    warn_once(
        logger,
        _warned_env_values,
        ("HALO_WIDE_HEAD_ATTN", raw),
        "Ignoring invalid HALO_WIDE_HEAD_ATTN=%r (expected one of %s); using 'auto'.",
        raw,
        sorted(_WIDE_HEAD_BACKENDS),
    )
    return "auto"


def _effective_wide_head_backend(device: torch.device | None = None) -> str:
    backend = _wide_head_attn_backend()
    if backend != "auto":
        return backend
    if _is_blackwell_fast(device) and _cute_stack_available():
        return "cute"
    return "triton"


def _sliding_attn_backend() -> str:
    raw = (env_str("HALO_SLIDING_ATTN_BACKEND") or "auto").strip().lower()
    if raw in _SLIDING_BACKENDS:
        return raw
    warn_once(
        logger,
        _warned_env_values,
        ("HALO_SLIDING_ATTN_BACKEND", raw),
        "Ignoring invalid HALO_SLIDING_ATTN_BACKEND=%r (expected one of %s); using 'auto'.",
        raw,
        sorted(_SLIDING_BACKENDS),
    )
    return "auto"


@functools.lru_cache(maxsize=1)
def _fa2_available() -> bool:
    try:
        from flash_attn import flash_attn_func, flash_attn_varlen_func  # noqa: PLC0415 - optional dependency
    except ImportError:
        return False
    return flash_attn_func is not None and flash_attn_varlen_func is not None


@functools.lru_cache(maxsize=1)
def _fa4_func():
    try:
        ensure_fa4_kernel_cache_env()
        from flash_attn.cute import flash_attn_func  # noqa: PLC0415 - optional dependency
    except ImportError:
        return None
    return flash_attn_func


def _fa4_available() -> bool:
    return _fa4_func() is not None


def _effective_sliding_backend(head_dim: int, device: torch.device | None = None) -> str:
    backend = _sliding_attn_backend()
    if backend != "auto":
        return backend
    if head_dim == _TUNED_HEAD_DIM and _is_blackwell_fast(device):
        return "cute" if _cute_stack_available() else "triton"
    return "flex"


def _pad_to_tile(length: int) -> int:
    return -length % _TILE


def key_intervals(allowed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Per query, the first and last key of a boolean ``[Q, K]`` mask as int32 ``[Q]`` tensors (an empty row gets
    ``first = K``, ``last = -1``), or ``None`` when some query's keys are not one contiguous run."""
    q_len, kv_len = allowed.shape
    first = torch.empty(q_len, dtype=torch.int32, device=allowed.device)
    last = torch.empty_like(first)
    contiguous = torch.ones((), dtype=torch.bool, device=allowed.device)
    for start in range(0, q_len, _INTERVAL_ROWS):
        rows = allowed[start : start + _INTERVAL_ROWS]
        count = rows.sum(dim=-1, dtype=torch.int32)
        lo = rows.view(torch.uint8).argmax(dim=-1)  # the first allowed key (0 for an empty row)
        runs = rows[:, 0].to(torch.int32) + (rows[:, 1:] & ~rows[:, :-1]).sum(dim=-1, dtype=torch.int32)
        contiguous &= (runs <= 1).all()
        empty = count == 0
        first[start : start + rows.shape[0]] = torch.where(empty, kv_len, lo)
        last[start : start + rows.shape[0]] = torch.where(empty, -1, lo + count - 1)
    if not contiguous.item():  # one host sync per mask, which every sliding layer of a forward shares
        return None
    return first, last


def interval_block_mask(first: torch.Tensor, last: torch.Tensor, kv_len: int) -> BlockMask:
    """Both sides padded to whole tiles. The mask function compares against the two ``[Q]`` bounds, as a ``[Q, K]``
    grid's flattened offset outgrows int32 past about 46k tokens."""
    q_len = first.shape[0]
    q_pad, kv_pad = q_len + _pad_to_tile(q_len), kv_len + _pad_to_tile(kv_len)
    first = torch.nn.functional.pad(first, (0, q_pad - q_len), value=kv_pad)
    last = torch.nn.functional.pad(last, (0, q_pad - q_len), value=-1)
    tile_first, tile_last = first.view(-1, _TILE), last.view(-1, _TILE)
    starts = torch.arange(0, kv_pad, _TILE, device=first.device, dtype=torch.int32)
    ends = starts + _TILE - 1
    full = (tile_first.amax(dim=1)[:, None] <= starts) & (tile_last.amin(dim=1)[:, None] >= ends)
    reached = (tile_first.amin(dim=1)[:, None] <= ends) & (tile_last.amax(dim=1)[:, None] >= starts)
    partial = reached & ~full

    def blocks(selected: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        counts = selected.sum(dim=-1, dtype=torch.int32)
        indices = torch.argsort(selected.to(torch.int8), dim=-1, descending=True, stable=True).to(torch.int32)
        return counts[None, None], indices[None, None]

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx >= first[q_idx]) & (kv_idx <= last[q_idx])

    return BlockMask.from_kv_blocks(
        *blocks(partial), *blocks(full), BLOCK_SIZE=_TILE, mask_mod=mask_mod, seq_lengths=(q_pad, kv_pad)
    )


def _row_key_intervals(attention_mask: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]] | None:
    """Cached per-row ``(first, last)`` intervals on ``attention_mask`` so block masks and document extraction share
    one scan."""
    cached = getattr(attention_mask, _KEY_INTERVALS_ATTR, None)
    if cached is not None:
        return cached or None
    if isinstance(attention_mask, _LazyCausalMask):
        rows = _lazy_row_key_intervals(attention_mask)
        setattr(attention_mask, _KEY_INTERVALS_ATTR, rows)
        return rows
    rows: list[tuple[torch.Tensor, torch.Tensor]] = []
    for row in attention_mask.to(torch.bool):
        intervals = key_intervals(row[0])
        if intervals is None:
            rows = []
            break
        rows.append(intervals)
    setattr(attention_mask, _KEY_INTERVALS_ATTR, rows)
    return rows or None


def row_block_masks(attention_mask: torch.Tensor) -> list[BlockMask] | None:
    """``None`` when a row allows some query a non-contiguous set of keys, left to SDPA. Built once per mask."""
    masks = getattr(attention_mask, _BLOCK_MASKS_ATTR, None)
    if masks is not None:
        return masks or None
    intervals_per_row = _row_key_intervals(attention_mask)
    if intervals_per_row is None:
        setattr(attention_mask, _BLOCK_MASKS_ATTR, [])
        return None
    kv_len = attention_mask.shape[-1]
    masks = [interval_block_mask(*intervals, kv_len) for intervals in intervals_per_row]
    setattr(attention_mask, _BLOCK_MASKS_ATTR, masks)
    return masks or None


def _causal_document_layout(attention_mask: torch.Tensor, sliding_window: int | None = None) -> _DocumentLayout | None:
    """Document boundaries when each query attends causally within its own document (optionally bounded by
    ``sliding_window``), or ``None`` for any other mask. Cached per ``sliding_window`` on the mask tensor."""
    if isinstance(attention_mask, _LazyCausalMask):
        return _lazy_document_layout(attention_mask, sliding_window)
    cache = getattr(attention_mask, _DOCUMENTS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(attention_mask, _DOCUMENTS_ATTR, cache)
    if sliding_window in cache:
        return cache[sliding_window]
    intervals_per_row = _row_key_intervals(attention_mask)
    if intervals_per_row is None:
        cache[sliding_window] = None
        return None
    batch, _, seq, _ = attention_mask.shape
    positions = torch.arange(seq, dtype=torch.int32, device=attention_mask.device)
    causal = torch.ones((), dtype=torch.bool, device=attention_mask.device)
    single_doc = torch.ones((), dtype=torch.bool, device=attention_mask.device)
    row_begins: list[torch.Tensor] = []
    for first, last in intervals_per_row:
        begins = first == positions
        document_start = torch.where(begins, positions, 0).cummax(dim=0).values
        expected_first = (
            torch.maximum(document_start, positions - (sliding_window - 1)) if sliding_window else document_start
        )
        causal &= ((last == positions) & (first == expected_first)).all()
        single_doc &= begins.sum() == 1
        row_begins.append(begins)
    is_causal, is_single = torch.stack([causal, single_doc]).tolist()
    layout: _DocumentLayout | None = None
    if is_causal:
        if is_single:
            cu_seqlens = _cached_single_doc_cu_seqlens(batch, seq, attention_mask.device)
            layout = _DocumentLayout(cu_seqlens, seq, True)
        else:
            starts = [positions[begins] + i * seq for i, begins in enumerate(row_begins)]
            cu_seqlens = torch.cat([*starts, positions.new_tensor([batch * seq])])
            layout = _DocumentLayout(cu_seqlens, int(cu_seqlens.diff().max()), False)
    cache[sliding_window] = layout
    return layout


def causal_documents(
    attention_mask: torch.Tensor, sliding_window: int | None = None
) -> tuple[torch.Tensor, int] | None:
    """``(cu_seqlens, max_len)`` when each query attends exactly its own document, from the document's first token
    (or the edge of ``sliding_window``) up to itself; ``None`` for any other mask, which FlexAttention or SDPA serves.
    Built once per mask tensor."""
    layout = _causal_document_layout(attention_mask, sliding_window)
    return None if layout is None else (layout.cu_seqlens, layout.max_len)


def sliding_documents(attention_mask: torch.Tensor, window: int) -> tuple[torch.Tensor, int] | None:
    """``(cu_seqlens, max_len)`` when each query attends exactly the last ``window`` keys of its own document, up to
    itself (FlashAttention's causal ``window_size=(window - 1, 0)`` over those documents); ``None`` for any other mask.
    Built once per mask tensor, which every sliding layer of a forward shares."""
    if isinstance(attention_mask, _LazyCausalMask):
        layout = _lazy_document_layout(attention_mask, window) if window >= 1 else None
        return None if layout is None else (layout.cu_seqlens, layout.max_len)
    if hasattr(attention_mask, _WINDOW_DOCUMENTS_ATTR):
        return getattr(attention_mask, _WINDOW_DOCUMENTS_ATTR)
    batch, _, seq, kv_len = attention_mask.shape
    documents = None
    if seq == kv_len and window >= 1:
        positions = torch.arange(seq, dtype=torch.int32, device=attention_mask.device)
        windowed = torch.ones((), dtype=torch.bool, device=attention_mask.device)
        starts = []
        for row in attention_mask.to(torch.bool):
            intervals = key_intervals(row[0])
            if intervals is None:
                break
            first, last = intervals
            # A document's first query is the only one whose first key is itself (for a window of 1, every query is).
            begins = first == positions
            document_start = torch.where(begins, positions, 0).cummax(dim=0).values
            expected_first = torch.maximum(document_start, positions - (window - 1))
            windowed &= ((last == positions) & (first == expected_first)).all()
            starts.append(positions[begins] + len(starts) * seq)
        else:
            if windowed.item():
                cu_seqlens = torch.cat([*starts, positions.new_tensor([batch * seq])])
                documents = cu_seqlens, int(cu_seqlens.diff().max())
    setattr(attention_mask, _WINDOW_DOCUMENTS_ATTR, documents)
    return documents


@functools.cache
def _hopper_fa3_varlen():
    """FA3's varlen kernel on Hopper when this image has a build of it, else ``None``."""
    if not is_hopper_gpu():
        return None
    try:
        return flash_kernel("flash_attention_3")
    except ImportError:
        return None


def _fa3_sliding_serves(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    window: int | None,
) -> bool:
    """A sliding-window call FA3 can take on Hopper: one width up to FlashAttention's, query heads a multiple of the KV
    heads, self-attention over a dense mask. ``HALO_SLIDING_FA3=0`` keeps these calls on FlexAttention."""
    return (
        window is not None
        and attention_mask is not None
        and attention_mask.shape == (query.shape[0], 1, query.shape[-2], key.shape[-2])
        and query.shape[-2] == key.shape[-2]
        and query.shape[-1] == value.shape[-1] <= FLASH_MAX_HEAD_DIM
        and query.shape[1] % key.shape[1] == 0
        and env_flag("HALO_SLIDING_FA3", True)
        and _hopper_fa3_varlen() is not None
    )


def _fa3_sliding_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    documents: tuple[torch.Tensor, int],
    window: int,
    scaling: float,
) -> torch.Tensor | None:
    """FA3 varlen over each row's documents, GQA native. Returns ``[B, S, H, D]``, or ``None`` for inputs FA3 takes no
    kernel for (anything but fp16 and bf16), which then stay on FlexAttention."""
    batch, heads, seq, dim = query.shape
    query, key, value = to_autocast_dtype(query, key, value)
    if query.dtype not in (torch.bfloat16, torch.float16) or not query.dtype == key.dtype == value.dtype:
        return None
    cu_seqlens, max_len = documents

    def tokens(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.transpose(1, 2).reshape(batch * seq, tensor.shape[1], tensor.shape[-1])

    with torch.autocast(query.device.type, enabled=False):
        out = _hopper_fa3_varlen()(
            tokens(query),
            tokens(key),
            tokens(value),
            cu_seqlens,
            cu_seqlens,
            max_len,
            max_len,
            softmax_scale=scaling,
            causal=True,
            window_size=(window - 1, 0),
            deterministic=torch.are_deterministic_algorithms_enabled(),
        )
    out = out[0] if isinstance(out, tuple) else out
    return out.view(batch, seq, heads, dim)


def _padded_rows(tensor: torch.Tensor) -> list[torch.Tensor]:
    """Each batch row of ``[B, H, S, D]`` as a contiguous ``[1, H, S', D]``, ``S'`` padded to whole tiles."""
    padding = _pad_to_tile(tensor.shape[-2])
    return [
        torch.nn.functional.pad(row, (0, 0, 0, padding)) if padding else row.contiguous() for row in tensor.split(1)
    ]


def _block_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_masks: list[BlockMask],
    scaling: float | None,
) -> torch.Tensor:
    """Returns ``[B, S, H, D]``."""
    q_len = query.shape[-2]
    # fp32 rotary output beside 16-bit values would otherwise be a graph the warm-up never compiled.
    query, key, value = to_autocast_dtype(query, key, value)
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value))
    if records_grad:
        # A frozen input joins as a detached leaf, so the graph never depends on which projections train.
        query, key, value = (t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value))
    tuned = (
        query.dtype in (torch.bfloat16, torch.float16) and query.shape[-1] == _TUNED_HEAD_DIM and is_blackwell_gpu()
    )
    kernel_options = _SM100_SLIDING_KERNEL_OPTIONS if tuned else None
    rows = zip(_padded_rows(query), _padded_rows(key), _padded_rows(value), block_masks, strict=True)
    with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
        outputs = [
            _compiled_flex(
                q,
                k,
                v,
                block_mask=block_mask,
                scale=scaling,
                enable_gqa=query.shape[1] != key.shape[1],
                kernel_options=kernel_options,
            )
            for q, k, v, block_mask in rows
        ]
        out = outputs[0] if len(outputs) == 1 else torch.cat(outputs)
    return out[:, :, :q_len].transpose(1, 2).contiguous()


def _fa2_sliding_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scale: float,
    window_size: int | None,
    cu_seqlens: torch.Tensor | None,
    max_seqlen: int | None,
    deterministic: bool | None = None,
) -> torch.Tensor:
    """FA2 dense or varlen causal sliding-window attention for ``[B, H, S, D]`` inputs, returning ``[B, S, H, D]``."""
    from flash_attn import flash_attn_func, flash_attn_varlen_func  # noqa: PLC0415 - optional dependency

    window = (window_size - 1, 0) if window_size else (-1, -1)
    if deterministic is None:
        deterministic = torch.are_deterministic_algorithms_enabled() or flash_attention_deterministic()
    q_bshd, k_bshd, v_bshd = (
        t if t.stride(-1) == 1 else t.contiguous()
        for t in (query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2))
    )
    with torch.autocast(query.device.type, enabled=False):
        if cu_seqlens is None:
            return flash_attn_func(
                q_bshd,
                k_bshd,
                v_bshd,
                dropout_p=0.0,
                softmax_scale=scale,
                causal=True,
                window_size=window,
                deterministic=deterministic,
            )
        batch, seq, heads, dim = q_bshd.shape
        kv_heads = k_bshd.shape[2]
        out = flash_attn_varlen_func(
            q_bshd.reshape(batch * seq, heads, dim),
            k_bshd.reshape(batch * seq, kv_heads, dim),
            v_bshd.reshape(batch * seq, kv_heads, dim),
            cu_seqlens,
            cu_seqlens,
            max_seqlen,
            max_seqlen,
            dropout_p=0.0,
            softmax_scale=scale,
            causal=True,
            window_size=window,
            deterministic=deterministic,
        )
        return out.view(batch, seq, heads, dim)


def _fa4_short_causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scale: float,
) -> torch.Tensor:
    """FA4 dense windowless causal attention for ``[B, H, S, D]`` inputs, returning ``[B, S, H, D]``."""
    flash_attn_func = _fa4_func()
    q_bshd, k_bshd, v_bshd = (
        t if t.stride(-1) == 1 else t.contiguous()
        for t in (query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2))
    )
    with torch.autocast(query.device.type, enabled=False):
        out = flash_attn_func(
            q_bshd,
            k_bshd,
            v_bshd,
            softmax_scale=scale,
            causal=True,
            deterministic=False,
        )
    return out[0] if isinstance(out, tuple) else out


def _sdpa_flash_causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scale: float,
) -> torch.Tensor:
    """Local FlashAttention SDPA with native GQA (bypassing wide-head process-global mem-efficient pin) for
    ``[B, H, S, D]`` inputs, returning ``[B, S, H, D]``."""
    with torch.autocast(query.device.type, enabled=False), sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
        out = torch.nn.functional.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=None,
            is_causal=True,
            scale=scale,
            enable_gqa=query.shape[1] != key.shape[1],
        )
    return out.transpose(1, 2).contiguous()


def _try_short_sliding_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None,
    scale: float,
    causal: bool,
    sliding_window: int,
) -> torch.Tensor | None:
    """Fast causal / document-causal path for sliding-window calls with ``seq_len <= sliding_window``.

    Every query sits within ``sliding_window`` of key 0, so the window masks no causal key and pure causal / varlen
    FlashAttention computes the exact same result without hitting the process-global mem-efficient SDPA pin.
    """
    device = query.device
    autocast_on = torch.is_autocast_enabled(device.type)
    if autocast_on:
        q_in, k_in, v_in = to_autocast_dtype(query, key, value)
    else:
        q_in, k_in, v_in = query, key, value
    if q_in.dtype not in SPLIT_HEAD_DTYPES:
        return None
    head_dim = q_in.shape[-1]
    q_heads, kv_heads = q_in.shape[1], k_in.shape[1]
    if kv_heads < 1 or q_heads % kv_heads != 0:
        return None
    resolved = _causal_or_varlen_layout(q_in, k_in, attention_mask, causal, sliding_window)
    if resolved is None:
        return None
    _, cu_seqlens, max_len = resolved
    backend = _sliding_attn_backend()

    if backend == "triton":
        if split_head_unsupported(q_in.dtype, device, head_dim, q_heads, kv_heads) is None:
            return _call_without_autocast(
                split_head_attention,
                autocast_on,
                device.type,
                q_in,
                k_in,
                v_in,
                scale=scale,
                window_size=None,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_len if cu_seqlens is not None else None,
            )
        return None

    if backend == "flex":
        return None

    is_blackwell = _is_blackwell_fast(device)
    # On Blackwell, route short sliding calls (S <= sliding_window) for packable-GQA head_dim=256 directly to
    # cute_attention (which uses cached _HD256FusedBackwardSm100 instead of FA4's slower 2-pass backward and works
    # identically for dense, varlen, and deterministic runs).
    if (
        backend in ("auto", "cute")
        and is_blackwell
        and (
            backend == "cute"
            or (
                head_dim == _TUNED_HEAD_DIM
                and _use_hd256_fused_bwd(
                    q_heads,
                    kv_heads,
                    q_in.shape[-2],
                    window_size=None,
                    is_varlen=cu_seqlens is not None,
                    max_seqlen=max_len,
                )
            )
        )
        and cute_attention_unsupported(q_in.dtype, device, head_dim, q_heads, kv_heads, window_size=None) is None
    ):
        return _call_cute_attention(
            q_in,
            k_in,
            v_in,
            scale=scale,
            window_size=None,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_len if cu_seqlens is not None else None,
            autocast_on=autocast_on,
        )

    deterministic = torch.are_deterministic_algorithms_enabled() or flash_attention_deterministic()
    if cu_seqlens is None:
        if (
            backend == "auto"
            and is_blackwell
            and not deterministic
            and head_dim in _FA4_SHORT_CAUSAL_HEAD_DIMS
            and _fa4_available()
        ):
            return _fa4_short_causal_attention(q_in, k_in, v_in, scale=scale)
        if _fa2_available() and head_dim % 8 == 0:
            return _fa2_sliding_attention(
                q_in,
                k_in,
                v_in,
                scale=scale,
                window_size=None,
                cu_seqlens=None,
                max_seqlen=None,
                deterministic=deterministic,
            )
        if backend == "auto" and head_dim % 8 == 0:
            return _sdpa_flash_causal_attention(q_in, k_in, v_in, scale=scale)
        return None

    if _fa2_available() and head_dim % 8 == 0:
        return _fa2_sliding_attention(
            q_in,
            k_in,
            v_in,
            scale=scale,
            window_size=None,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_len,
            deterministic=deterministic,
        )
    if backend == "auto" and split_head_unsupported(q_in.dtype, device, head_dim, q_heads, kv_heads) is None:
        return _call_without_autocast(
            split_head_attention,
            autocast_on,
            device.type,
            q_in,
            k_in,
            v_in,
            scale=scale,
            window_size=None,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_len,
        )
    return None


class _Fp32ScoreMatmul(torch.autograd.Function):
    """In at least fp32 at 16-bit GEMM speed (upcast inputs would run an fp32 GEMM, ~18x slower at Gemma 4's shapes).
    :func:`bmm_fp32` has no derivative on that path, hence the explicit backward."""

    @staticmethod
    def forward(ctx, query: torch.Tensor, key_t: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(query, key_t)
        return bmm_fp32(query, key_t)

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        query, key_t = ctx.saved_tensors
        grad = grad.to(query.dtype)
        grad_query = torch.bmm(grad, key_t.transpose(1, 2)) if ctx.needs_input_grad[0] else None
        grad_key_t = torch.bmm(query.transpose(1, 2), grad) if ctx.needs_input_grad[1] else None
        return grad_query, grad_key_t


def _matmul_global_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    is_causal: bool,
) -> torch.Tensor:
    """Two matmuls and a softmax over fp32 logits, as mem-efficient SDPA keeps them. Each KV group's query heads stack
    on the sequence axis, so no KV copy is made; masked scores take the dtype minimum, so no row softmaxes to NaN."""
    batch, heads, q_len, dim = query.shape
    kv_heads = key.shape[1]
    group = heads // kv_heads
    causal = attention_mask is None and is_causal and q_len > 1
    if causal:
        key, value = key[:, :, :q_len], value[:, :, :q_len]
    kv_len = key.shape[-2]
    q = query.reshape(batch * kv_heads, group * q_len, dim)
    k = key.reshape(batch * kv_heads, kv_len, dim)
    q, k = to_autocast_dtype(q, k)  # bmm's out_dtype form falls through autocast
    scores = _Fp32ScoreMatmul.apply(q, k.transpose(1, 2))
    if scaling != 1.0:
        scores.mul_(scaling)
    scores = scores.view(batch, kv_heads, group, q_len, kv_len)
    if causal:
        allowed = torch.ones(q_len, kv_len, dtype=torch.bool, device=query.device).tril()
    elif attention_mask is not None:
        allowed = (
            attention_mask[:, :, None]
            if attention_mask.shape[1] == 1
            else attention_mask.view(batch, kv_heads, group, q_len, kv_len)
        )
    else:
        allowed = None
    if allowed is not None:
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
    # Rebound, so the fp32 logits are freed before the 16-bit copy of the weights is made.
    scores = torch.softmax(scores, dim=-1)
    out = torch.matmul(scores.to(query.dtype).view(batch, kv_heads, group * q_len, kv_len), value)
    return out.view(batch, heads, q_len, dim).transpose(1, 2).contiguous()


def _causal_chunks(seq: int, rows: int) -> Iterator[tuple[int, int]]:
    for start in range(0, seq, rows):
        yield start, min(start + rows, seq)


def _causal_chunk_scores(
    query_rows: torch.Tensor, key: torch.Tensor, start: int, stop: int, group: int, scale: float
) -> torch.Tensor:
    """fp32 ``[G, g, rows, stop]`` scores of query rows ``[start, stop)`` against their key prefix, the keys past each
    query at ``-inf``."""
    scores = bmm_fp32(query_rows, key[:, :stop].transpose(1, 2)).view(key.shape[0], group, stop - start, stop)
    if scale != 1.0:
        scores.mul_(scale)
    future = torch.ones(stop - start, stop - start, dtype=torch.bool, device=key.device).triu(1)
    scores[..., start:].masked_fill_(future, float("-inf"))
    return scores


class _ChunkedCausalAttention(torch.autograd.Function):
    """Causal attention as cuBLAS matmuls over one chunk of query rows at a time against its key prefix, so a chunk's
    fp32 scores live only within its step; the backward recomputes them from the saved log-sum-exp. ``query`` is
    ``[G, g, S, D]`` (each KV head's ``g`` query heads), ``key`` and ``value`` ``[G, S, D]``."""

    @staticmethod
    def forward(ctx, query, key, value, scale: float) -> torch.Tensor:
        groups, group, seq, dim = query.shape
        out = torch.empty_like(query)
        logsumexp = query.new_empty(query.shape[:-1], dtype=wide_dtype(query.dtype))
        for start, stop in _causal_chunks(seq, CHUNKED_CAUSAL_QUERY_ROWS):
            query_rows = query[:, :, start:stop].reshape(groups, -1, dim)
            scores = _causal_chunk_scores(query_rows, key, start, stop, group, scale)
            logsumexp[:, :, start:stop] = chunk_logsumexp = torch.logsumexp(scores, dim=-1)
            probs = scores.sub_(chunk_logsumexp[..., None]).exp_().to(query.dtype).view(groups, -1, stop)
            out[:, :, start:stop] = torch.bmm(probs, value[:, :stop]).view(groups, group, stop - start, dim)
        ctx.save_for_backward(query, key, value, logsumexp)
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        query, key, value, logsumexp = ctx.saved_tensors
        groups, group, seq, dim = query.shape
        grad = grad.contiguous()
        grad_query = torch.empty_like(query)
        grad_key = torch.zeros(key.shape, dtype=wide_dtype(key.dtype), device=key.device)
        grad_value = torch.zeros(value.shape, dtype=wide_dtype(value.dtype), device=value.device)
        for start, stop in _causal_chunks(seq, CHUNKED_CAUSAL_QUERY_ROWS):
            query_rows = query[:, :, start:stop].reshape(groups, -1, dim)
            grad_rows = grad[:, :, start:stop].reshape(groups, -1, dim)
            scores = _causal_chunk_scores(query_rows, key, start, stop, group, ctx.scale)
            probs = scores.sub_(logsumexp[:, :, start:stop, None]).exp_()
            bmm_fp32(probs.to(query.dtype).view(groups, -1, stop).transpose(1, 2), grad_rows, out=grad_value[:, :stop])
            grad_probs = bmm_fp32(grad_rows, value[:, :stop].transpose(1, 2)).view_as(probs)
            # The softmax backward's row sum over the chunk's own probabilities, which hold every key its rows see:
            # FlashAttention's rowsum(dO * O) reads the 16-bit output and loses about 2.5x on dq and dk.
            row_sums = (probs * grad_probs).sum(-1, keepdim=True)
            grad_scores = probs.mul_(grad_probs.sub_(row_sums))
            if ctx.scale != 1.0:
                grad_scores.mul_(ctx.scale)
            grad_scores = grad_scores.to(query.dtype).view(groups, -1, stop)
            grad_query[:, :, start:stop] = torch.bmm(grad_scores, key[:, :stop]).view(groups, group, stop - start, dim)
            bmm_fp32(grad_scores.transpose(1, 2), query_rows, out=grad_key[:, :stop])
        return grad_query, grad_key.to(key.dtype), grad_value.to(value.dtype), None


def _chunked_causal_serves(
    query: torch.Tensor, key: torch.Tensor, attention_mask: torch.Tensor | None, causal: bool
) -> bool:
    """Unmasked causal self-attention on Hopper, where mem-efficient SDPA past the matmul budget runs a 512-wide head
    about 3x slower."""
    return (
        attention_mask is None
        and causal
        and query.shape[-2] == key.shape[-2] > 1
        and is_hopper_gpu()
        and env_flag("HALO_CHUNKED_CAUSAL", True)
    )


def _wide_head_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scaling: float
) -> torch.Tensor | None:
    """``[B, S, H, D]``, or None for inputs off the wide-head kernels' contract, which take the paths below."""
    query, key, value = to_autocast_dtype(query, key, value)
    if not supports_wide_head_causal_attention(query, key, value):
        return None
    with torch.autocast(query.device.type, enabled=False):
        return WideHeadCausalAttention.apply(query.contiguous(), key.contiguous(), value.contiguous(), scaling)


def _chunked_causal_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scaling: float
) -> torch.Tensor:
    """Each KV group's query heads stack on a group axis, so no KV copy is made. Returns ``[B, S, H, D]``."""
    batch, heads, seq, dim = query.shape
    kv_heads = key.shape[1]
    query, key, value = to_autocast_dtype(query, key, value)
    with torch.autocast(query.device.type, enabled=False):
        out = _ChunkedCausalAttention.apply(
            query.reshape(batch * kv_heads, heads // kv_heads, seq, dim),
            key.reshape(batch * kv_heads, seq, dim),
            value.reshape(batch * kv_heads, seq, dim),
            scaling,
        )
    return out.view(batch, heads, seq, dim).transpose(1, 2).contiguous()


class _VarlenCausalAttention(torch.autograd.Function):
    """The kernel SDPA runs these heads on, causal within each ``cu_seqlens`` document, over their own tiles."""

    @staticmethod
    def forward(ctx, query, key, value, cu_seqlens: torch.Tensor, max_len: int, scale: float) -> torch.Tensor:
        records_grad = any(ctx.needs_input_grad[:3])
        out, logsumexp, seed, offset, *_ = torch.ops.aten._efficient_attention_forward(
            query,
            key,
            value,
            None,
            cu_seqlens,
            cu_seqlens,
            max_len,
            max_len,
            0.0,
            _CAUSAL_FROM_TOP_LEFT,
            compute_log_sumexp=records_grad,
            scale=scale,
        )
        if records_grad:
            ctx.save_for_backward(query, key, value, out, logsumexp, cu_seqlens, seed, offset)
            ctx.max_len, ctx.scale = max_len, scale
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        query, key, value, out, logsumexp, cu_seqlens, seed, offset = ctx.saved_tensors
        grad_query, grad_key, grad_value, _ = torch.ops.aten._efficient_attention_backward(
            grad.contiguous(),
            query,
            key,
            value,
            None,
            out,
            cu_seqlens,
            cu_seqlens,
            ctx.max_len,
            ctx.max_len,
            logsumexp,
            0.0,
            seed,
            offset,
            _CAUSAL_FROM_TOP_LEFT,
            False,
            scale=ctx.scale,
        )
        return grad_query, grad_key, grad_value, None, None, None


def _varlen_causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    documents: tuple[torch.Tensor, int],
    scaling: float,
) -> torch.Tensor:
    """The KV heads repeat per query group as SDPA repeats them. Returns ``[B, S, H, D]``."""
    batch, heads, seq, dim = query.shape
    query, key, value = to_autocast_dtype(query, key, value)

    def tokens(tensor: torch.Tensor) -> torch.Tensor:
        tokens_first, group = tensor.transpose(1, 2), heads // tensor.shape[1]
        if group > 1:
            tokens_first = tokens_first.repeat_interleave(group, dim=2)
        return tokens_first.reshape(1, batch * seq, heads, dim)

    with torch.autocast(query.device.type, enabled=False):
        out = _VarlenCausalAttention.apply(tokens(query), tokens(key), tokens(value), *documents, scaling)
    return out.view(batch, seq, heads, dim)


def _flex_widths(head_dim: int, v_head_dim: int) -> bool:
    return min(head_dim, v_head_dim) >= FLEX_MIN_HEAD_DIM and head_dim <= FLASH_MAX_HEAD_DIM


def _flex_runs(call: AttentionCall) -> bool:
    return _flex_widths(call.head_dim, call.v_head_dim) and call.softcap is None


def _flex_call(module: torch.nn.Module) -> AttentionCall | None:
    call = attention_call(module)
    return call if call is not None and _flex_runs(call) else None


def _flex_serves(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    window: int | None,
    scaling: float | None,
) -> bool:
    """Whether FlexAttention takes a masked call: more queries than the window and one tile (a single-tile row gives
    the block mask size-1 dims, which Dynamo specializes on), and the heads, widths and scaling of the call the warm-up
    compiles for the module, so no call compiles mid-run."""
    if not (
        attention_mask is not None
        and attention_mask.shape == (query.shape[0], 1, query.shape[-2], key.shape[-2])
        and _flex_widths(query.shape[-1], value.shape[-1])
        and query.shape[-2] > max(window or 0, _TILE)
    ):
        return False
    call = _flex_call(module)
    expected = None if call is None else (call.heads, call.kv_heads, call.head_dim, call.v_head_dim, call.scaling)
    made = (query.shape[1], key.shape[1], query.shape[-1], value.shape[-1], scaling)
    if made == expected:
        return True
    warn_once(
        logger,
        _warned_unwarmed_calls,
        (type(module).__name__, made),
        "%s: a %s call (query / KV heads, query / value widths, scaling) %s is not the call the FlexAttention "
        "warm-up compiles for its module, %s, so it runs SDPA",
        SDPA_FLEX_SLIDING,
        type(module).__name__,
        made,
        expected,
    )
    return False


def _varlen_serves(query: torch.Tensor, key: torch.Tensor, attention_mask: torch.Tensor | None) -> bool:
    return (
        attention_mask is not None
        and query.shape[-2] == key.shape[-2]
        and attention_mask.shape == (query.shape[0], 1, query.shape[-2], key.shape[-2])
        and query.shape[-1] > FLASH_MAX_HEAD_DIM
    )


def _gemma4_mla_k_norm_weight(module: torch.nn.Module | None, head_dim: int) -> torch.Tensor | None:
    """Return ``k_norm.weight`` when ``module`` is a Gemma 4 ``D=512`` global layer satisfying the exact
    ``attention_k_eq_v=True`` proportional-RoPE (``rotary_dim=128``) MLA invariant, else ``None``."""
    if module is None or head_dim != 512 or not env_flag("HALO_CUTE_D512_MLA", True):
        return None
    if getattr(module, "is_kv_shared_layer", False) or getattr(module, "v_proj", None) is not None:
        return None
    cfg = getattr(module, "config", None)
    is_k_eq_v = bool(
        getattr(module, "use_alternative_attention", False)
        or (getattr(cfg, "attention_k_eq_v", False) and not getattr(module, "is_sliding", False))
    )
    if not is_k_eq_v:
        return None
    k_norm = getattr(module, "k_norm", None)
    v_norm = getattr(module, "v_norm", None)
    if (
        k_norm is None
        or v_norm is None
        or not getattr(k_norm, "with_scale", True)
        or getattr(v_norm, "with_scale", True)
    ):
        return None
    if k_norm._forward_hooks or k_norm._forward_pre_hooks or k_norm._backward_hooks or k_norm._backward_pre_hooks:
        return None
    rope_params = (getattr(cfg, "rope_parameters", None) or {}).get(
        getattr(module, "layer_type", "full_attention"), {}
    )
    if rope_params.get("rope_type") != "proportional" or rope_params.get("partial_rotary_factor") != 0.25:
        return None
    return getattr(k_norm, "weight", None)


def _causal_or_varlen_layout(
    query: torch.Tensor,
    key: torch.Tensor,
    attention_mask: torch.Tensor | None,
    causal: bool,
    sliding_window: int | None,
) -> tuple[bool, torch.Tensor | None, int | None] | None:
    """``(single_doc, cu_seqlens, max_len)`` when the call is pure causal or document-causal (with ``sliding_window``),
    else ``None``."""
    if attention_mask is None:
        if causal and query.shape[-2] > 1:
            return True, None, query.shape[-2]
        return None
    if type(attention_mask) is _LazyCausalMask:
        lazy_shape = attention_mask._lazy_shape
        if lazy_shape != (query.shape[0], 1, query.shape[-2], key.shape[-2]):
            return None
        if attention_mask._packed_sequence_mask is None:
            seq = lazy_shape[2]
            mask_w = attention_mask._sliding_window
            if mask_w == sliding_window:
                return True, None, seq
            eff_mask_w = None if (mask_w is None or seq <= mask_w) else mask_w
            eff_req_w = None if (sliding_window is None or seq <= sliding_window) else sliding_window
            return (True, None, seq) if eff_mask_w == eff_req_w else None
        layout = _lazy_document_layout(attention_mask, sliding_window)
        if layout is None:
            return None
        if layout.single_doc_per_row:
            return True, None, layout.max_len
        return False, layout.cu_seqlens, layout.max_len
    if attention_mask.shape != (query.shape[0], 1, query.shape[-2], key.shape[-2]):
        return None
    layout = _causal_document_layout(attention_mask, sliding_window)
    if layout is None:
        return None
    if layout.single_doc_per_row:
        return True, None, layout.max_len
    return False, layout.cu_seqlens, layout.max_len


def flex_sliding_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    sliding_window: int | None = None,
    is_causal: bool | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """Mem-efficient-only causal global calls: unmasked ones on Hopper on the wide-head kernels from
    :data:`WIDE_HEAD_MIN_ROWS` rows and, past the matmul budget, on chunked matmul attention. Off Hopper, wide-head
    causal and packed global calls past the budget on Triton split-head FlashAttention; within it on matmul attention.
    Sliding-window calls on Triton or FA2 where selected, on FA3 on Hopper from :data:`FA3_SLIDING_MIN_ROWS` rows, other
    masked causal calls on FlexAttention, the remaining wide-head ones on mem-efficient attention per document, the rest
    on ``sdpa``."""
    is_lazy_mask = type(attention_mask) is _LazyCausalMask
    boolean_mask = attention_mask is None or is_lazy_mask or attention_mask.dtype == torch.bool
    eligible = (
        query.is_cuda
        and not dropout
        and boolean_mask
        and getattr(module, "is_causal", False)
        and (
            not kwargs
            or (
                not kwargs.get("output_attentions", False)
                and kwargs.get("s_aux") is None
                and kwargs.get("softcap") is None
                and kwargs.get("position_bias") is None
            )
        )
    )
    q_shape = query.shape
    head_dim = q_shape[-1]
    q_len = q_shape[-2]
    scale = head_dim**-0.5 if scaling is None else scaling
    causal = module.is_causal if is_causal is None else is_causal
    same_shape_self = head_dim == value.shape[-1] and q_len == key.shape[-2]

    if eligible and sliding_window is not None and same_shape_self and head_dim <= FLASH_MAX_HEAD_DIM:
        if q_len <= sliding_window:
            if q_shape[0] * q_len >= FA3_SLIDING_MIN_ROWS:
                out = _try_short_sliding_attention(
                    query,
                    key,
                    value,
                    attention_mask=attention_mask,
                    scale=scale,
                    causal=causal,
                    sliding_window=sliding_window,
                )
                if out is not None:
                    return out, None
        else:
            device = query.device
            sliding_backend = _effective_sliding_backend(head_dim, device)
            if sliding_backend in ("cute", "triton", "fa2"):
                autocast_on = torch.is_autocast_enabled(device.type)
                if autocast_on:
                    q_in, k_in, v_in = to_autocast_dtype(query, key, value)
                else:
                    q_in, k_in, v_in = query, key, value
                q_heads, kv_heads = q_shape[1], k_in.shape[1]
                if sliding_backend == "cute":
                    use_cute_sliding = (
                        cute_attention_unsupported(
                            q_in.dtype,
                            device,
                            head_dim,
                            q_heads,
                            kv_heads,
                            window_size=sliding_window,
                        )
                        is None
                    )
                    can_run = use_cute_sliding or (
                        split_head_unsupported(q_in.dtype, device, head_dim, q_heads, kv_heads) is None
                    )
                elif sliding_backend == "triton":
                    use_cute_sliding = False
                    can_run = split_head_unsupported(q_in.dtype, device, head_dim, q_heads, kv_heads) is None
                else:
                    use_cute_sliding = False
                    can_run = (
                        _fa2_available()
                        and q_in.dtype in SPLIT_HEAD_DTYPES
                        and head_dim % 8 == 0
                        and kv_heads >= 1
                        and q_heads % kv_heads == 0
                    )
                if can_run:
                    resolved = _causal_or_varlen_layout(q_in, k_in, attention_mask, causal, sliding_window)
                    if resolved is not None:
                        _, cu_seqlens, max_len = resolved
                        if use_cute_sliding:
                            out = _call_cute_attention(
                                q_in,
                                k_in,
                                v_in,
                                scale=scale,
                                window_size=sliding_window,
                                cu_seqlens=cu_seqlens,
                                max_seqlen=max_len if cu_seqlens is not None else None,
                                autocast_on=autocast_on,
                            )
                            return out, None
                        if sliding_backend in ("cute", "triton"):
                            out = _call_without_autocast(
                                split_head_attention,
                                autocast_on,
                                device.type,
                                q_in,
                                k_in,
                                v_in,
                                scale=scale,
                                window_size=sliding_window,
                                cu_seqlens=cu_seqlens,
                                max_seqlen=max_len if cu_seqlens is not None else None,
                            )
                            return out, None
                        return (
                            _fa2_sliding_attention(
                                q_in,
                                k_in,
                                v_in,
                                scale=scale,
                                window_size=sliding_window,
                                cu_seqlens=cu_seqlens,
                                max_seqlen=max_len if cu_seqlens is not None else None,
                            ),
                            None,
                        )

    mem_efficient_only = False
    matmul_within_budget = False
    if eligible and sliding_window is None:
        # Keep cuBLAS matmul attention within its 2 GiB score budget for Triton (or tiny B*S < 2048 for CuTe); route
        # wider calls to Blackwell CuTe/tcgen05 or Triton split-head FlashAttention instead of mem-efficient SDPA.
        matmul_within_budget = (
            q_shape[0] * q_shape[1] * q_len * key.shape[-2] * _SAVED_BYTES_PER_SCORE <= MATMUL_GLOBAL_BUDGET_BYTES
        )
        mem_efficient_only = head_dim == value.shape[-1] and (
            head_dim > FLASH_MAX_HEAD_DIM or not torch.backends.cuda.flash_sdp_enabled()
        )
        # On Hopper, unmasked calls take the wide-head kernels and chunked matmul attention, tuned and measured on H200.
        # Split-head FlashAttention serves no wide-head call there: its sm_90 tiles are untuned 32x32 defaults,
        # unmeasured against the per-document mem-efficient kernel the rest keep.
        chunked = mem_efficient_only and _chunked_causal_serves(query, key, attention_mask, causal)
        if chunked and q_shape[0] * q_len >= WIDE_HEAD_MIN_ROWS:
            out = _wide_head_attention(query, key, value, scale)
            if out is not None:
                return out, None
        if chunked and not matmul_within_budget:
            return _chunked_causal_attention(query, key, value, scale), None
        device = query.device
        if same_shape_self and head_dim > FLASH_MAX_HEAD_DIM and not _is_hopper_fast(device):
            wide_backend = _effective_wide_head_backend(device)
            if wide_backend in ("cute", "triton"):
                autocast_on = torch.is_autocast_enabled(device.type)
                if autocast_on:
                    q_in, k_in, v_in = to_autocast_dtype(query, key, value)
                else:
                    q_in, k_in, v_in = query, key, value
                use_cute_wide = (
                    wide_backend == "cute"
                    and (q_shape[0] * q_len >= _CUTE_GLOBAL_MIN_TOKENS or not matmul_within_budget)
                    and cute_attention_unsupported(q_in.dtype, device, head_dim, q_shape[1], k_in.shape[1]) is None
                )
                if use_cute_wide:
                    resolved = _causal_or_varlen_layout(q_in, k_in, attention_mask, causal, None)
                    if resolved is not None:
                        _, cu_seqlens, max_len = resolved
                        k_norm_weight = _gemma4_mla_k_norm_weight(module, head_dim)
                        if (
                            k_norm_weight is not None
                            and cute_d512_mla_unsupported(
                                q_in.dtype,
                                device,
                                head_dim,
                                q_shape[1],
                                k_in.shape[1],
                                head_dim_qk=128,
                                is_varlen=cu_seqlens is not None,
                            )
                            is None
                        ):
                            w_in = k_norm_weight if k_norm_weight.dtype == q_in.dtype else k_norm_weight.to(q_in.dtype)
                            out = _call_without_autocast(
                                cute_d512_gemma4_mla_attention,
                                autocast_on,
                                device.type,
                                q_in,
                                k_in,
                                v_in,
                                w_in,
                                scale=scale,
                                rotary_dim=128,
                                cu_seqlens=cu_seqlens,
                                max_seqlen=max_len if cu_seqlens is not None else None,
                            )
                        else:
                            out = _call_cute_attention(
                                q_in,
                                k_in,
                                v_in,
                                scale=scale,
                                window_size=None,
                                cu_seqlens=cu_seqlens,
                                max_seqlen=max_len if cu_seqlens is not None else None,
                                autocast_on=autocast_on,
                            )
                        return out, None
                if not matmul_within_budget and (
                    split_head_unsupported(q_in.dtype, device, head_dim, q_shape[1], k_in.shape[1]) is None
                ):
                    resolved = _causal_or_varlen_layout(q_in, k_in, attention_mask, causal, None)
                    if resolved is not None:
                        _, cu_seqlens, max_len = resolved
                        out = _call_without_autocast(
                            split_head_attention,
                            autocast_on,
                            device.type,
                            q_in,
                            k_in,
                            v_in,
                            scale=scale,
                            cu_seqlens=cu_seqlens,
                            max_seqlen=max_len if cu_seqlens is not None else None,
                        )
                        return out, None

    if mem_efficient_only and matmul_within_budget:
        return _matmul_global_attention(query, key, value, _materialize_mask(attention_mask), scale, causal), None
    if (
        eligible
        and query.shape[0] * query.shape[-2] >= FA3_SLIDING_MIN_ROWS
        and _fa3_sliding_serves(query, key, value, attention_mask, sliding_window)
    ):
        documents = sliding_documents(attention_mask, sliding_window)
        out = (
            None if documents is None else _fa3_sliding_attention(query, key, value, documents, sliding_window, scale)
        )
        if out is not None:
            return out, None
    if eligible and _flex_serves(module, query, key, value, attention_mask, sliding_window, scaling):
        block_masks = row_block_masks(attention_mask)
        if block_masks is not None:
            return _block_sparse_attention(query, key, value, block_masks, scaling), None
    if mem_efficient_only and _varlen_serves(query, key, attention_mask):
        documents = causal_documents(attention_mask)
        if documents is not None:
            return _varlen_causal_attention(query, key, value, documents, scale), None
    return ALL_ATTENTION_FUNCTIONS["sdpa"](
        module,
        query,
        key,
        value,
        _materialize_mask(attention_mask),
        dropout=dropout,
        scaling=scaling,
        is_causal=is_causal,
        **kwargs,
    )


def register_flex_sliding_attention() -> str:
    if SDPA_FLEX_SLIDING not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(SDPA_FLEX_SLIDING, flex_sliding_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(SDPA_FLEX_SLIDING, sdpa_flex_sliding_mask)
        logger.info(
            f"Registered attention '{SDPA_FLEX_SLIDING}': masked causal layers (sliding windows, packed "
            "documents) on compiled block-sparse FlexAttention, sliding windows on FA3 on Hopper, mem-efficient-only "
            "global layers on matmul attention or, past its budget, chunked matmul attention on Hopper and "
            "per-document mem-efficient attention on packed rows, the rest on SDPA."
        )
    return SDPA_FLEX_SLIDING


def flex_sliding_enabled() -> bool:
    return env_flag("HALO_FLEX_SLIDING", True)


def resolve_flex_sliding_attn_implementation(model_config, attn_implementation: str) -> str:
    """Taken where the run resolved to ``sdpa`` on CUDA for a model with sliding-window layers or a head wider than
    flash runs. Plain SDPA stays for a model whose every call carries what these kernels are not given (GptOss's sinks,
    Gemma 2's softcap), a class transformers does not declare backend-compatible (Inkling, whose calls carry a dense
    relative bias) and remote code, whose attention need not dispatch through the registry."""
    if (
        attn_implementation != "sdpa"
        or not torch.cuda.is_available()
        or not flex_sliding_enabled()
        or uses_gpt_oss_sinks(model_config)
        or has_attention_logit_softcap(model_config)
    ):
        return attn_implementation
    model_class = declared_model_class(model_config)
    if (
        model_class is None
        or not model_class.is_backend_compatible()
        or not (has_sliding_window_layers(model_config) or has_head_dim_beyond_flash(model_config))
    ):
        return attn_implementation
    return register_flex_sliding_attention()


def flex_attention_calls(model: torch.nn.Module) -> set[AttentionCall]:
    """The call arguments the compiled kernel's guards key on."""
    return {call for call in attention_calls(model) if _flex_runs(call)}


def _warm_wide_head_kernels(model: torch.nn.Module, device: torch.device | None) -> None:
    """Run the wide-head kernels forward and backward at :data:`MAX_SEQ` keys for each global call shape they serve:
    those chunks reach every row width a shorter sequence's do, so no width compiles mid-run. Always in bf16, the
    kernels' one dtype, which an fp32 run reaches under bf16 autocast."""
    if not is_hopper_gpu() or not env_flag("HALO_CHUNKED_CAUSAL", True):
        return
    shapes = {
        (call.heads, call.kv_heads, call.head_dim)
        for call in attention_calls(model)
        if call.window is None and call.head_dim == call.v_head_dim > FLASH_MAX_HEAD_DIM
    }
    if shapes and device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    warmed = 0
    for heads, kv_heads, dim in sorted(shapes):
        query = torch.zeros(1, heads, MAX_SEQ, dim, device=device, dtype=torch.bfloat16, requires_grad=True)
        key, value = (
            torch.zeros(1, kv_heads, MAX_SEQ, dim, device=device, dtype=torch.bfloat16, requires_grad=True)
            for _ in "kv"
        )
        if supports_wide_head_causal_attention(query, key, value):
            WideHeadCausalAttention.apply(query, key, value, 1.0).sum().backward()
            warmed += 1
    if warmed:
        logger.info(f"Compiled the wide-head causal attention kernels of {warmed} call shape(s)")


def split_head_attention_calls(model: torch.nn.Module) -> set[AttentionCall]:
    """The wide-head and Triton-served sliding calls whose Triton binaries the warm-up compiles. On Hopper no wide-head
    call takes split-head, so none is compiled there."""
    wide_triton = _effective_wide_head_backend() == "triton" and not is_hopper_gpu()
    calls: set[AttentionCall] = set()
    for call in attention_calls(model):
        if call.softcap is not None or call.head_dim != call.v_head_dim:
            continue
        is_wide_triton = call.window is None and call.head_dim > FLASH_MAX_HEAD_DIM and wide_triton
        is_sliding_triton = (
            call.window is not None
            and call.head_dim <= FLASH_MAX_HEAD_DIM
            and _effective_sliding_backend(call.head_dim) == "triton"
        )
        if is_wide_triton or is_sliding_triton:
            calls.add(call)
    return calls


def cute_attention_calls(model: torch.nn.Module) -> set[AttentionCall]:
    """The wide-head and Blackwell sliding calls whose CuTe/tcgen05 binaries the warm-up compiles."""
    wide_cute = _effective_wide_head_backend() == "cute"
    calls: set[AttentionCall] = set()
    for call in attention_calls(model):
        if call.softcap is not None or call.head_dim != call.v_head_dim:
            continue
        is_wide_cute = call.window is None and call.head_dim > FLASH_MAX_HEAD_DIM and wide_cute
        is_sliding_cute = (
            call.window is not None
            and call.head_dim <= FLASH_MAX_HEAD_DIM
            and _effective_sliding_backend(call.head_dim) == "cute"
        )
        if is_wide_cute or is_sliding_cute:
            calls.add(call)
    return calls


def fa4_short_causal_calls(model: torch.nn.Module) -> set[AttentionCall]:
    """The sliding-window calls whose windowless FA4 kernel the warm-up compiles for ``seq_len <= window``."""
    if (
        _sliding_attn_backend() != "auto"
        or not is_blackwell_gpu()
        or not _fa4_available()
        or torch.are_deterministic_algorithms_enabled()
        or flash_attention_deterministic()
    ):
        return set()
    return {
        call
        for call in attention_calls(model)
        if call.window is not None
        and call.softcap is None
        and call.head_dim == call.v_head_dim
        and call.head_dim in _FA4_SHORT_CAUSAL_HEAD_DIMS
        and call.kv_heads >= 1
        and call.heads % call.kv_heads == 0
        and not (
            call.head_dim == _TUNED_HEAD_DIM
            and _cute_stack_available()
            and _use_hd256_fused_bwd(
                call.heads, call.kv_heads, call.window, window_size=None, is_varlen=False, max_seqlen=None
            )
        )
    }


def _warm_fa4_short_causal_kernels(
    calls: set[AttentionCall], *, dtype: torch.dtype, device: torch.device
) -> None:
    """Warm FA4's windowless dense causal kernels for short sliding calls, covering forward-only, training across
    ``FLASH_ATTENTION_BWD_PACK_GQA`` choices, and single-tile rows so no rank JIT-compiles mid-run."""
    try:
        pack_choices = _fa4_bwd_pack_gqa_choices()
        geometries: dict[tuple[int, int, int, float | None], int] = {}
        for call in sorted(calls, key=str):
            key = (call.heads, call.kv_heads, call.head_dim, call.scaling)
            geometries[key] = max(geometries.get(key, 0), call.window or WARMUP_MIN_SEQ_LEN)
        warmed = 0
        for (heads, kv_heads, head_dim, scaling), max_window in geometries.items():
            scale = head_dim**-0.5 if scaling is None else scaling
            lengths = sorted({min(max_window, WARMUP_MIN_SEQ_LEN), min(max_window, _FA4_QUERY_TILE_ROWS)})
            for length in lengths:
                q = torch.randn(1, heads, length, head_dim, device=device, dtype=dtype)
                k = torch.randn(1, kv_heads, length, head_dim, device=device, dtype=dtype)
                v = torch.randn(1, kv_heads, length, head_dim, device=device, dtype=dtype)
                with torch.no_grad():
                    _fa4_short_causal_attention(q, k, v, scale=scale)
                q, k, v = (t.requires_grad_() for t in (q, k, v))
                for choice in pack_choices:
                    with env_pinned(FA4_BWD_PACK_GQA_ENV, choice):
                        out = _fa4_short_causal_attention(q, k, v, scale=scale)
                        out.sum().backward()
                warmed += 1
        if warmed:
            torch.cuda.synchronize()
            logger.info(
                f"Compiled the {SDPA_FLEX_SLIDING} FA4 short-causal kernels of {len(geometries)} geometry(s) "
                f"(dtype={dtype}, bwd_pack_gqa={pack_choices}, lengths={warmed})"
            )
    except Exception as e:
        logger.warning(f"FA4 short-causal kernel warmup skipped (non-fatal): {type(e).__name__}: {e}")


def warm_flex_sliding_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile the training and forward-only graphs of each masked call, the Hopper wide-head kernels, and the Triton /
    CuTe / FA4 short-causal binaries of each served call, so no rank compiles mid-run, and record the deterministic mode
    FlexAttention compiled under. Rank-local; the caller fences it."""
    global _warmed_deterministic
    if effective_attn_implementation(model.config) != SDPA_FLEX_SLIDING:
        return
    _warm_wide_head_kernels(model, device)
    calls = flex_attention_calls(model)
    triton_calls = split_head_attention_calls(model)
    cute_calls = cute_attention_calls(model)
    fa4_calls = fa4_short_causal_calls(model)
    if not calls and not triton_calls and not cute_calls and not fa4_calls:
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    if calls:
        for call in sorted(calls, key=str):
            span = max(call.window or 0, _TILE)
            seq = 2 * span + 3  # past the window and a tile, off the tile edge (the padded path)
            positions = torch.arange(seq, device=device)
            document = positions >= span  # two documents
            mask = (positions[None] <= positions[:, None]) & (document[None] == document[:, None])
            if call.window:
                mask &= positions[:, None] - positions[None] < call.window
            block_masks = row_block_masks(mask[None, None])
            q_shape, k_shape = (1, call.heads, seq, call.head_dim), (1, call.kv_heads, seq, call.head_dim)
            v_shape = (1, call.kv_heads, seq, call.v_head_dim)
            for records_grad in (True, False):
                q = torch.zeros(q_shape, device=device, dtype=dtype, requires_grad=records_grad)
                k = torch.zeros(k_shape, device=device, dtype=dtype, requires_grad=records_grad)
                v = torch.zeros(v_shape, device=device, dtype=dtype, requires_grad=records_grad)
                outs = [_block_sparse_attention(q, k, v, block_masks, call.scaling)]
                # FA3 kernels load on their first launch, which would otherwise be a step's first sliding layer.
                if _fa3_sliding_serves(q, k, v, mask[None, None], call.window):
                    scale = call.head_dim**-0.5 if call.scaling is None else call.scaling
                    documents = sliding_documents(mask[None, None], call.window)
                    outs.append(_fa3_sliding_attention(q, k, v, documents, call.window, scale))
                if records_grad:
                    sum(out.sum() for out in outs if out is not None).backward()
        _warmed_deterministic = torch.are_deterministic_algorithms_enabled()
        logger.info(
            f"Compiled the {SDPA_FLEX_SLIDING} FlexAttention kernels of {len(calls)} call(s) (training and "
            "forward-only)" + (", and loaded FA3's sliding-window kernels" if _hopper_fa3_varlen() is not None else "")
        )
    if triton_calls and device.type == "cuda" and dtype in SPLIT_HEAD_DTYPES:
        warmed = 0
        for call in sorted(triton_calls, key=str):
            if split_head_unsupported(dtype, device, call.head_dim, call.heads, call.kv_heads) is None:
                warm_split_head_kernels(
                    device, dtype, call.heads, call.kv_heads, call.head_dim, window_size=call.window
                )
                warmed += 1
        if warmed:
            logger.info(f"Compiled the {SDPA_FLEX_SLIDING} Triton split-head kernels of {warmed} call(s)")
    if cute_calls and device.type == "cuda" and dtype in SPLIT_HEAD_DTYPES:
        warmed = 0
        for call in sorted(cute_calls, key=str):
            if (
                cute_attention_unsupported(
                    dtype, device, call.head_dim, call.heads, call.kv_heads, window_size=call.window
                )
                is None
            ):
                warm_cute_attention_kernels(
                    device, dtype, call.heads, call.kv_heads, call.head_dim, window_size=call.window
                )
                if (
                    call.window is None
                    and call.head_dim == 512
                    and env_flag("HALO_CUTE_D512_MLA", True)
                    and cute_d512_mla_unsupported(
                        dtype, device, call.head_dim, call.heads, call.kv_heads, head_dim_qk=128
                    )
                    is None
                ):
                    warm_cute_d512_mla_kernels(
                        device, dtype, call.heads, call.kv_heads, head_dim_qk=128, head_dim_v=512
                    )
                warmed += 1
        if warmed:
            logger.info(f"Compiled the {SDPA_FLEX_SLIDING} CuTe/tcgen05 attention kernels of {warmed} call(s)")
    if fa4_calls and device.type == "cuda" and dtype in SPLIT_HEAD_DTYPES:
        _warm_fa4_short_causal_kernels(fa4_calls, dtype=dtype, device=device)


def reject_full_determinism_after_warmup(full_determinism: bool) -> None:
    """Call before ``Trainer.__init__`` turns it on. Dynamo guards on the mode, so each rank would recompile at its own
    first long masked call while its peers wait in the next collective."""
    if full_determinism and _warmed_deterministic is False:
        raise ValueError(
            f"full_determinism: true cannot run with the {SDPA_FLEX_SLIDING} attention this model was built with: "
            "its FlexAttention graphs were compiled at load without deterministic mode, which full_determinism "
            "turns on afterwards, so each rank would recompile them at its own first long masked call while its "
            "peers wait in the next collective (a DeepEP dispatch times out). Set HALO_FLEX_SLIDING=0 to build "
            "the model on plain SDPA, or drop full_determinism."
        )
