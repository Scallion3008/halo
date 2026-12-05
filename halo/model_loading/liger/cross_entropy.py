"""Liger-backed cross-entropy scoped to ``transformers.loss.loss_utils``, the fused-loss forward every
toolkit causal-LM spec installs, and the fused head loss a caller scoring hidden states itself runs."""

from __future__ import annotations

import functools
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from liger_kernel.transformers import LigerCrossEntropyLoss
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss, unpack_cross_entropy_result
from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
from transformers.loss import loss_utils

from halo.env import env_flag
from halo.kernels.chunked_head_loss import chunked_head_cross_entropy, warm_chunked_head_ce_kernels
from halo.kernels.logprobs import (
    LABEL_IGNORE_INDEX,
    chunked_token_sum,
    cross_entropy_sum,
    logit_chunk_rows,
)
from halo.models.head_transform import HeadTransform, resolve_head_transform, resolve_head_transform_spec
from halo.models.introspection.config_access import get_config_field
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import resolve_cache_name, takes_legacy_cache_names

# Captured before any patch so the CPU / unsupported-kwarg fallback below cannot recurse.
_TORCH_CROSS_ENTROPY = F.cross_entropy
_COMPOSITE_LCE_MARKER = "_halo_composite_lce_forward"
_LOSS_ONLY_KWARGS = frozenset({"num_items_in_batch", "ignore_index"})
_COARSE_HEAD_DTYPES = (torch.bfloat16, torch.float16)


@functools.lru_cache(maxsize=1)
def _default_ce():
    return LigerCrossEntropyLoss(ignore_index=LABEL_IGNORE_INDEX, reduction="mean")


def liger_cross_entropy(
    input: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
    size_average: bool | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    reduce: bool | None = None,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Drop-in ``F.cross_entropy`` backed by Liger; CPU tensors and deprecated ``size_average``/``reduce`` stay on
    torch, as Liger is Triton/CUDA-only."""
    if not input.is_cuda or size_average is not None or reduce is not None:
        return _TORCH_CROSS_ENTROPY(
            input,
            target,
            weight=weight,
            size_average=size_average,
            ignore_index=ignore_index,
            reduce=reduce,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )
    if weight is not None or (ignore_index, reduction, label_smoothing) != (LABEL_IGNORE_INDEX, "mean", 0.0):
        return LigerCrossEntropyLoss(
            weight=weight,
            ignore_index=ignore_index,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )(input, target)
    return _default_ce()(input, target)


class _AttributeOverride:
    """Read-through view of a module with attributes replaced; writes reach the wrapped module, so a later writer
    through ``torch.nn`` (upstream Liger's appliers) mutates the real one."""

    def __init__(self, wrapped, **overrides):
        object.__setattr__(self, "_wrapped", wrapped)
        object.__setattr__(self, "_overrides", overrides)

    def __getattr__(self, name: str):
        overrides = self.__dict__["_overrides"]
        return overrides[name] if name in overrides else getattr(self.__dict__["_wrapped"], name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self.__dict__["_wrapped"], name, value)


# ``loss_utils`` reaches cross-entropy only as ``nn.functional.cross_entropy``, so overriding its ``nn`` global
# redirects that call alone. Assigning ``torch.nn.functional.cross_entropy`` would swap the kernel process-wide,
# including CP's fp32 loss and any 3-D or soft-target call, which this replacement cannot serve.
_LOSS_UTILS_NN = _AttributeOverride(
    nn, functional=_AttributeOverride(nn.functional, cross_entropy=liger_cross_entropy)
)


def patch_loss_utils_cross_entropy() -> None:
    """Route ``transformers.loss.loss_utils``' cross-entropy through Liger. Idempotent."""
    loss_utils.nn = _LOSS_UTILS_NN


def _resolve_fused_scoring(model: nn.Module, skip_logits: bool | None, has_labels: bool) -> tuple[bool, HeadTransform]:
    """Whether a forward scores through the fused loss (unset, a training forward with labels does), and the family's
    head transform; checked before the backbone runs."""
    if skip_logits and not has_labels:
        raise ValueError("skip_logits is True, but labels and shift_labels are None")
    if skip_logits is None:
        skip_logits = model.training and has_labels
    transform = resolve_head_transform_spec(type(model)).transform(model.config)
    if skip_logits:
        head = model.get_output_embeddings()
        if not isinstance(head, nn.Linear) or type(head).forward is not nn.Linear.forward:
            skip_logits = False
        elif head.bias is not None and transform.logit_scale is not None:
            raise ValueError(
                f"Liger fused_linear_cross_entropy cannot reproduce the head of {type(model).__name__} "
                f"({transform}): its logit_scale multiplies a biased lm_head, so it cannot fold onto the hidden "
                f"states. Set fused_linear_cross_entropy: false in liger_kernel_config."
            )
    return skip_logits, transform


def _resolve_router_logits_flag(model: nn.Module, explicit: bool | None, router_aux_loss_in_head: bool) -> bool | None:
    """The ``output_router_logits`` to forward as the family's head does: an explicit value as given, True where only
    the config asks, else ``None`` (the backbone resolves an omitted flag from the config)."""
    requested = explicit if explicit is not None else get_config_field(model.config, "output_router_logits", False)
    if requested and router_aux_loss_in_head:
        raise ValueError(
            f"Liger fused_linear_cross_entropy on {type(model).__name__} requires "
            f"output_router_logits=False: the fused loss replaces the lm_head projection the "
            f"family's own head runs before assembling a router aux loss, so nothing would add "
            f"that term to the objective. Use moe_balancing: bias_update (or none), or set "
            f"fused_linear_cross_entropy: false in liger_kernel_config."
        )
    if explicit is not None:
        return explicit
    return True if requested else None


def _uses_coarse_chunked_head_loss() -> bool:
    return env_flag("HALO_COARSE_CHUNKED_HEAD_LOSS", True)


def _can_use_coarse_chunked_head_loss(hidden_states: torch.Tensor, head: nn.Linear, kwargs: dict) -> bool:
    """Whether a plain ``LigerForCausalLMLoss`` call can route through ``chunked_head_cross_entropy`` with identical
    shift semantics, ``num_items_in_batch`` normalization, and ``token_accuracy``."""
    if not _uses_coarse_chunked_head_loss():
        return False
    if not (hidden_states.is_cuda and head.weight.is_cuda):
        return False
    compute_dtype = (
        torch.get_autocast_dtype("cuda")
        if torch.is_autocast_enabled("cuda") and hidden_states.dtype != torch.float64
        else hidden_states.dtype
    )
    if compute_dtype not in _COARSE_HEAD_DTYPES:
        return False
    if kwargs.get("ce_weight") is not None:
        return False
    if kwargs.get("label_smoothing", 0.0) or kwargs.get("lse_square_scale", 0.0) or kwargs.get("z_loss_weight", 0.0):
        return False
    if kwargs.get("return_z_loss", False) or kwargs.get("use_token_scaling", False):
        return False
    if kwargs.get("final_logit_softcapping") is not None or kwargs.get("softcap") is not None:
        return False
    if kwargs.get("accum_dtype") is not None or kwargs.get("return_predicted_tokens", False):
        return False
    if "reduction" in kwargs:
        return False
    return kwargs.get("chunk_mem_const", 1) == 1


def _warm_coarse_chunked_head_loss(model: nn.Module) -> None:
    """Compile the chunked-head Triton kernels for ``model``'s LM head once at load time."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    if not isinstance(head, nn.Linear) or not head.weight.is_cuda:
        return
    if head.weight.dtype not in _COARSE_HEAD_DTYPES:
        return
    transform = resolve_head_transform_spec(type(base)).transform(base.config)
    needs_transformed = transform.softcap is not None or transform.vocab_size is not None or head.bias is not None
    if not needs_transformed and not _uses_coarse_chunked_head_loss():
        return
    vocab_size = head.weight.shape[0]
    if transform.vocab_size is not None and transform.vocab_size < vocab_size:
        vocab_size = transform.vocab_size
    warm_chunked_head_ce_kernels(
        vocab_size,
        head.weight.dtype,
        head.weight.device,
        has_bias=head.bias is not None,
        has_logit_scale=transform.logit_scale is not None,
        has_softcap=transform.softcap is not None,
        return_predicted_tokens=True,
    )


def _fused_transformed_causal_lm_loss(
    head: nn.Linear,
    transform: HeadTransform,
    hidden_states: torch.Tensor,
    labels,
    shift_labels,
    kwargs: dict,
    *,
    return_token_accuracy: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Shifted causal-LM loss and optional token accuracy under ``HeadTransform`` (including softcap and vocab
    truncation), matching ``ForCausalLMLoss`` / ``LigerForCausalLMLoss`` normalization without materializing the
    ``[N, V]`` logits plane or syncing the host."""
    ignore_index = kwargs.get("ignore_index", LABEL_IGNORE_INDEX)
    if shift_labels is not None:
        targets = shift_labels
    else:
        # Pad on the right and shift left like LigerForCausalLMLoss so hidden_states stays contiguous and aligned
        # (e.g. 4096 instead of 4095) without copying hidden_states[:, :-1, :] when batch > 1.
        targets = F.pad(labels, (0, 1), value=ignore_index)[..., 1:].contiguous()
    if targets.device != hidden_states.device:
        targets = targets.to(hidden_states.device)

    flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
    flat_targets = targets.reshape(-1)
    loss, predicted_tokens = chunked_head_cross_entropy(
        flat_hidden,
        head.weight,
        flat_targets,
        head.bias,
        ignore_index=ignore_index,
        softcap=transform.softcap,
        logit_scale=transform.logit_scale,
        hidden_scale=transform.hidden_scale,
        vocab_size=transform.vocab_size,
        num_items_in_batch=kwargs.get("num_items_in_batch"),
        return_predicted_tokens=return_token_accuracy,
    )
    if not return_token_accuracy or predicted_tokens is None:
        return loss, None
    valid = flat_targets != ignore_index
    num_valid = valid.sum()
    correct = ((predicted_tokens == flat_targets) & valid).sum(dtype=torch.float32)
    token_accuracy = correct / num_valid.to(torch.float32).clamp_min(1.0)
    return loss, token_accuracy


def _fused_causal_lm_loss(
    model: nn.Module, transform: HeadTransform, hidden_states: torch.Tensor, labels, shift_labels, kwargs: dict
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The fused loss and token accuracy over the kept hidden states, applying the family's head transform."""
    head = model.get_output_embeddings()
    if transform.softcap is not None or transform.vocab_size is not None or head.bias is not None:
        return _fused_transformed_causal_lm_loss(head, transform, hidden_states, labels, shift_labels, kwargs)
    if _can_use_coarse_chunked_head_loss(hidden_states, head, kwargs):
        return _fused_transformed_causal_lm_loss(
            head,
            transform,
            hidden_states,
            labels,
            shift_labels,
            kwargs,
            return_token_accuracy=bool(kwargs.get("return_token_accuracy", False)),
        )
    # LigerForCausalLMLoss applies the shift, the `num_items_in_batch` normalisation matching ForCausalLMLoss (a mean
    # would normalise per-rank, scaling the loss by world_size), and the token accuracy TRL reads under
    # use_liger_kernel.
    fused_hidden_states = transform.scale_hidden(hidden_states)
    if transform.logit_scale is not None:
        fused_hidden_states = fused_hidden_states * transform.logit_scale
    result = LigerForCausalLMLoss(
        hidden_states=fused_hidden_states,
        lm_head_weight=head.weight,
        labels=labels,
        shift_labels=shift_labels,
        # Off the head, as a composite wrapper's `config.hidden_size` is the wrapper's.
        hidden_size=head.weight.shape[-1],
        **kwargs,
    )
    loss, _, token_accuracy, _ = unpack_cross_entropy_result(result)
    return loss, token_accuracy


def build_composite_lce_forward(
    original_forward: Callable,
    *,
    router_aux_loss_in_head: bool = False,
) -> Callable:
    """Fused-loss wrapper for a multimodal ``*ForConditionalGeneration`` forward. Keeps the original forward intact
    when logits are requested (eval, inference, ``skip_logits=False``) and runs the backbone + fused transformed head
    loss during labelled training so the ``[B*S, V]`` logits plane never materializes."""
    if getattr(original_forward, _COMPOSITE_LCE_MARKER, False):
        return original_forward

    @takes_legacy_cache_names
    def composite_lce_forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        skip_logits: bool | None = None,
        **kwargs,
    ):
        shift_labels = kwargs.get("shift_labels")
        explicit_router_logits = kwargs.get("output_router_logits")
        skip, transform = _resolve_fused_scoring(self, skip_logits, labels is not None or shift_labels is not None)
        if not skip:
            orig_cache_name = resolve_cache_name(original_forward)
            return original_forward(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                **({orig_cache_name: cache} if cache is not None else {}),
                **kwargs,
            )

        router_logits_flag = _resolve_router_logits_flag(self, explicit_router_logits, router_aux_loss_in_head)
        backbone_kwargs = {k: v for k, v in kwargs.items() if k not in _LOSS_ONLY_KWARGS and k != "shift_labels"}
        loss_kwargs = {k: v for k, v in kwargs.items() if k in _LOSS_ONLY_KWARGS}
        if router_logits_flag is not None:
            backbone_kwargs["output_router_logits"] = router_logits_flag

        backbone = hidden_state_backbone(self)
        if backbone is None:
            raise ValueError(f"{type(self).__name__} exposes no backbone distinct from its head.")
        cache_name = resolve_cache_name(backbone.forward)
        outputs = backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **{cache_name: cache},
            **backbone_kwargs,
        )

        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        kept_hidden_states = outputs.last_hidden_state[:, slice_indices, :]
        loss, token_accuracy = _fused_causal_lm_loss(
            self, transform, kept_hidden_states, labels, shift_labels, loss_kwargs
        )
        return LigerMoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            token_accuracy=token_accuracy,
            logits=None,
            cache=getattr(outputs, cache_name, None),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=getattr(outputs, "router_logits", None),
        )

    setattr(composite_lce_forward, _COMPOSITE_LCE_MARKER, True)
    register_kernel_warmup(_warm_coarse_chunked_head_loss)
    return composite_lce_forward


def build_lce_forward(router_aux_loss_in_head: bool = False, fp32_logits: bool = False) -> Callable:
    """A fused-loss ``forward`` applying the family's head transform. A logit scale folds onto the hidden states
    (``(s·h) @ Wᵀ == s·(h @ Wᵀ)``), bit-exact in bf16 for power-of-two scales; a softcap or vocabulary cut is refused.
    ``router_aux_loss_in_head`` refuses ``output_router_logits``, since nothing would add that term to the
    objective. ``fp32_logits`` casts the logits of a forward that returns them, as the family's own head does. The
    backbone takes and returns the cache under the name its forward declares, since remote code keeps the legacy one."""

    @takes_legacy_cache_names
    def lce_forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        skip_logits: bool | None = None,
        **kwargs,
    ) -> LigerMoeCausalLMOutputWithPast:
        shift_labels = kwargs.pop("shift_labels", None)
        # From kwargs: `honors_router_logits_flag` looks for this parameter on the forward, and declaring it would
        # report that a family whose head lacks it honors the flag, moving its router balancing off `bias_update`.
        explicit_router_logits = kwargs.pop("output_router_logits", None)
        skip_logits, transform = _resolve_fused_scoring(
            self, skip_logits, labels is not None or shift_labels is not None
        )
        router_logits_flag = _resolve_router_logits_flag(self, explicit_router_logits, router_aux_loss_in_head)
        if router_logits_flag is not None:
            kwargs["output_router_logits"] = router_logits_flag

        cache_name = resolve_cache_name(self.model.forward)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **{cache_name: cache},
            **kwargs,
        )

        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        kept_hidden_states = outputs.last_hidden_state[:, slice_indices, :]
        logits = loss = token_accuracy = None
        if skip_logits:
            loss, token_accuracy = _fused_causal_lm_loss(
                self, transform, kept_hidden_states, labels, shift_labels, kwargs
            )
        else:
            logits = transform.project(self.lm_head, kept_hidden_states)
            if fp32_logits:
                logits = logits.float()
            if labels is not None or shift_labels is not None:
                loss = self.loss_function(
                    logits=logits, labels=labels, shift_labels=shift_labels, vocab_size=logits.shape[-1], **kwargs
                )

        # Liger's own output class: TRL reads token_accuracy off it whenever use_liger_kernel is on.
        return LigerMoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            token_accuracy=token_accuracy,
            logits=logits,
            cache=getattr(outputs, cache_name),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=getattr(outputs, "router_logits", None),
        )

    register_kernel_warmup(_warm_coarse_chunked_head_loss)
    return lce_forward


class FusedHeadLossUnavailable(ValueError):
    """Liger's fused linear cross-entropy cannot reproduce a model's head path; the message says why."""


def fused_head_ce_sum(
    head: nn.Linear,
    transform: HeadTransform,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    frozen_head: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The fp32 cross-entropy summed over the rows of ``hidden`` under ``transform.project(head, hidden)``, and each
    supervised row's argmax (``-1`` when ignored), through Liger's fused linear cross-entropy: a loop over row chunks,
    each a head GEMM and a Triton cross-entropy kernel that writes the gradients in the forward, so no ``[N, V]`` logits
    plane exists. A logit scale needs a bias-free head; the softcap runs in the cross-entropy kernel. ``frozen_head``
    leaves the head out of the graph, as Liger keys the weight gradient on the weight's ``requires_grad``."""
    weight, bias = transform.kept_rows(head.weight, head.bias)
    if frozen_head:
        weight, bias = weight.detach(), None if bias is None else bias.detach()
    fused_hidden = transform.scale_hidden(hidden)
    if transform.logit_scale is not None:
        fused_hidden = fused_hidden * transform.logit_scale
    result = liger_fused_linear_cross_entropy(
        fused_hidden,
        weight,
        targets,
        bias,
        ignore_index=LABEL_IGNORE_INDEX,
        reduction="sum",
        softcap=transform.softcap,
        accum_dtype=torch.float32,
        return_predicted_tokens=True,
    )
    return result.loss, result.predicted_tokens


def fused_head_loss(model: nn.Module) -> Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """:func:`fused_head_ce_sum` bound to ``model``'s head. Raises :class:`FusedHeadLossUnavailable` on a PEFT tuner or
    a low-precision module on the output embedding, an unverifiable head path, or a logit scale over a biased head."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    if not isinstance(head, nn.Linear) or type(head).forward is not nn.Linear.forward:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s output embedding is a {type(head).__name__}, not a plain nn.Linear"
        )
    if any(getattr(module, "base_layer", None) is head for module in base.modules()):
        raise FusedHeadLossUnavailable(
            f"a PEFT tuner wraps {type(base).__name__}'s output embedding, whose delta the kernel would drop"
        )
    try:
        transform = resolve_head_transform(base)
    except (TypeError, ValueError) as error:
        raise FusedHeadLossUnavailable(str(error)) from error
    if transform.logit_scale is not None and head.bias is not None:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s logit scale multiplies a biased head, so it cannot fold onto the hidden states"
        )
    return functools.partial(fused_head_ce_sum, head, transform)


def head_token_ce_sum(model: nn.Module, *, fused: bool) -> Callable[..., torch.Tensor]:
    """``(hidden [N, H], targets [N], *, frozen_head) -> fp32 CE sum`` under ``model``'s head path, for hidden states
    the forward's own loss does not score: Liger's fused linear cross-entropy where ``fused`` and the rows sit on a GPU,
    else chunked fp32 logits, the fallback CP and PP use. An empty plane skips Liger, whose chunking divides by its
    length."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    transform = resolve_head_transform(base)
    chunk_rows = logit_chunk_rows(head.out_features)
    fused_loss = fused_head_loss(base) if fused else None

    def chunk_ce(frozen_head: bool, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        project = head
        if frozen_head:
            weight, bias = head.weight.detach(), None if head.bias is None else head.bias.detach()
            project = functools.partial(F.linear, weight=weight, bias=bias)
        return cross_entropy_sum(transform.project(project, hidden), targets)

    def score(hidden: torch.Tensor, targets: torch.Tensor, *, frozen_head: bool = False) -> torch.Tensor:
        if fused_loss is not None and hidden.is_cuda and targets.numel() > 0:
            return fused_loss(hidden, targets, frozen_head=frozen_head)[0]
        return chunked_token_sum(functools.partial(chunk_ce, frozen_head), hidden, targets, chunk_rows)

    return score
