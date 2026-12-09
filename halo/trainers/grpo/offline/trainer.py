# Copyright 2024 White Circle
#
# Licensed under the Halo License (the "License"): the Apache License, Version 2.0
# (a copy is provided in APACHE-2.0.txt), as modified by, and subject to, the
# Supplemental Terms in the LICENSE file at the root of this repository.
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Offline GRPO over stored completions and rewards. Full fine-tuning scores raw run-start reference log-probs once and
checkpoints them; CP owns token shards of the same rows, and every micro-batch divides by its share of the optimizer
step's denominator."""

import logging
from collections.abc import Callable
from typing import Any, Union

import datasets
import torch
import torch.nn.functional as F
from peft import PeftConfig
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, IterableDataset
from transformers import (
    BaseImageProcessor,
    EvalPrediction,
    FeatureExtractionMixin,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    ProcessorMixin,
    Trainer,
    TrainerCallback,
)
from trl.trainer.utils import disable_dropout_in_model, selective_log_softmax

from halo.callbacks.variable_scheduler import VariableSchedulerCallback
from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.data.collators.offline_grpo import (
    REF_PER_TOKEN_LOGPS_COLUMN,
    OfflineGRPOCPDataCollatorWithPadding,
    OfflineGRPODataCollatorWithPadding,
)
from halo.distributed.context_parallel.sequence_chunks import cp_chunk_bounds, cp_sum_rows
from halo.distributed.parallelism_config import ParallelismConfig
from halo.hardware import is_hopper_gpu
from halo.kernels.log_softmax_warmup import warm_selective_log_softmax
from halo.kernels.logprobs import LABEL_IGNORE_INDEX, loss_token_counts_per_row
from halo.model_loading.parallel.frozen_models import place_and_freeze
from halo.model_loading.parallel.peft_setup import peft_bf16_autocast, prepare_policy_model
from halo.model_loading.parallel.whole_model import resolve_trainer_model
from halo.models.attention.selection import flash_kernel
from halo.models.families.qwen3 import install_qwen3_qk_norm_rope
from halo.models.introspection.context_window import is_bounded_length
from halo.models.introspection.unwrapping import unwrap_framework_wrappers
from halo.models.segment_markers import (
    SegmentMarkers,
    has_dense_packing_leak,
    packing_isolation_is_measured,
    segment_markers_for,
)
from halo.runtime.collectives import all_gather_cat
from halo.runtime.ranks import is_global_main_process
from halo.trainers.construction.training_args_overrides import keep_all_dataset_columns
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.full_logits_memory import LogitsWidth
from halo.trainers.grpo.logprob_scoring import LogprobScoringMixin
from halo.trainers.grpo.objective.advantages import GROUP_ADVANTAGE_METHODS
from halo.trainers.grpo.objective.offline_loss import (
    LOSS_TYPES,
    PG_FORMULATIONS,
    clamp_negative_advantage_logps,
    offline_loss,
    offline_loss_normalizer,
    offline_token_objective,
)
from halo.trainers.grpo.offline.group_rows import tokenize_offline_splits
from halo.trainers.grpo.offline.group_sampler import GroupedLoaderMixin
from halo.trainers.grpo.offline.offline_rules import (
    forwards_rows_alone,
    reject_encoder_decoder,
    reject_offline_cp_options,
    reject_offline_pp_options,
    reject_unsupported_reference_input,
    require_tokenizer,
    resolve_pp_max_length,
)
from halo.trainers.grpo.offline.pipeline_loss import OfflineGRPOPipelineMixin
from halo.trainers.grpo.offline.reference import OfflineGRPOReferenceMixin
from halo.trainers.grpo.packed_forward import build_packed_rows
from halo.trainers.metrics.world_metrics import WorldMetrics

logger = logging.getLogger(__name__)


class OfflineGRPOTrainer(
    LogprobScoringMixin,
    OfflineGRPOPipelineMixin,
    GroupedLoaderMixin,
    OfflineGRPOReferenceMixin,
    DistributedTrainerMixin,
    Trainer,
):
    """Full fine-tuning freezes run-start per-token reference scores in each checkpoint; PEFT scores its base with
    adapters disabled; native expert LoRA uses an explicit frozen base model."""

    _tag_names = ["trl", "offline-grpo"]

    # Single-forward objective whose denominators come from batch metadata alone; the KL reference
    # is scored by the shared reference sweep before training.
    PP_REFUSAL = None
    SUPPORTS_CP = True
    POLICY_GRADIENT_LOSS = True
    # Each micro-batch divides by its share of the step's denominator, so the parent's grad-accum division stands.
    LOSS_IS_OWN_MEAN = True

    # Buffered per-sample key → logged sign prefixes (unclamped: negative side only, where it binds).
    _SIGN_METRIC_KEYS = {
        "logps": ("positive", "negative"),
        "pg_objective": ("positive", "negative"),
        "logps_unclamped": ("negative",),
        "kl": ("positive", "negative"),
        "ref_logps": ("positive", "negative"),
        "ref_logps_unclamped": ("negative",),
    }

    def __init__(
        self,
        model: PreTrainedModel | nn.Module = None,
        args: OfflineGRPOConfig = None,
        train_dataset: Union[Dataset, IterableDataset, "datasets.Dataset"] | None = None,
        eval_dataset: Union[Dataset, dict[str, Dataset], "datasets.Dataset"] | None = None,
        processing_class: PreTrainedTokenizerBase
        | BaseImageProcessor
        | FeatureExtractionMixin
        | ProcessorMixin
        | None = None,
        model_init: Callable[[], PreTrainedModel] | None = None,
        compute_loss_func: Callable | None = None,
        compute_metrics: Callable[[EvalPrediction], dict] | None = None,
        callbacks: list[TrainerCallback] | None = None,
        optimizers: tuple[torch.optim.Optimizer | None, torch.optim.lr_scheduler.LambdaLR | None] = (None, None),
        optimizer_cls_and_kwargs: tuple[type[torch.optim.Optimizer], dict[str, Any]] | None = None,
        preprocess_logits_for_metrics: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        peft_config: PeftConfig | None = None,
        ref_model: PreTrainedModel | nn.Module | None = None,
        parallelism_config: "ParallelismConfig" = None,
        save_sharded_ep: bool = False,
        **kwargs,
    ):
        resume_context_given = "resume_checkpoint" in kwargs
        self._init_reference_logps(
            resume_checkpoint=kwargs.pop("resume_checkpoint", None), resume_context_given=resume_context_given
        )
        reject_offline_cp_options(
            parallelism_config, ref_model, self._reference_mode(model, parallelism_config, peft_config)
        )
        self._sign_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}

        self._configure_objective(args, require_tokenizer(processing_class))
        self._precompute_reference = self.sweeps_run_start_reference(
            model, self.beta, parallelism_config, peft=peft_config is not None
        )
        reject_unsupported_reference_input(
            train_dataset,
            eval_dataset,
            active=self._precompute_reference,
            presharded=kwargs.get("dataset_presharded", False),
        )
        # Read by LogprobScoringMixin: CP always scores through the chunked sweep, PP refuses it.
        self._use_chunked_grpo_logprobs = args.use_chunked_grpo_logprobs or (
            parallelism_config is not None and parallelism_config.is_cp_mode
        )
        # Stored completions carry no sampling distribution to match, so log-probs are plain
        # (the full-logits path's implicit temperature); the chunked kernel divides by this.
        self.temperature = 1.0

        reject_offline_pp_options(args, parallelism_config, peft_config, compute_metrics)
        args.max_length = resolve_pp_max_length(args, parallelism_config)
        model = resolve_trainer_model(model, args, parallelism_config=parallelism_config)
        reject_encoder_decoder(model)
        self._use_chunked_grpo_logprobs |= forwards_rows_alone(
            args, parallelism_config, getattr(model, "config", None)
        )
        model, self._peft_has_been_casted_to_bf16 = prepare_policy_model(
            model, peft_config, args, disable_dropout=args.disable_dropout
        )
        self._hopper_fa3_available = self._has_hopper_fa3()
        self._sdpa_upgradable = self._is_sdpa_config(model)
        self._maybe_replace_liger_rmsnorm_with_native(model)
        self._maybe_enable_adaptive_gc(model, parallelism_config)
        dist_kwargs = self._init_distributed_config(
            kwargs,
            training_args=args,
            parallelism_config=parallelism_config,
            save_sharded_ep=save_sharded_ep,
            model=model,
        )
        model = dist_kwargs.pop("model")
        data_collator = (
            OfflineGRPOCPDataCollatorWithPadding(pad_token_id=self.padding_value, cp_size=parallelism_config.cp_size)
            if parallelism_config.is_cp_mode
            else OfflineGRPODataCollatorWithPadding(pad_token_id=self.padding_value)
        )
        keep_all_dataset_columns(
            args,
            "OfflineGRPODataCollatorWithPadding requires remove_unused_columns=False (it reads "
            "prompt/completion/reward columns the Trainer would otherwise strip); forcing it off. "
            "Set it explicitly in your OfflineGRPOConfig.",
        )
        train_dataset, eval_dataset = tokenize_offline_splits(
            train_dataset,
            eval_dataset,
            args,
            processing_class,
            getattr(model, "config", None),
            getattr(model, "generation_config", None),
        )

        self.ref_model = self._kl_reference(model, ref_model, self.beta, self.parallelism_config, peft_config)
        if self.ref_model is not None and args.disable_dropout:
            disable_dropout_in_model(self.ref_model)
        callbacks = self._with_min_log_prob_scheduler(args, model, callbacks)

        super().__init__(
            model,
            args,
            data_collator,
            train_dataset,
            eval_dataset,
            processing_class,
            model_init,
            compute_loss_func,
            compute_metrics,
            callbacks,
            optimizers,
            optimizer_cls_and_kwargs,
            preprocess_logits_for_metrics,
            **dist_kwargs,
        )
        self._finish_offline_init(train_dataset, eval_dataset)
        install_qwen3_qk_norm_rope(self.accelerator.unwrap_model(self.model), self.parallelism_config)
        if self._scores_full_logits:
            head = self.accelerator.unwrap_model(self.model).get_output_embeddings().weight
            warm_selective_log_softmax(head.shape[0], head.dtype, head.device)
        if (
            self.accelerator.num_processes == 1
            and self.parallelism_config.ep_size == 1
            and not self.parallelism_config.is_tp_mode
            and self.parallelism_config.pp_size == 1
        ):
            self.accelerator.clip_grad_norm_ = self._global_norm_clip(
                "Single-GPU dense", lambda _params: None, defer_to_optimizer=True
            )

    def _configure_objective(self, args: OfflineGRPOConfig, tokenizer) -> None:
        """The loss-type and PG dispatches branch on these strings, so they are refused here rather than at the first
        microbatch."""
        self.padding_value = tokenizer.pad_token_id
        self.max_completion_length = args.max_completion_length
        self.min_log_prob = args.min_log_prob
        self.loss_type = args.loss_type
        if self.loss_type not in LOSS_TYPES:
            raise ValueError(f"Unknown loss type: {self.loss_type!r}. Supported types: {list(LOSS_TYPES)}")
        if args.advantage_method not in GROUP_ADVANTAGE_METHODS:
            raise ValueError(
                f"Unknown advantage_method: {args.advantage_method!r}. Supported: {list(GROUP_ADVANTAGE_METHODS)}"
            )
        if args.policy_gradient_formulation not in PG_FORMULATIONS:
            raise ValueError(
                f"Unknown policy_gradient_formulation: {args.policy_gradient_formulation!r}. "
                f"Supported: {list(PG_FORMULATIONS)}"
            )
        if self.loss_type == "dr_grpo" and not is_bounded_length(self.max_completion_length):
            raise ValueError(
                f"loss_type='dr_grpo' normalizes by max_completion_length, so it must be set to a "
                f"positive value (got {self.max_completion_length!r}); it is the loss constant, not a "
                f"generation budget. A zero or negative constant divides the loss by zero or flips its sign."
            )
        self.beta = args.kl_beta
        if is_global_main_process():
            logger.info(f"Using loss type: {self.loss_type}")
            logger.info(f"Using PG formulation: {args.policy_gradient_formulation}")

    @staticmethod
    def _with_min_log_prob_scheduler(args: OfflineGRPOConfig, model, callbacks):
        """Adds the ``min_log_prob`` ramp when ``initial_min_log_prob`` schedules one, which seeds the floor on
        ``model``."""
        if args.initial_min_log_prob is not None and args.min_log_prob is not None:
            model.min_log_prob = args.initial_min_log_prob
            if is_global_main_process():
                logger.info(f"Initialized model.min_log_prob = {args.initial_min_log_prob} for scheduling")

            min_log_prob_scheduler = VariableSchedulerCallback(
                attribute_name="min_log_prob", initial_value=args.initial_min_log_prob, final_value=args.min_log_prob
            )

            if callbacks is None:
                callbacks = []
            callbacks.append(min_log_prob_scheduler)
            if is_global_main_process():
                logger.info(f"Added min_log_prob scheduler: {args.initial_min_log_prob} → {args.min_log_prob}")
        elif args.initial_min_log_prob is None and args.min_log_prob is not None:
            if is_global_main_process():
                logger.info(f"Using constant min_log_prob = {args.min_log_prob} (no scheduling)")
        elif is_global_main_process():
            logger.info("No min_log_prob clipping enabled")
        return callbacks

    def _finish_offline_init(self, train_dataset, eval_dataset) -> None:
        """Post-``Trainer`` setup, ending in the run-start reference sweep."""
        self.model.add_model_tags(self._tag_names)
        if self.ref_model is not None:
            place_and_freeze(self.ref_model, self.model)
            if not self._precompute_reference:
                self.ref_model = self.accelerator.prepare_model(self.ref_model, evaluation_mode=True)
        self._cache_group_ids(train_dataset, eval_dataset)
        self._configure_distributed_modes()
        self._reject_unreproducible_chunked_head()
        self._verify_full_logits_fit(self._loss_logits_width())
        if self._precompute_reference:
            self.train_dataset = self._precompute_reference_logps(self.train_dataset, "training")
            if self.eval_dataset is not None:
                self.eval_dataset = self._precompute_reference_logps(self.eval_dataset, "evaluation")
            if self.ref_model is not None:
                self.ref_model.to("cpu")
                self.ref_model = None

    def _loss_logits_width(self) -> LogitsWidth | None:
        """One logit past the completion is kept for the next-token shift. ``None`` under PP, where the last stage's
        plane is the pipeline's, and with max_completion_length unset."""
        if self._pp_runner is not None or not is_bounded_length(self.max_completion_length):
            return None
        return LogitsWidth(self.max_completion_length + 1, "max_completion_length")

    def _get_num_items_in_batch(self, batch_samples: list, device: torch.device) -> torch.Tensor | None:
        """COLLECTIVE over the ranks the step averages gradients across. Each micro-batch's share of the loss
        denominator: the raw normalizer over every row of the optimizer step, divided by the ranks and micro-batches
        whose losses the step averages, so a row's weight does not depend on how the rows split. ``None`` under PP,
        whose runner divides by :meth:`_pp_step_normalizer`."""
        if self._pp_runner is not None or not batch_samples:
            return None
        step_normalizer = offline_loss_normalizer(
            torch.cat([self._row_loss_token_counts(batch).to(device) for batch in batch_samples]),
            torch.cat([batch["group_size"].to(device) for batch in batch_samples]),
            loss_type=self.loss_type,
            max_completion_length=self.max_completion_length,
        )
        return self._replica_mean_across_ranks(step_normalizer) / len(batch_samples)

    def _row_loss_token_counts(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Each row's supervised-token count, as the loss counts it: from the full-row labels every CP rank holds."""
        if self.parallelism_config.is_cp_mode:
            return loss_token_counts_per_row(batch["labels"]).float()
        return batch["completion_attention_mask"].sum(dim=1, dtype=torch.float32)

    def training_step(self, model, inputs, num_items_in_batch=None):
        """Refuses a micro-batch the train loop hands no step share, which would normalize over its own rows alone."""
        if num_items_in_batch is None and self._pp_runner is None:
            raise RuntimeError(
                "OfflineGRPOTrainer received a training micro-batch without its share of the optimizer step's loss "
                "denominator. Trainer.get_batch_samples computes it through the _get_num_items_in_batch override; "
                "a transformers release that renames or bypasses that hook needs the override moved with it."
            )
        return super().training_step(model, inputs, num_items_in_batch)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("OfflineGRPOTrainer does not support returning outputs")

        with peft_bf16_autocast(self._peft_has_been_casted_to_bf16, self.accelerator.device):
            return self._compute_loss_inner(model, inputs, num_items_in_batch)

    def _compute_loss_inner(self, model, inputs, normalizer=None):
        """``normalizer`` is the train loop's share of the step's denominator; evaluation batches normalize alone."""
        if self.parallelism_config.is_cp_mode:
            return self._compute_cp_loss_inner(model, inputs, normalizer)
        input_ids, attention_mask, logits_to_keep = self._joined_rows(inputs)
        completion_mask = inputs["completion_attention_mask"]
        advantages = inputs["advantage"]  # [B], pre-computed at tokenization (no gather needed)
        logps = self._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep)

        ref_logps = None
        if self.beta != 0.0:
            if self._precompute_reference:
                ref_logps = inputs.get(REF_PER_TOKEN_LOGPS_COLUMN)
                if ref_logps is None:
                    raise RuntimeError("Offline GRPO needs the checkpointed run-start reference on every row")
            else:
                with torch.no_grad(), self._reference_policy() as reference:
                    ref_logps = self._get_per_token_logps(reference, input_ids, attention_mask, logits_to_keep)
        per_token_loss, sample_values = self._token_objective(
            logps, advantages, ref_logps, self._live_min_log_prob
        )  # [B, T]

        loss = offline_loss(
            per_token_loss,
            completion_mask,
            inputs["group_size"],
            loss_type=self.loss_type,
            max_completion_length=self.max_completion_length,
            normalizer=normalizer,
        )

        self._record_sign_metrics(sample_values, advantages, completion_mask)
        return loss

    def _compute_cp_loss_inner(self, model, inputs, normalizer=None):
        """Reduce only each logical row's token sums. The scorer shifts the target at every shard boundary; reference
        values are stored at the target-token positions in that same full-row grid."""
        ids, attention_mask, labels = inputs["input_ids"], inputs["attention_mask"], inputs["labels"]
        local_logps, local_labels = self._cp_chunked_logps(model, ids, attention_mask, labels)
        advantages = inputs["advantage"]

        ref_logps = None
        if self.beta != 0.0:
            if REF_PER_TOKEN_LOGPS_COLUMN not in inputs:
                raise RuntimeError(
                    "CP offline GRPO with kl_beta > 0 needs the run-start raw reference log-probs "
                    "on every row; a fresh run must sweep them before training."
                )
            full_reference = inputs[REF_PER_TOKEN_LOGPS_COLUMN]
            if full_reference.shape != labels.shape:
                raise ValueError("CP reference log-probs must align with the full-row target grid")
            start, _ = cp_chunk_bounds(ids.size(1), self.cp_config.cp_rank, self.cp_config.cp_size)
            ref_logps = full_reference[:, start + 1 : start + 1 + local_logps.size(1)]

        per_token_loss, sample_values = self._token_objective(
            local_logps, advantages, ref_logps, self._live_min_log_prob
        )
        supervised = local_labels != LABEL_IGNORE_INDEX
        loss = offline_loss(
            per_token_loss,
            supervised,
            inputs["group_size"],
            loss_type=self.loss_type,
            max_completion_length=self.max_completion_length,
            row_token_counts=loss_token_counts_per_row(labels),
            cp_config=self.cp_config,
            normalizer=normalizer,
        )
        self._record_sign_metrics(sample_values, advantages, supervised)
        return loss

    @staticmethod
    def _has_hopper_fa3() -> bool:
        if not (torch.cuda.is_available() and is_hopper_gpu()):
            return False
        try:
            flash_kernel("flash_attention_3")
        except ImportError:
            return False
        return True

    @staticmethod
    def _is_sdpa_config(model: nn.Module) -> bool:
        cfg = getattr(model, "config", None)
        if cfg is None:
            return False
        if getattr(cfg, "_attn_implementation", None) == "sdpa":
            return True
        text_cfg = getattr(cfg, "text_config", None)
        return text_cfg is not None and getattr(text_cfg, "_attn_implementation", None) == "sdpa"

    @staticmethod
    def _set_attn_impl(model: nn.Module, impl: str) -> None:
        cfg = getattr(model, "config", None)
        if cfg is None:
            return
        if getattr(cfg, "_attn_implementation", None) in ("sdpa", "flash_attention_3"):
            cfg._attn_implementation = impl
        text_cfg = getattr(cfg, "text_config", None)
        if text_cfg is not None and getattr(text_cfg, "_attn_implementation", None) in ("sdpa", "flash_attention_3"):
            text_cfg._attn_implementation = impl

    @staticmethod
    def _maybe_replace_liger_rmsnorm_with_native(model: nn.Module) -> None:
        if not torch.cuda.is_available():
            return

        class _NativeRMSNorm(nn.Module):
            def __init__(self, weight: nn.Parameter, eps: float) -> None:
                super().__init__()
                self.weight = weight
                self.variance_epsilon = float(eps)

            def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
                return torch.nn.functional.rms_norm(
                    hidden_states, (self.weight.shape[0],), self.weight, self.variance_epsilon
                )

        for parent in model.modules():
            for child_name, child in list(parent.named_children()):
                if type(child).__name__ != "LigerRMSNorm":
                    continue
                if getattr(child, "offset", 0.0) != 0.0:
                    continue
                if getattr(child, "casting_mode", "llama") != "llama":
                    continue
                eps = getattr(child, "variance_epsilon", getattr(child, "eps", 1e-6))
                setattr(parent, child_name, _NativeRMSNorm(child.weight, eps))

    @staticmethod
    def _maybe_enable_adaptive_gc(model: nn.Module, parallelism_config) -> None:
        if not torch.cuda.is_available():
            return
        if parallelism_config is not None and getattr(parallelism_config, "world_size", 1) > 1:
            return
        inner = getattr(model, "model", None)
        layers = getattr(inner, "layers", None) if inner is not None else None
        if not isinstance(layers, nn.ModuleList) or len(layers) == 0:
            return
        cfg = getattr(model, "config", None)
        hidden_size = int(getattr(cfg, "hidden_size", 0) or 0)
        inter_size = int(getattr(cfg, "intermediate_size", 0) or 0)
        if hidden_size <= 0 or inter_size <= 0:
            return
        total_vram = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
        budget_bytes = int(total_vram * 0.85)
        n_layers = len(layers)

        def _pre_hook(_mod, args, kwargs):
            x = (
                args[0]
                if args
                else (kwargs.get("input_ids") if kwargs.get("input_ids") is not None else kwargs.get("hidden_states"))
            )
            if x is None or not torch.is_tensor(x) or not getattr(inner, "gradient_checkpointing", False):
                return
            bsz, seqlen = (x.shape[0], x.shape[1]) if x.dim() >= 2 else (1, x.shape[0])
            tokens = bsz * seqlen
            per_layer_bytes = tokens * (12 * hidden_size + 4 * inter_size) * 2
            cur_mem = torch.cuda.memory_allocated()
            avail = max(0, budget_bytes - cur_mem - (8 << 30))
            unckpt = min(n_layers, avail // max(1, per_layer_bytes))
            n_ckpt = max(0, n_layers - unckpt)
            for idx, layer in enumerate(layers):
                layer.gradient_checkpointing = idx < n_ckpt

        inner.register_forward_pre_hook(_pre_hook, with_kwargs=True)

    @staticmethod
    def _joined_rows(batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Each left-padded prompt joined to its right-padded completion in one causal row, and the width the scorer
        keeps."""
        completion_ids = batch["completion_input_ids"]
        input_ids = torch.cat([batch["prompt_input_ids"], completion_ids], dim=1)
        attention_mask = torch.cat([batch["prompt_attention_mask"], batch["completion_attention_mask"]], dim=1)
        return input_ids, attention_mask, completion_ids.size(1)

    def _can_pack_full_logits(self, unwrapped: nn.Module, batch_size: int) -> bool:
        if batch_size <= 1:
            return False
        cfg = getattr(unwrapped, "config", None)
        if cfg is None:
            return False
        attn = getattr(cfg, "_attn_implementation", None)
        if attn not in ("flash_attention_2", "flash_attention_3", "flash_attention_4") and not (
            attn == "sdpa" and self._hopper_fa3_available
        ):
            return False
        if not hasattr(unwrapped, "lm_head"):
            return False
        return packing_isolation_is_measured(cfg) and not has_dense_packing_leak(cfg)

    def _packed_full_logits_logps(self, unwrapped, input_ids, attention_mask, logits_to_keep):
        if self._sdpa_upgradable and self._hopper_fa3_available:
            self._set_attn_impl(unwrapped, "flash_attention_3")
        spans, n_comps = self._row_spans_for(attention_mask, logits_to_keep)
        widths = [max(n_comp, 1) for n_comp in n_comps]
        base_markers = segment_markers_for(unwrapped.config)
        markers = SegmentMarkers(seq_idx=base_markers.seq_idx, cu_seq_lens=True)
        rows = build_packed_rows(input_ids, spans, widths, markers)
        hidden = self._packed_hidden_state(unwrapped, rows)
        completion_ids = input_ids[:, -logits_to_keep:]
        targets = torch.cat([row_ids[:width] for row_ids, width in zip(completion_ids, widths, strict=True)])
        logits = self._head_transform(unwrapped).project(unwrapped.lm_head, hidden).unsqueeze(0)
        logps = selective_log_softmax(logits, targets.unsqueeze(0)).squeeze(0)
        padded = pad_sequence(logps.split(widths), batch_first=True)
        return F.pad(padded, (0, logits_to_keep - padded.size(1)))

    def _get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep):
        if self._scores_full_logits:
            unwrapped = unwrap_framework_wrappers(model)
            if self._can_pack_full_logits(unwrapped, input_ids.size(0)):
                return self._packed_full_logits_logps(unwrapped, input_ids, attention_mask, logits_to_keep)
            if self._sdpa_upgradable:
                self._set_attn_impl(unwrapped, "sdpa")
            # +1 because the last logit (next-token pred) is excluded below.
            logits = model(
                input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=logits_to_keep + 1
            ).logits
            logits = logits[:, :-1, :]  # (B, L-1, V)

            # A fresh tensor in its own layout: the sliced view's start and row stride follow the prompt and row
            # lengths, and TRL's kernel compiles one more variant mid-run for each alignment and divisibility class
            # they reach. A plain clone would keep the view's row stride.
            input_ids = input_ids[:, -logits_to_keep:].clone(memory_format=torch.contiguous_format)
            logits = logits[:, -logits_to_keep:]
            selected_logps = selective_log_softmax(logits, input_ids)
        else:
            selected_logps, _ = self._chunked_completion_logps(model, input_ids, attention_mask, logits_to_keep)
        return selected_logps

    @property
    def _scores_full_logits(self) -> bool:
        """TRL's ``selective_log_softmax`` keeps the logits' compute dtype; the chunked kernel (always on under CP) and
        the pipeline's last-stage loss score in fp32."""
        return not self._use_chunked_grpo_logprobs and self._pp_runner is None

    @property
    def _live_min_log_prob(self) -> float | None:
        """``VariableSchedulerCallback`` writes the scheduled value onto the unwrapped ``self.model``; reading the
        wrapper ``compute_loss`` receives would pin step 0's value for the whole run."""
        return getattr(self.model, "min_log_prob", self.min_log_prob)

    def _token_objective(self, logps, advantages, ref_logps, min_log_prob):
        return offline_token_objective(
            clamp_negative_advantage_logps(logps, advantages, min_log_prob),
            logps,
            advantages,
            policy_gradient_formulation=self.args.policy_gradient_formulation,
            beta=self.beta,
            ref_logps=None
            if ref_logps is None
            else clamp_negative_advantage_logps(ref_logps, advantages, min_log_prob),
            ref_logps_unclamped=ref_logps,
        )

    def _record_sign_metrics(
        self,
        sample_values: dict[str, torch.Tensor],
        advantages: torch.Tensor,
        mask: torch.Tensor,
        rows: torch.Tensor | None = None,
    ) -> None:
        """Split by advantage sign, on device since a per-microbatch ``.item()`` would be dozens of host syncs a step.
        ``rows`` selects a row-padded pipeline batch's real rows; inert rows would count as zero-valued positive
        samples."""
        # Count and every diagnostic travel in one CP sum, since each shard owns tokens of the same logical rows.
        keys = tuple(sample_values)
        totals = torch.stack(
            [mask.sum(dim=1, dtype=torch.float32)]
            + [(sample_values[key].detach() * mask).sum(dim=1, dtype=torch.float32) for key in keys]
        )
        totals = cp_sum_rows(totals, self.cp_config if self.parallelism_config.is_cp_mode else None)
        counts = totals[0].clamp(min=1)
        metrics = self._sign_metrics["train" if self.model.training else "eval"]
        positive = advantages.detach() >= 0
        real = torch.ones_like(positive) if rows is None else rows
        signs = {"positive": real & positive, "negative": real & ~positive}
        for index, key in enumerate(keys, start=1):
            for sign in self._SIGN_METRIC_KEYS[key]:
                metrics.moments(f"{sign}/{key}", totals[index] / counts, signs[sign])

    def _score_reference_batch(self, batch) -> list[torch.Tensor]:
        if self.parallelism_config.is_cp_mode:
            return self._cp_score_reference_batch(batch)
        if self._pp_runner is not None:
            return self._pp_score_reference_batch(batch)
        logps = self._get_per_token_logps(
            self.ref_model if self.ref_model is not None else self.model, *self._joined_rows(batch)
        )
        return [
            values[valid.bool()].float().cpu()
            for values, valid in zip(logps, batch["completion_attention_mask"], strict=True)
        ]

    def _cp_score_reference_batch(self, batch) -> list[torch.Tensor]:
        local_logps, _ = self._cp_chunked_logps(
            self.model, batch["input_ids"], batch["attention_mask"], batch["labels"]
        )
        start, end = cp_chunk_bounds(batch["input_ids"].size(1), self.cp_config.cp_rank, self.cp_config.cp_size)
        local_logps = F.pad(local_logps.float(), (0, end - start - local_logps.size(1)))
        full_logps = all_gather_cat(local_logps, 1, self.cp_config.process_group, self.cp_config.cp_size)
        # Every rank holds the full labels; the shards' shifted targets tile this grid.
        full_valid = F.pad(batch["labels"][:, 1:] != LABEL_IGNORE_INDEX, (0, 1))
        return [logps[valid].cpu() for logps, valid in zip(full_logps, full_valid, strict=True)]

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys: list[str] | None = None):
        if self._pp_runner is not None:
            # compute_loss and its sign metrics need the full model, so the mixin drives the schedule.
            return self._pp_prediction_step(inputs, prediction_loss_only)
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            with self.compute_loss_context_manager():
                loss = self.compute_loss(model, inputs)
            loss = loss.mean().detach()
        return loss, None, None

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        # model.training, since HF sets should_evaluate alongside should_log and clears it only after evaluate(): a
        # step that logs and evals would read "eval", drop the train sign metrics and prefix eval_* onto a train line.
        mode = "train" if self.model.training else "eval"
        # COLLECTIVE when anything was recorded. Under PP only the last stage's ranks record anything, as DP
        # replicas of the whole sample set, so they fold over the stage group (a world flush would block the other
        # stages in a collective they never enter) and the chain gets the scalars from the broadcast below.
        sign_metrics = self._sign_metrics[mode]
        metrics = sign_metrics.flush(group=self._pp_stage_group) if sign_metrics else {}

        current_min_log_prob = self._live_min_log_prob
        if current_min_log_prob is not None:
            metrics["min_log_prob_restriction"] = current_min_log_prob

        if self._pp_runner is not None:
            metrics = self._pp_broadcast_log_metrics(metrics)

        if mode == "eval":
            metrics = {f"eval_{key}": val for key, val in metrics.items()}

        logs = {**logs, **metrics}
        super().log(logs, start_time)
