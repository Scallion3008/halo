#!/usr/bin/env python
"""Gathering a ZeRO-2 root's forward head ahead of forward (``gather_forward_head``) trains bit for bit as without it,
with the same gathers per step, on gloo ranks: the head's pre-forwards only copy out what it gathered."""

import contextlib
import dataclasses
import datetime
import gc
import hashlib
import json
import weakref
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp._fully_shard import _fsdp_param_group
from torch.distributed.tensor import DTensor

from halo.distributed import fsdp
from halo.distributed.fsdp import IdentityParamSet, apply_fsdp2_per_layer, fsdp2_modules, mixed_precision_policy
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.gloo import run_gloo_ranks
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

WORLD = 2
PG_TIMEOUT = datetime.timedelta(seconds=120)
VOCAB = 128
STEPS = 3
LR = 0.05


@dataclasses.dataclass(frozen=True)
class Case:
    gc: str = "off"  # "off" | "reentrant"
    lora: bool = False
    raf: bool = False  # ZeRO-3: no head is recorded, so the call gathers nothing.
    window: str = ""  # Two microbatches. "defer": no reduce before the last. "keep": no reshard before the last.
    rows: int = 1  # Forwards per backward.

    @property
    def name(self) -> str:
        changed = {key: value for key, value in dataclasses.asdict(self).items() if value != getattr(Case, key)}
        return "-".join(f"{key}={value}" for key, value in changed.items()) or "base"

    @property
    def head(self) -> list[list[str]]:
        """What each group the call gathers holds. Where the root's group holds the output head alone, the last unit
        gathers it and the call leaves it out; a PEFT root is no ``PreTrainedModel``, so its head gathers first."""
        if self.raf:
            return []
        return [["output head"], ["embedding"]] if self.lora else [["embedding"]]


CASES = [
    Case(),
    Case(gc="reentrant"),
    Case(lora=True),
    Case(raf=True),
    Case(window="defer"),
    Case(window="keep"),
    Case(rows=2),
]


def _wrap(case: Case, mesh) -> nn.Module:
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILIES["qwen3"], overrides={"num_hidden_layers": 4, "vocab_size": VOCAB})
    model.train()
    if case.gc != "off":
        kwargs = {"use_reentrant": case.gc == "reentrant", "every_n_layers": 1}
        enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs=kwargs)
    if case.lora:
        torch.manual_seed(1)
        config = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], init_lora_weights=False)
        model = get_peft_model(model, config)
    policy = mixed_precision_policy(torch.bfloat16, fp32_reduce=True, cast_forward_inputs=True)
    apply_fsdp2_per_layer(model, mesh, policy, case.raf, IdentityParamSet())
    return model


def _holdings(model: nn.Module, groups) -> list[list[str]]:
    """Per group, which of the input embedding and the output head it shards."""
    named = {"embedding": model.get_input_embeddings().weight, "output head": model.get_output_embeddings().weight}
    holdings = []
    for group in groups:
        sharded = IdentityParamSet(fsdp_param.sharded_param for fsdp_param in group.fsdp_params)
        holdings.append([name for name, param in named.items() if param in sharded])
    return holdings


def _digest(tensor: torch.Tensor) -> str:
    local = (tensor.to_local() if isinstance(tensor, DTensor) else tensor).detach().contiguous().reshape(-1)
    return hashlib.sha256(local.view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


class _Gathers:
    """Every all-gather a step issues, and how many of them the head call issued."""

    def __init__(self):
        self.total = 0
        self.from_head = 0
        self._in_head = False

    @contextlib.contextmanager
    def head(self):
        self._in_head = True
        try:
            yield
        finally:
            self._in_head = False

    @contextlib.contextmanager
    def watch(self):
        real = _fsdp_param_group.foreach_all_gather

        def foreach_all_gather(*args, **kwargs):
            self.total += 1
            self.from_head += self._in_head
            return real(*args, **kwargs)

        with patch.object(_fsdp_param_group, "foreach_all_gather", foreach_all_gather):
            yield

    def take(self) -> list[int]:
        counts = [self.total, self.from_head]
        self.total = self.from_head = 0
        return counts


def _set_window_end(model: nn.Module, case: Case, is_last: bool) -> None:
    for module in fsdp2_modules(model):
        if case.window == "keep":
            module.set_reshard_after_backward(is_last, recurse=False)
        elif case.window == "defer":
            module.set_requires_gradient_sync(is_last, recurse=False)


def _train(case: Case, mesh, gather_head: str) -> dict:
    """``gather_head``: "" never, "ahead" before each forward, "stale" before the optimizer step instead."""
    model = _wrap(case, mesh)
    head = fsdp.forward_head_groups(model)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR)
    groups = fsdp.fsdp2_param_groups(model)
    gathers = _Gathers()
    rank = dist.get_rank()
    record = {"head": _holdings(model, head), "loss": [], "grads": [], "weights": [], "gathers": []}
    microsteps = 2 if case.window else 1
    for step in range(STEPS):
        total = 0.0
        with gathers.watch():
            for micro in range(microsteps):
                _set_window_end(model, case, micro == microsteps - 1)
                if gather_head == "ahead":
                    with gathers.head():
                        fsdp.gather_forward_head(head)
                generator = torch.Generator().manual_seed(10_000 * step + 100 * micro + rank)
                loss = 0.0
                for row in range(case.rows):
                    ids = torch.randint(0, VOCAB, (1, 6 + 3 * row), generator=generator)
                    logits = model(input_ids=ids).logits.float()
                    loss = loss + F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), ids[:, 1:].reshape(-1))
                loss.backward()
                fsdp.complete_fsdp2_post_backward(groups)
                fsdp.reject_unfinished_fsdp2_backward(groups)
                total += float(loss)
        record["loss"].append(total)
        record["grads"].append([_digest(p.grad) if p.grad is not None else None for p in params])
        record["gathers"].append(gathers.take())
        if gather_head == "stale":
            fsdp.gather_forward_head(head)
        optimizer.step()
        model.zero_grad()
        record["weights"].append([_digest(p) for p in params])
    return record


def _attempt(fn, *args) -> dict:
    try:
        return fn(*args)
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}"}


def _worker(rank: int, out: str) -> None:
    mesh = init_device_mesh("cpu", (WORLD,))
    results = {
        case.name: {"plain": _attempt(_train, case, mesh, ""), "head": _attempt(_train, case, mesh, "ahead")}
        for case in CASES
    }
    results["stale"] = _attempt(_train, Case(), mesh, "stale")
    with open(f"{out}.{rank}", "w") as fh:
        json.dump(results, fh)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("head") / "runs")
    run_gloo_ranks(_worker, WORLD, out, pg_timeout=PG_TIMEOUT)
    per_rank = []
    for rank in range(WORLD):
        with open(f"{out}.{rank}") as fh:
            per_rank.append(json.load(fh))
    return per_rank


def _ok(record: dict, name: str) -> dict:
    if "error" in record:
        pytest.fail(f"{name} raised: {record['error']}")
    return record


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_gathering_the_head_ahead_changes_neither_training_nor_the_gathers_a_step_issues(runs, case):
    for rank_runs in runs:
        plain = _ok(rank_runs[case.name]["plain"], f"{case.name} plain")
        head = _ok(rank_runs[case.name]["head"], f"{case.name} head")
        for key in ("loss", "grads", "weights"):
            assert head[key] == plain[key], f"{case.name}: {key} differs with the head gathered ahead"
        assert [total for total, _ in head["gathers"]] == [total for total, _ in plain["gathers"]], head["gathers"]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_the_head_leaves_an_output_head_gathered_last_to_the_last_unit_and_is_empty_under_zero3(runs, case):
    for rank_runs in runs:
        head = _ok(rank_runs[case.name]["head"], case.name)
        assert head["head"] == case.head


@pytest.mark.parametrize("case", [case for case in CASES if not case.raf], ids=lambda case: case.name)
def test_the_call_gathers_the_head_once_the_root_has_run_and_only_while_it_is_sharded(runs, case):
    """Nothing before the first forward has made FSDP2's streams, then the head's groups once per microbatch whose
    head a backward resharded: under ``defer`` both, the first step's second already past the lazy init; under
    ``keep`` the first alone."""
    groups = len(case.head)
    expected = [groups, 2 * groups, 2 * groups] if case.window == "defer" else [0, groups, groups]
    for rank_runs in runs:
        head = _ok(rank_runs[case.name]["head"], case.name)
        assert [from_head for _, from_head in head["gathers"]] == expected, head["gathers"]


def _freed_worker(rank: int, out: str) -> None:
    mesh = init_device_mesh("cpu", (WORLD,))
    model = _wrap(Case(), mesh)
    recorded = len(fsdp.forward_head_groups(model))
    alive = weakref.ref(model)
    del model
    gc.collect()
    with open(f"{out}.{rank}", "w") as fh:
        json.dump({"recorded": recorded, "alive": alive() is not None}, fh)


def test_a_dropped_root_is_freed_with_its_recorded_head(tmp_path):
    """The head's groups reference the root's own modules, so a record kept outside the root would hold every root it
    ever saw, and with it the root's weights: a second model built in the same process would not fit."""
    out = str(tmp_path / "freed")
    run_gloo_ranks(_freed_worker, WORLD, out, pg_timeout=PG_TIMEOUT)
    for rank in range(WORLD):
        with open(f"{out}.{rank}") as fh:
            assert json.load(fh) == {"recorded": len(Case().head), "alive": False}


def test_negative_control_a_head_gathered_before_the_optimizer_step_trains_on_stale_weights(runs):
    """The equality above would catch a gather the optimizer step's writes do not precede."""
    for rank_runs in runs:
        plain = _ok(rank_runs[Case().name]["plain"], "plain")
        stale = _ok(rank_runs["stale"], "stale")
        assert stale["loss"][0] == plain["loss"][0] and stale["loss"][1:] != plain["loss"][1:], stale["loss"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
