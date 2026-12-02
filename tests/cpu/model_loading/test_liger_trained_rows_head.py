"""The trained-rows head gives the family's loss, router aux term, gradients and token accuracy while projecting only
the positions with a target, keeps the family forward's signature, and leaves every other call to that forward."""

import importlib
import inspect
import types

import pytest
import torch
from transformers import GptOssConfig, GptOssForCausalLM
from transformers.models.gpt_oss import modeling_gpt_oss

from halo.model_loading.liger.cross_entropy import TRAINED_ROWS_MARKER, build_trained_rows_forward
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS, LigerFamilySpec
from halo.model_loading.liger.fused_modules import apply_fused_modules
from tests.common.models import TINY_GPTOSS_CONFIG

IGNORE = -100
FAMILY_FORWARD = GptOssForCausalLM.forward
TRAINED_ROWS_FORWARD = build_trained_rows_forward(FAMILY_FORWARD, modeling_gpt_oss.load_balancing_loss_func)
LIGER_FLAGS = {"skip_logits": True, "return_token_accuracy": True, "use_token_scaling": False}


def _model() -> GptOssForCausalLM:
    torch.manual_seed(0)
    config = GptOssConfig(
        **{**TINY_GPTOSS_CONFIG, "num_hidden_layers": 2, "router_aux_loss_coef": 0.02}, output_router_logits=True
    )
    return GptOssForCausalLM(config).float()


def _batch(model: GptOssForCausalLM) -> dict:
    """Two rows with a prompt span, one padded, and half the targets set to the model's own greedy token so the
    accuracy is neither 0 nor 1."""
    generator = torch.Generator().manual_seed(1)
    input_ids = torch.randint(0, model.config.vocab_size, (2, 12), generator=generator)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, 9:] = 0
    with torch.no_grad():
        greedy = FAMILY_FORWARD(model, input_ids=input_ids, attention_mask=attention_mask).logits.argmax(-1)
    labels = input_ids.clone()
    labels[:, 1::2] = greedy[:, :-1:2]
    labels[0, :5] = IGNORE
    labels[1, :3] = IGNORE
    labels[1, 9:] = IGNORE
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def _loss_and_grads(forward, model, inputs):
    model.zero_grad(set_to_none=True)
    outputs = forward(model, **inputs)
    outputs.loss.backward()
    return outputs, {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


@pytest.mark.parametrize("num_items_in_batch", [None, torch.tensor(37)])
def test_the_loss_aux_term_gradients_and_accuracy_match_the_familys_head(num_items_in_batch):
    model = _model()
    inputs = {**_batch(model), "num_items_in_batch": num_items_in_batch}
    family, family_grads = _loss_and_grads(FAMILY_FORWARD, model, inputs)

    projected_rows = []
    hook = model.lm_head.register_forward_hook(lambda _m, args, _out: projected_rows.append(args[0].shape[0]))
    trained, trained_grads = _loss_and_grads(TRAINED_ROWS_FORWARD, model, {**inputs, **LIGER_FLAGS})
    hook.remove()

    shifted = inputs["labels"][:, 1:]
    targets = shifted != IGNORE
    assert projected_rows == [int(targets.sum())], "the head projected positions that carry no target"
    assert trained.logits is None
    assert family.aux_loss is not None and float(family.aux_loss) > 0
    torch.testing.assert_close(trained.aux_loss, family.aux_loss, rtol=0, atol=0)
    # The family's loss carries coef x aux; dropping it moves the loss by about 0.02 x 2.
    torch.testing.assert_close(trained.loss, family.loss, rtol=1e-5, atol=1e-6)
    assert trained_grads.keys() == family_grads.keys()
    for name, grad in trained_grads.items():
        torch.testing.assert_close(grad, family_grads[name], rtol=1e-4, atol=1e-6, msg=name)

    correct = ((family.logits[:, :-1].argmax(-1) == shifted) & targets).sum()
    accuracy = float(correct) / float(targets.sum())
    assert 0 < accuracy < 1
    assert float(trained.token_accuracy) == pytest.approx(accuracy)


def test_the_wrapper_keeps_the_family_forwards_signature():
    """Trainers read the forward's signature: it decides the dataset columns kept, whether eval passes
    ``skip_logits`` and whether router balancing sees ``output_router_logits``."""
    assert inspect.signature(TRAINED_ROWS_FORWARD) == inspect.signature(FAMILY_FORWARD)
    assert "skip_logits" not in inspect.signature(TRAINED_ROWS_FORWARD).parameters


LABELS = torch.tensor([[IGNORE, 5, 6, IGNORE]])


@pytest.mark.parametrize(
    ("args", "overrides"),
    [
        ((), {"skip_logits": False}),
        ((), {"skip_logits": None}),
        ((), {"labels": None}),
        ((), {"shift_labels": LABELS}),
        ((), {"logits_to_keep": 1}),
        ((), {"logits_to_keep": torch.tensor([2])}),
        ((), {"return_dict": False}),
        ((torch.tensor([[1, 2, 3, 4]]),), {}),
    ],
    ids=[
        "no-skip",
        "skip-unset",
        "no-labels",
        "shift-labels",
        "kept-int",
        "kept-tensor",
        "tuple-return",
        "positional",
    ],
)
def test_any_other_call_runs_the_family_forward_without_ligers_keywords(args, overrides):
    """The family forward declares none of Liger's keywords and would hand them on to the backbone."""
    calls = []

    def family_forward(self, *args, **kwargs):
        calls.append((self, args, kwargs))
        return "family"

    forward = build_trained_rows_forward(family_forward, modeling_gpt_oss.load_balancing_loss_func)
    host = types.SimpleNamespace(config=types.SimpleNamespace(return_dict=True))
    kwargs = {"labels": LABELS, **LIGER_FLAGS, **overrides}
    assert forward(host, *args, **kwargs) == "family"
    [(called_self, called_args, called_kwargs)] = calls
    assert called_self is host and called_args == args
    assert {key: id(value) for key, value in called_kwargs.items()} == {
        key: id(value) for key, value in kwargs.items() if key not in LIGER_FLAGS
    }


def test_a_batch_with_no_target_gives_the_familys_loss():
    """Counted after the backbone, so the head cannot hand the call back: it scores every position as the family's
    does, and the accuracy over no target is 0 rather than NaN, which would poison the logged sum."""
    model = _model()
    inputs = {**_batch(model), "num_items_in_batch": torch.tensor(5)}
    inputs["labels"] = torch.full_like(inputs["labels"], IGNORE)
    family, family_grads = _loss_and_grads(FAMILY_FORWARD, model, inputs)
    trained, trained_grads = _loss_and_grads(TRAINED_ROWS_FORWARD, model, {**inputs, **LIGER_FLAGS})
    torch.testing.assert_close(trained.loss, family.loss, rtol=0, atol=0)
    assert float(trained.token_accuracy) == 0
    assert trained_grads.keys() == family_grads.keys()
    for name, grad in trained_grads.items():
        torch.testing.assert_close(grad, family_grads[name], rtol=0, atol=0, msg=name)


def test_an_unset_return_dict_reads_the_config():
    """PEFT passes ``return_dict=None``, which transformers resolves from the config."""
    calls = []
    forward = build_trained_rows_forward(lambda self, **kwargs: calls.append(kwargs), None)
    host = types.SimpleNamespace(config=types.SimpleNamespace(return_dict=False))
    forward(host, labels=LABELS, return_dict=None, **LIGER_FLAGS)
    assert len(calls) == 1, "a tuple-returning config took the head's dict-only path"


def test_token_scaling_is_refused():
    """DFT's scaling would otherwise be dropped on the way to a forward that never applies it."""
    forward = build_trained_rows_forward(FAMILY_FORWARD, modeling_gpt_oss.load_balancing_loss_func)
    with pytest.raises(ValueError, match="use_token_scaling"):
        forward(types.SimpleNamespace(), labels=LABELS, **{**LIGER_FLAGS, "use_token_scaling": True})


def _family_module(forward_module: str) -> types.ModuleType:
    module = types.ModuleType("toy_family")

    def forward(self, **kwargs):
        return kwargs

    forward.__module__ = forward_module
    module.ToyForCausalLM = type("ToyForCausalLM", (), {"forward": forward, "__module__": "toy_family"})
    module.load_balancing_loss_func = modeling_gpt_oss.load_balancing_loss_func
    return module


TOY_SPEC = LigerFamilySpec(model_types=("toy",), modeling_module="toy_family", trained_rows_head=("ToyForCausalLM",))


def test_the_cross_entropy_role_wraps_the_head_once():
    module = _family_module("toy_family")
    family_forward = module.ToyForCausalLM.forward
    assert apply_fused_modules(module, TOY_SPEC, {"cross_entropy": False}) == []
    assert module.ToyForCausalLM.forward is family_forward

    assert apply_fused_modules(module, TOY_SPEC, {"cross_entropy": True}) == ["TrainedRowsHead(ToyForCausalLM)"]
    wrapped = module.ToyForCausalLM.forward
    assert getattr(wrapped, TRAINED_ROWS_MARKER) and wrapped.__wrapped__ is family_forward

    apply_fused_modules(module, TOY_SPEC, {"cross_entropy": True})
    assert module.ToyForCausalLM.forward is wrapped, "a second application stacked another wrapper"


def test_a_head_another_library_replaced_is_refused():
    module = _family_module("liger_kernel.transformers.model.toy")
    with pytest.raises(ValueError, match="would wrap another head"):
        apply_fused_modules(module, TOY_SPEC, {"cross_entropy": True})


def test_a_family_module_without_the_aux_loss_is_refused():
    module = _family_module("toy_family")
    del module.load_balancing_loss_func
    with pytest.raises(ValueError, match="defines no load_balancing_loss_func"):
        apply_fused_modules(module, TOY_SPEC, {"cross_entropy": True})


@pytest.mark.parametrize(
    "spec", [s for s in LIGER_FAMILY_SPECS if s.trained_rows_head], ids=lambda s: s.model_types[0]
)
def test_every_listed_head_is_a_class_of_a_module_with_the_aux_loss(spec):
    module = importlib.import_module(spec.modeling_module)
    assert callable(getattr(module, "load_balancing_loss_func", None))
    for name in spec.trained_rows_head:
        assert isinstance(getattr(module, name, None), type), f"{spec.modeling_module} defines no {name}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
