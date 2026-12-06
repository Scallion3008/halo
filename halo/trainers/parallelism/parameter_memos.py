"""Per-step reads of a model's parameter set, memoized: a walk of the module tree costs milliseconds, and the gradient
sweeps and the clip need it every optimizer step."""

from collections.abc import Callable
from typing import NamedTuple

import torch.nn as nn


class _ParameterWalk(NamedTuple):
    """Every module's parameter and submodule tables with their sizes and entries, and each parameter's
    ``requires_grad``: a swap, an addition or a removal anywhere in the tree, or a flip, changes one."""

    model: nn.Module
    sizes: list[tuple[dict, int]]
    slots: list[tuple[dict, str, object]]
    flags: list[tuple[nn.Parameter, bool]]
    value: object

    def holds_for(self, model: nn.Module) -> bool:
        return (
            self.model is model
            and all(len(table) == size for table, size in self.sizes)
            and all(table.get(name) is entry for table, name, entry in self.slots)
            and all(param.requires_grad is flag for param, flag in self.flags)
        )


def _walk(model: nn.Module, value: object) -> _ParameterWalk:
    tables = [table for module in model.modules() for table in (module._parameters, module._modules)]
    return _ParameterWalk(
        model,
        [(table, len(table)) for table in tables],
        [(table, name, entry) for table in tables for name, entry in table.items()],
        [(param, param.requires_grad) for param in model.parameters()],
        value,
    )


class ParameterMemoMixin:
    """The post-wrap setup resets ``_parameter_walk_memos``, as FSDP2 swaps in its own parameter objects."""

    _parameter_walk_memos: dict[str, _ParameterWalk]

    def _memoized_over_parameters[T](self, key: str, model: nn.Module, build: Callable[[], T]) -> T:
        """``build()``, re-run when ``model`` is another object, any module's parameter or submodule slot changes
        (FSDP2 registers its unsharded parameters while a group is gathered) or a parameter flips ``requires_grad``."""
        memos = getattr(self, "_parameter_walk_memos", None)
        if memos is None:
            memos = self._parameter_walk_memos = {}
        memo = memos.get(key)
        if memo is not None and memo.holds_for(model):
            return memo.value
        value = build()
        memos[key] = _walk(model, value)
        return value
