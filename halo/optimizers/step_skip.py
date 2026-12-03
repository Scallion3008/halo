"""The optimizer step a device-side flag skips, so the host never waits for the verdict that decides it. Its host
bookkeeping still moves, and :meth:`DeviceStepSkipMixin.settle_step` rolls that back once the flag is read."""

import torch
from torch import Tensor


def write_unless_skipped(dst: Tensor, value: Tensor, skip: Tensor | None) -> None:
    if skip is None:
        dst.copy_(value)
    else:
        torch.where(skip, dst, value, out=dst)


class DeviceStepSkipMixin:
    """The subclass's step calls :meth:`_take_step_skip` once, before any state, and hands the flag to every write."""

    _armed_skip: Tensor | None = None
    # Pre-step snapshot per param: None if absent, the step count once state tensors exist, else a shallow dict copy.
    _state_before_step: list[tuple[Tensor, int | dict | None]] | None = None

    def skip_next_step_if(self, flag: Tensor) -> None:
        """``flag`` is a 0-dim bool on the parameters' device."""
        self._armed_skip = flag

    def settle_step(self, skipped: bool) -> None:
        """Where ``skipped``, return every step count and state entry to its value before the step. Either way drop the
        recorded state, which would keep tensors a later ``load_state_dict`` replaces alive until the next step."""
        before_step, self._state_before_step = self._state_before_step, None
        if not skipped:
            return
        if before_step is None:
            raise RuntimeError(
                f"{type(self).__name__}.settle_step: the last step ran without a skip flag, so it recorded no state "
                f"to return to. Settle as skipped only a step skip_next_step_if armed."
            )
        for p, before in before_step:
            if before is None:
                self.state.pop(p, None)
            elif isinstance(before, dict):
                self.state[p] = before
            else:
                self.state[p]["step"] = before

    def _take_step_skip(self, param_groups: list[dict]) -> Tensor | None:
        """A flagged step first records the state of ``param_groups``' parameters for :meth:`settle_step`."""
        flag, self._armed_skip = self._armed_skip, None
        if flag is None:
            self._state_before_step = None
            return None
        state_map = self.state
        before: list[tuple[Tensor, int | dict | None]] = []
        for group in param_groups:
            for p in group["params"]:
                if p not in state_map:
                    before.append((p, None))
                else:
                    entry = state_map[p]
                    # Once state tensors exist beside "step", a step only mutates "step" on the host.
                    if len(entry) > 1 and "step" in entry:
                        before.append((p, entry["step"]))
                    else:
                        before.append((p, dict(entry)))
        self._state_before_step = before
        return flag
