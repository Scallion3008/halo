"""Load-time compilation of TRL's fused ``selective_log_softmax`` kernels, which TRL leaves at Triton's default
specialization: a launch is keyed on each row-count and stride argument being 1 or a multiple of 16 and on each
pointer's 16-byte alignment, so a row of a new length class would otherwise compile mid-run."""

import torch
from trl.trainer.utils import selective_log_softmax

# Triton keys a launch on whether each integer argument is 1 or a multiple of this.
_TRITON_INT_DIVISOR = 16


def warm_selective_log_softmax(vocab_size: int, dtype: torch.dtype, device: torch.device) -> None:
    """Compile every variant a ``[B, C, vocab_size]`` call selects, forward and backward: every residue of ``C`` for
    the two logits layouts a scorer passes (a window of a longer row, and a whole row). The caller keeps ``index`` a
    fresh tensor, whose start is aligned and whose strides follow ``C``. Rank-local; a no-op off CUDA, where the
    kernels do not run."""
    if torch.device(device).type != "cuda":
        return
    with torch.enable_grad():
        for rows in range(1, _TRITON_INT_DIVISOR + 2):
            index = torch.zeros(1, rows, dtype=torch.long, device=device)
            longer = torch.zeros(1, rows + 1, vocab_size, dtype=dtype, device=device, requires_grad=True)
            whole = torch.zeros(1, rows, vocab_size, dtype=dtype, device=device, requires_grad=True)
            for leaf, logits in ((longer, longer[:, :-1]), (whole, whole)):
                torch.autograd.grad(selective_log_softmax(logits, index).sum(), leaf)
