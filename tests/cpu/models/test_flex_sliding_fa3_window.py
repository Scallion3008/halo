"""On Hopper, ``sdpa_flex_sliding`` runs a sliding-window call of at least ``FA3_SLIDING_MIN_ROWS`` batch rows x tokens
on FA3 varlen over the documents its mask holds: the mask is read once into ``cu_seqlens``, and a smaller call or a
mask that is not exactly a causal window over whole documents stays on FlexAttention."""

from unittest.mock import patch

import pytest
import torch

from halo.models.attention import sdpa_flex_sliding
from tests.common.attention_stubs import causal_attention
from tests.common.flex_sliding import flex_sliding_on_cpu

# Stands in for an FA3 build that imports; ``_fa3_sliding_serves`` only checks that one does.
_INSTALLED = object()


def _documents(lengths: list[int], pad: int = 0) -> torch.Tensor:
    """A packed row's document-causal ``[Q, K]`` mask; a padded tail attends nothing and is never attended."""
    document = torch.cat([torch.full((n,), i) for i, n in enumerate(lengths)] + [torch.full((pad,), -1)])
    positions = torch.arange(document.numel())
    real = document >= 0
    return (document[:, None] == document[None]) & (positions[None] <= positions[:, None]) & real[:, None] & real


def _window(lengths: list[int], window: int, pad: int = 0) -> torch.Tensor:
    """The mask transformers builds for a sliding layer: each query's last ``window`` keys, itself included."""
    positions = torch.arange(sum(lengths) + pad)
    return _documents(lengths, pad) & (positions[:, None] - positions[None] < window)


def _batch(*rows: torch.Tensor) -> torch.Tensor:
    return torch.stack(rows)[:, None]


@pytest.mark.parametrize(
    "rows, window",
    [
        ([[300, 7, 150]], 64),
        ([[200, 257], [457]], 32),
        ([[457]], 1024),  # one document shorter than the window: plain causal
        ([[1] * 5], 1),
        ([[40, 60]], 2),
    ],
)
def test_windowed_documents_are_read_off_the_mask(rows, window):
    seq = sum(rows[0])
    mask = _batch(*(_window(lengths, window) for lengths in rows))
    cu_seqlens, max_len = sdpa_flex_sliding.sliding_documents(mask, window)
    lengths = [n for row in rows for n in row]
    assert cu_seqlens.dtype == torch.int32
    assert cu_seqlens.tolist() == [0, *torch.tensor(lengths).cumsum(0).tolist()]
    assert cu_seqlens[-1] == len(rows) * seq
    assert max_len == max(lengths)
    assert sdpa_flex_sliding.sliding_documents(mask, window)[0] is cu_seqlens  # cached on the mask


def _hole(mask: torch.Tensor, query: int, key: int) -> torch.Tensor:
    mask = mask.clone()
    mask[query, key] = False
    return mask


@pytest.mark.parametrize(
    "mask, window",
    [
        (_window([200, 100], 64, pad=40), 64),  # a padded query attends nothing
        (_window([300, 100], 64), 32),  # the mask's window is wider than the call's
        (_window([300, 100], 32), 64),  # and narrower
        (_documents([300, 100]), 64),  # no window: a query past it sees its whole document
        (_hole(_window([300, 100], 64), 250, 240), 64),
        (_hole(_window([300, 100], 64), 250, 250), 64),  # a query that does not attend itself
    ],
    ids=["padded", "wider", "narrower", "no-window", "hole", "no-diagonal"],
)
def test_masks_that_are_not_a_window_over_documents_have_none(mask, window):
    assert sdpa_flex_sliding.sliding_documents(mask[None, None], window) is None


def test_one_row_off_the_window_takes_the_batch_off():
    good, bad = _window([300, 100], 64), _window([200, 100], 64, pad=100)
    assert sdpa_flex_sliding.sliding_documents(_batch(good, good), 64) is not None
    assert sdpa_flex_sliding.sliding_documents(_batch(good, bad), 64) is None
    assert sdpa_flex_sliding.sliding_documents(_batch(bad, good), 64) is None


class _ReferenceVarlen:
    """FA3's varlen signature over eager attention, recording each call's keyword arguments."""

    def __init__(self):
        self.calls = []

    def __call__(self, q, k, v, cu_q, cu_k, max_q, max_k, *, softmax_scale, causal, window_size, deterministic):
        self.calls.append(
            {
                "cu": cu_q.tolist(),
                "cu_k": cu_k.tolist(),
                "max": (max_q, max_k),
                "scale": softmax_scale,
                "causal": causal,
                "window_size": window_size,
                "deterministic": deterministic,
                "dtype": q.dtype,
            }
        )
        q, k, v = (t.as_subclass(torch.Tensor) for t in (q, k, v))
        group = q.shape[1] // k.shape[1]
        out = torch.empty_like(q)
        bounds = cu_q.as_subclass(torch.Tensor).tolist()
        for start, end in zip(bounds[:-1], bounds[1:], strict=True):
            qq = q[start:end].transpose(0, 1).float()
            kk, vv = (t[start:end].repeat_interleave(group, 1).transpose(0, 1).float() for t in (k, v))
            pos = torch.arange(end - start)
            allowed = (pos[None] <= pos[:, None]) & (pos[:, None] - pos[None] <= window_size[0])
            scores = (qq @ kk.transpose(-1, -2) * softmax_scale).masked_fill(~allowed, float("-inf"))
            out[start:end] = (torch.softmax(scores, -1) @ vv).transpose(0, 1).to(q.dtype)
        return out


@pytest.fixture
def fa3_at_any_rows(monkeypatch):
    """The routing tests' rows sit below FA3's row floor."""
    monkeypatch.setattr(sdpa_flex_sliding, "FA3_SLIDING_MIN_ROWS", 1)


def _dense_reference(q, k, v, mask, scale):
    group = q.shape[1] // k.shape[1]
    kk, vv = (t.repeat_interleave(group, 1).float() for t in (k, v))
    scores = (q.float() @ kk.transpose(-1, -2) * scale).masked_fill(~mask, float("-inf"))
    return (torch.softmax(scores, -1) @ vv).transpose(1, 2)


def _inputs(batch, seq, heads=4, kv_heads=2, dim=64, dtype=torch.bfloat16):
    gen = torch.Generator().manual_seed(seq)
    return tuple(torch.randn(batch, h, seq, dim, generator=gen).to(dtype) for h in (heads, kv_heads, kv_heads))


def test_a_sliding_call_on_hopper_runs_fa3_over_its_documents(fa3_at_any_rows):
    window, rows = 64, [[300, 7, 150], [457]]
    mask = _batch(*(_window(lengths, window) for lengths in rows))
    q, k, v = _inputs(len(rows), 457)
    kernel = _ReferenceVarlen()
    module = causal_attention(4, 2, 64, scaling=0.125, sliding_window=window)
    with patch.object(sdpa_flex_sliding, "_hopper_fa3_varlen", lambda: kernel):
        out, weights = flex_sliding_on_cpu(module, q, k, v, mask, scaling=0.125, sliding_window=window)
    assert weights is None
    (call,) = kernel.calls
    assert call["cu"] == call["cu_k"] == [0, 300, 307, 457, 914]
    assert call["max"] == (457, 457)
    assert call["scale"] == 0.125
    assert call["causal"] is True
    assert call["window_size"] == (window - 1, 0)
    assert call["deterministic"] is False
    assert out.shape == (2, 457, 4, 64)
    torch.testing.assert_close(out.float(), _dense_reference(q, k, v, mask, 0.125), rtol=2e-2, atol=2e-2)


def test_the_documents_are_read_once_per_mask(fa3_at_any_rows):
    window = 32
    mask = _batch(_window([100, 60], window))
    q, k, v = _inputs(1, 160)
    kernel = _ReferenceVarlen()
    module = causal_attention(4, 2, 64, sliding_window=window)
    with (
        patch.object(sdpa_flex_sliding, "_hopper_fa3_varlen", lambda: kernel),
        patch.object(sdpa_flex_sliding, "key_intervals", wraps=sdpa_flex_sliding.key_intervals) as intervals,
    ):
        for _ in range(3):  # three sliding layers of one forward
            flex_sliding_on_cpu(module, q, k, v, mask, scaling=1.0, sliding_window=window)
    assert len(kernel.calls) == 3
    assert intervals.call_count == 1


@pytest.mark.parametrize("seq", [sdpa_flex_sliding.FA3_SLIDING_MIN_ROWS - 1, sdpa_flex_sliding.FA3_SLIDING_MIN_ROWS])
def test_a_call_under_the_row_floor_keeps_flexattention(seq):
    window = 64
    mask = _batch(_window([seq], window))
    q, k, v = _inputs(1, seq, heads=2, kv_heads=1, dim=16)
    kernel, flex = _ReferenceVarlen(), []

    def flex_spy(query, key, value, block_masks, scaling):
        flex.append(query.shape)
        return torch.zeros(query.shape[0], query.shape[2], query.shape[1], value.shape[-1])

    module = causal_attention(2, 1, 16, sliding_window=window)
    with (
        patch.object(sdpa_flex_sliding, "_hopper_fa3_varlen", lambda: kernel),
        patch.object(sdpa_flex_sliding, "_block_sparse_attention", flex_spy),
    ):
        flex_sliding_on_cpu(module, q, k, v, mask, scaling=1.0, sliding_window=window)
    on_fa3 = seq >= sdpa_flex_sliding.FA3_SLIDING_MIN_ROWS
    assert (len(kernel.calls), len(flex)) == ((1, 0) if on_fa3 else (0, 1))


def _serves(q, k, v, mask, window, kernel=_INSTALLED):
    with patch.object(sdpa_flex_sliding, "_hopper_fa3_varlen", lambda: kernel):
        return sdpa_flex_sliding._fa3_sliding_serves(q, k, v, mask, window)


def test_fa3_takes_only_sliding_self_attention_it_has_a_kernel_for(monkeypatch):
    q, k, v = _inputs(1, 160)
    mask = _batch(_window([160], 32))
    assert _serves(q, k, v, mask, 32)
    assert not _serves(q, k, v, mask, None)  # a global layer
    assert not _serves(q, k, v, None, 32)
    assert not _serves(q, k, v, mask, 32, kernel=None)  # not Hopper, or no FA3 build
    wide = _inputs(1, 160, dim=512)
    assert not _serves(*wide, mask, 32)  # past FlashAttention's widest head
    odd_heads = _inputs(1, 160, heads=3, kv_heads=2)
    assert not _serves(*odd_heads, mask, 32)
    monkeypatch.setenv("HALO_SLIDING_FA3", "0")
    assert not _serves(q, k, v, mask, 32)


def test_inputs_fa3_has_no_kernel_for_stay_off_it():
    q, k, v = _inputs(1, 160, dtype=torch.float32)
    documents = (torch.tensor([0, 160], dtype=torch.int32), 160)
    kernel = _ReferenceVarlen()
    with patch.object(sdpa_flex_sliding, "_hopper_fa3_varlen", lambda: kernel):
        assert sdpa_flex_sliding._fa3_sliding_attention(q, k, v, documents, 32, 1.0) is None
    assert not kernel.calls


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
