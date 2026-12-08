"""A padding read queued ahead of the forward stands in for the read transformers' flash mask makes in each builder:
the builders answer as the stock mask does, read nothing themselves, and read again once the mask changes."""

from unittest import mock

import pytest
import torch
from transformers import LlamaConfig, masking_utils

from halo.models.attention import padding_mask_read
from halo.models.attention.backend_setup import patch_transformers_packed_sequence_probe
from halo.models.attention.padding_mask_read import (
    flash_attention_mask,
    patch_transformers_flash_mask_padding_read,
)

STOCK = padding_mask_read._STOCK_FLASH_MASK
LENGTH = 6


class _Copied:
    """The CUDA event's stand-in: the flag is final once queued."""

    def synchronize(self) -> None:
        pass


def _queue_read(mask: torch.Tensor) -> None:
    """:func:`queue_padding_read`'s record, built on the host."""
    setattr(mask, padding_mask_read._READ_ATTR, (mask._version, mask.all(), _Copied()))


def _masks() -> dict[str, torch.Tensor]:
    left = torch.ones(2, LENGTH, dtype=torch.int64)
    left[1, :2] = 0
    right = torch.ones(2, LENGTH, dtype=torch.int64)
    right[0, -1] = 0
    return {"none_padded": torch.ones(2, LENGTH, dtype=torch.int64), "left_padded": left, "right_padded": right}


def _same(expected, actual) -> bool:
    return expected is None and actual is None or torch.equal(expected, actual)


@pytest.fixture(autouse=True)
def installed():
    with (
        mock.patch.object(masking_utils, "flash_attention_mask", STOCK),
        mock.patch.object(masking_utils, "_preprocess_mask_arguments", masking_utils._preprocess_mask_arguments),
        mock.patch.dict(masking_utils.ALL_MASK_ATTENTION_FUNCTIONS._global_mapping),
    ):
        patch_transformers_packed_sequence_probe()
        patch_transformers_flash_mask_padding_read()
        yield


def test_every_flash_label_masks_through_the_read():
    mapping = masking_utils.ALL_MASK_ATTENTION_FUNCTIONS._global_mapping
    for label in ("flash_attention_2", "flash_attention_3", "flash_attention_4"):
        assert mapping[label] is flash_attention_mask
    assert masking_utils.flash_attention_mask is flash_attention_mask
    patch_transformers_flash_mask_padding_read()
    assert masking_utils.flash_attention_mask is flash_attention_mask


@pytest.mark.parametrize("kv_length", [LENGTH, LENGTH - 3])
@pytest.mark.parametrize("name", sorted(_masks()))
def test_a_queued_read_answers_as_the_stock_mask(name, kv_length):
    mask = _masks()[name].bool()
    expected = STOCK(2, kv_length, kv_length, attention_mask=mask)
    _queue_read(mask)
    assert _same(expected, flash_attention_mask(2, kv_length, kv_length, attention_mask=mask))


@pytest.mark.parametrize("name", sorted(_masks()))
def test_both_builders_read_nothing_and_answer_as_stock(name):
    config = LlamaConfig(hidden_size=8, num_attention_heads=2, sliding_window=3)
    config._attn_implementation = "flash_attention_3"
    embeds = torch.zeros(2, LENGTH, 8)
    mask = _masks()[name]
    expected = [
        STOCK(2, LENGTH, LENGTH, attention_mask=mask.bool()),
        STOCK(2, LENGTH, LENGTH, attention_mask=mask.bool()),
    ]
    _queue_read(mask)
    with mock.patch.object(torch.Tensor, "all", side_effect=AssertionError("the builder read the mask")):
        built = [
            masking_utils.create_causal_mask(config=config, inputs_embeds=embeds, attention_mask=mask, cache=None),
            masking_utils.create_sliding_window_causal_mask(
                config=config, inputs_embeds=embeds, attention_mask=mask, cache=None
            ),
        ]
    assert all(_same(e, b) for e, b in zip(expected, built, strict=True))


def test_a_mask_changed_after_its_read_is_read_again():
    mask = torch.ones(2, LENGTH, dtype=torch.bool)
    _queue_read(mask)
    mask[0, 0] = False
    assert torch.equal(flash_attention_mask(2, LENGTH, LENGTH, attention_mask=mask), mask)


def test_without_a_queued_read_the_stock_mask_reads():
    mask = torch.ones(2, LENGTH, dtype=torch.bool)
    assert flash_attention_mask(2, LENGTH, LENGTH, attention_mask=mask) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
