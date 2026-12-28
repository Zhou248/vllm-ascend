# SPDX-License-Identifier: Apache-2.0
"""CPU checks for packed verification inputs and independent in-flight storage."""

import numpy as np
import pytest
import torch

from vllm_ascend.worker.v2.sawtooth_prepare import copy_packed_spec_inputs


@pytest.mark.parametrize("widths", [[], [1], [8] * 4, [8] * 16, [8, 1, 4, 2], [8] * 64])
@pytest.mark.parametrize("padding", [0, 3])
def test_verification_packet_preserves_values_padding_and_ownership(widths, padding):
    indices = np.arange(len(widths), dtype=np.int64)[::-1] + 3
    cu = np.cumsum([0] + widths, dtype=np.int32)
    query = cu.copy()
    if widths:
        query[-1] += 127  # Mixed prefill has more query rows than output logits.
    query = np.pad(query, (0, padding), mode="edge")
    out = torch.full((len(query),), -1, dtype=torch.int32)
    address = out.data_ptr()

    packed = copy_packed_spec_inputs(indices, query, cu, out, "cpu")
    idx, logits, expanded, local = packed
    assert out.data_ptr() == address
    assert out.tolist() == query.tolist()
    assert idx.tolist() == indices.tolist()
    assert logits.tolist() == cu.tolist()
    assert expanded.tolist() == [int(index) for index, width in zip(indices, widths) for _ in range(width)]
    assert local.tolist() == [row for width in widths for row in range(width)]
    assert [tensor.dtype for tensor in packed] == [torch.int64, torch.int32, torch.int64, torch.int32]
    if widths:
        assert len({tensor.untyped_storage().data_ptr() for tensor in packed}) == 1
        assert all(tensor.data_ptr() % 8 == 0 for tensor in packed)

    snapshots = [tensor.clone() for tensor in packed]
    successor = copy_packed_spec_inputs(indices + 1, query, cu, out, "cpu")
    for actual, expected in zip(packed, snapshots):
        torch.testing.assert_close(actual, expected)
    assert packed[0].untyped_storage().data_ptr() != successor[0].untyped_storage().data_ptr()


@pytest.mark.parametrize(
    "indices,query,cu",
    [
        ([[4, 7]], [0, 8, 16], [0, 8, 16]),
        ([4, 7], [[0, 8, 16]], [0, 8, 16]),
        ([4, 7], [0, 8, 16], [[0, 8, 16]]),
        ([4, 7], [0, 8, 16], [0, 8]),
        ([4, 7], [0, 8], [0, 8, 16]),
        ([4, 7], [0, 8, 16], [1, 8, 16]),
        ([4, 7], [1, 8, 16], [0, 8, 16]),
        ([4, 7], [0, 8, 16], [0, 0, 8]),
        ([4, 7], [0, 8, 16], [0, 9, 16]),
    ],
)
def test_invalid_verification_packet_leaves_query_buffer_unchanged(indices, query, cu):
    out = torch.full((3,), -1, dtype=torch.int32)
    with pytest.raises(ValueError):
        copy_packed_spec_inputs(indices, query, cu, out, "cpu")
    assert out.tolist() == [-1] * 3
