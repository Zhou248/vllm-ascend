# SPDX-License-Identifier: Apache-2.0
"""Pack graph-external input descriptions without reusing live device storage."""

import numpy as np
import torch
from vllm.utils.torch_utils import async_tensor_h2d


def pack_input_arrays(idx_mapping, query_start_loc):
    arrays = (
        np.ascontiguousarray(idx_mapping, dtype=np.int64),
        np.ascontiguousarray(query_start_loc, dtype=np.int32),
        np.arange(len(idx_mapping) + 1, dtype=np.int32),
        np.zeros(len(idx_mapping), dtype=np.int32),
    )
    offsets = []
    size = 0
    for array in arrays:
        if array.ndim != 1:
            raise ValueError("Packed input descriptions must be vectors")
        size = (size + 7) // 8 * 8
        offsets.append((size, size + array.nbytes))
        size += array.nbytes
    packet = np.zeros(size, dtype=np.uint8)
    for array, (start, end) in zip(arrays, offsets):
        packet[start:end] = array.view(np.uint8)
    return packet, tuple(offsets)


def copy_packed_inputs(idx_mapping, query_start_loc, query_out, device):
    packet, offsets = pack_input_arrays(idx_mapping, query_start_loc)
    storage = async_tensor_h2d(packet, device=device)
    dtypes = (torch.int64, torch.int32, torch.int32, torch.int32)
    views = tuple(storage[start:end].view(dtype) for (start, end), dtype in zip(offsets, dtypes))
    # Keep the captured query buffer address and compute-stream write order.
    query_out.copy_(views[1], non_blocking=True)
    return views[0], views[2], views[3]


def copy_sawtooth_seq_lens(seq_lens_np, req_ids, steps):
    """Write immutable virtual-round positions through the pinned CPU view.

    Materialize before writing so a missing request cannot partially update
    the buffer. Leave padding and the device-side exact lengths unchanged.
    """
    count = len(req_ids)
    if count > len(seq_lens_np):
        raise ValueError("Request count exceeds the sequence-length buffer")
    values = np.fromiter(
        (steps[req_id].token_end for req_id in req_ids),
        dtype=seq_lens_np.dtype,
        count=count,
    )
    seq_lens_np[:count] = values


def copy_packed_spec_inputs(idx_mapping, query_start_loc, cu_num_logits, query_out, device):
    """Transfer verification boundaries and expanded request rows as one packet."""
    indices = np.ascontiguousarray(idx_mapping, dtype=np.int64)
    query = np.ascontiguousarray(query_start_loc, dtype=np.int32)
    cu = np.ascontiguousarray(cu_num_logits, dtype=np.int32)
    if (
        indices.ndim != 1
        or query.ndim != 1
        or cu.ndim != 1
        or len(cu) != len(indices) + 1
        or len(query) < len(cu)
        or cu[0] != 0
        or query[0] != 0
    ):
        raise ValueError("Invalid verification input boundaries")
    widths = np.diff(cu)
    if np.any(widths <= 0) or np.any(widths > np.diff(query[: len(cu)])):
        raise ValueError("Verification logits exceed scheduled query tokens")
    expanded = np.repeat(indices, widths)
    local = np.arange(int(cu[-1]), dtype=np.int32) - np.repeat(cu[:-1], widths)
    arrays = (indices, query, cu, expanded, local)
    offsets, size = [], 0
    for array in arrays:
        size = (size + 7) // 8 * 8
        offsets.append((size, size + array.nbytes))
        size += array.nbytes
    packet = np.zeros(size, dtype=np.uint8)
    for array, (start, end) in zip(arrays, offsets):
        packet[start:end] = array.view(np.uint8)
    storage = async_tensor_h2d(packet, device=device)
    dtypes = (torch.int64, torch.int32, torch.int32, torch.int64, torch.int32)
    views = tuple(storage[a:b].view(dtype) for (a, b), dtype in zip(offsets, dtypes))
    query_out.copy_(views[1], non_blocking=True)
    return views[0], views[2], views[3], views[4]
