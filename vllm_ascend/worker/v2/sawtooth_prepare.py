# SPDX-License-Identifier: Apache-2.0
"""Restore immutable request lengths between virtual rounds."""

import numpy as np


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
