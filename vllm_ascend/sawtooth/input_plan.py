# SPDX-License-Identifier: Apache-2.0
"""Immutable CPU input descriptions; never contain mutable worker/KV state."""

from itertools import accumulate


def build_cpu_input_plan(output, decode_query_len=1):
    counts = output.num_scheduled_tokens
    if not counts:
        return None
    drafts = output.scheduled_spec_decode_tokens
    ids = tuple(
        sorted(
            counts,
            key=lambda rid: (
                not drafts.get(rid),
                counts[rid] != decode_query_len,
                counts[rid],
            ),
        )
    )
    sizes = tuple(counts[rid] for rid in ids)
    widths = tuple(len(drafts.get(rid, ())) for rid in ids)
    if (
        decode_query_len < 1
        or any(n <= 0 or w >= n for n, w in zip(sizes, widths))
        or sum(sizes) != output.total_num_scheduled_tokens
        or drafts.keys() - counts.keys()
    ):
        raise ValueError("Invalid scheduled-token counts for CPU input plan")
    return ids, sizes, (0, *accumulate(sizes)), (decode_query_len, widths)


def get_cpu_input_plan(output, decode_query_len=1):
    plan = getattr(output, "sawtooth_cpu_input_plan", None)
    if plan is None:
        return None
    ids, sizes, offsets, signature = plan
    if signature[0] != decode_query_len:
        return None
    counts = output.num_scheduled_tokens
    drafts = output.scheduled_spec_decode_tokens
    if (
        len(ids) != len(counts)
        or len(set(ids)) != len(ids)
        or len(sizes) != len(ids)
        or any(counts.get(rid) != n for rid, n in zip(ids, sizes))
        or tuple(offsets) != (0, *accumulate(sizes))
        or offsets[-1] != output.total_num_scheduled_tokens
        or signature[1] != tuple(len(drafts.get(rid, ())) for rid in ids)
        or drafts.keys() - counts.keys()
    ):
        raise RuntimeError("Stale CPU input plan")
    return ids, sizes, offsets
