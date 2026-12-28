# SPDX-License-Identifier: Apache-2.0
"""Fuse A3 target metadata preparation into existing, caller-owned buffers."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["N", "ACTUAL", "TOKENS"])
def _target_slots(
    S,
    P,
    Q,
    OUT,
    F,
    N,
    ACTUAL,
    TOKENS,
    RATIO: tl.constexpr,
    CACHE: tl.constexpr,
    C2: tl.constexpr,
    HAS_POS: tl.constexpr,
    SKIP: tl.constexpr,
    OS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    s = tl.load(S + i, i < N, other=-1).to(tl.int64)
    valid = s >= 0
    if RATIO != 1:
        valid = valid & ((s + 1) % RATIO == 0)
        s = tl.where(valid, tl.maximum(s, 0) // RATIO, -1)
    if C2:
        if SKIP:
            valid = tl.full((BLOCK,), False, tl.int1)
        else:
            end = tl.minimum(tl.load(Q + ACTUAL), TOKENS)
            valid = valid & (i < end)
            if HAS_POS:
                pos = tl.load(P + i, i < N, other=0)
                valid = valid & (pos % 2 != 0)
    physical = tl.maximum(s, 0)
    tl.store(OUT + i * OS, tl.where(valid, physical // CACHE, -1), i < N)
    tl.store(OUT + i * OS + 1, tl.where(valid, physical % CACHE, -1), i < N)
    tl.store(F + i, tl.where(valid, s, -1), i < N)


@triton.jit(do_not_specialize=["NR", "NT", "ACTUAL", "TOKENS"])
def _target_ring(
    Q,
    L,
    P,
    BT,
    R,
    M,
    SP,
    NR,
    NT,
    ACTUAL,
    TOKENS,
    SKIP: tl.constexpr,
    BS: tl.constexpr,
    RS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    # Match the native .int() conversion before arithmetic.
    start = tl.load(Q + i, i < NR, other=0).to(tl.int32)
    end = tl.load(Q + i + 1, i < NR, other=0).to(tl.int32)
    seq = tl.load(L + i, i < NR, other=0)
    used = tl.maximum(tl.minimum(end, TOKENS) - start, 0)
    used = tl.where(i < ACTUAL, used, 0)
    if SKIP:
        used = tl.full((BLOCK,), 0, tl.int32)
    block = tl.load(BT + i * BS, i < NR, other=0)
    tl.store(R + i, tl.maximum(seq - (end - start), 0), i < NR)
    tl.store(R + RS + i, used, i < NR)
    tl.store(R + 2 * RS + i, start, i < NR)
    tl.store(R + 3 * RS + i, start, i < NR)
    tl.store(R + 4 * RS + i, tl.where(used > 0, block, 0), i < NR)
    limit = tl.minimum(tl.load(Q + ACTUAL), TOKENS)
    pos = tl.load(P + i, i < NT, other=0)
    complete = (pos % 2 != 0) & (i < limit)
    if SKIP:
        complete = tl.full((BLOCK,), False, tl.int1)
    tl.store(M + i, complete, i < NT)
    tl.store(SP + i, tl.where(complete, pos - 1, 0), i < NT)


def _ints(*xs):
    return (
        all(x.device.type == "npu" and x.dtype in (torch.int32, torch.int64) for x in xs)
        and len({x.device for x in xs}) == 1
    )


def try_target_slots(slots, positions, offsets, coordinates, flat, *, actual, tokens, ratio, block_size, c2, skip):
    n = slots.numel()
    if not (
        _ints(slots, offsets, coordinates, flat)
        and slots.ndim == offsets.ndim == flat.ndim == 1
        and slots.is_contiguous()
        and offsets.is_contiguous()
        and flat.is_contiguous()
        and coordinates.ndim == 2
        and coordinates.shape == (n, 2)
        and coordinates.stride(1) == 1
        and coordinates.stride(0) >= 2
        and flat.numel() == n
        and 0 <= actual < offsets.numel()
        and 0 <= tokens <= n
        and ratio > 0
        and block_size > 0
    ):
        return False
    if positions is not None and not (
        _ints(slots, positions) and positions.ndim == 1 and positions.is_contiguous() and positions.numel() >= n
    ):
        return False
    if n:
        _target_slots[(triton.cdiv(n, 256),)](
            slots,
            positions if positions is not None else slots,
            offsets,
            coordinates,
            flat,
            n,
            actual,
            tokens,
            ratio,
            block_size,
            c2,
            positions is not None,
            skip,
            coordinates.stride(0),
            256,
        )
    return True


def try_target_ring(
    offsets, lengths, positions, block_table, ring, mask, source, *, num_reqs, num_tokens, actual, tokens, skip
):
    if not (
        _ints(offsets, lengths, positions, block_table, ring, source)
        and mask.device == positions.device
        and mask.dtype == torch.bool
        and offsets.ndim == lengths.ndim == positions.ndim == source.ndim == mask.ndim == 1
        and all(x.is_contiguous() for x in (offsets, lengths, positions, source, mask))
        and block_table.ndim == ring.ndim == 2
        and block_table.stride(1) == ring.stride(1) == 1
        and ring.shape[0] >= 5
        and ring.shape[1] >= num_reqs
        and block_table.shape[0] >= num_reqs
        and block_table.shape[1] > 0
        and 0 <= actual <= num_reqs < offsets.numel()
        and lengths.numel() >= num_reqs
        and positions.numel() >= num_tokens
        and mask.numel() >= num_tokens
        and source.numel() >= num_tokens
        and 0 <= tokens <= num_tokens
    ):
        return False
    count = max(num_reqs, num_tokens)
    if count:
        _target_ring[(triton.cdiv(count, 256),)](
            offsets,
            lengths,
            positions,
            block_table,
            ring,
            mask,
            source,
            num_reqs,
            num_tokens,
            actual,
            tokens,
            skip,
            block_table.stride(0),
            ring.stride(0),
            256,
        )
    return True
