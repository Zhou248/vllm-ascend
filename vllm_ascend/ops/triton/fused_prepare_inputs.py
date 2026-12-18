# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fuse graph-external input preparation without changing state dependencies."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _fused_prepare_kernel(
    input_ptr,
    pos_ptr,
    seq_ptr,
    padding_ptr,
    next_ptr,
    idx_ptr,
    query_ptr,
    all_ptr,
    prefill_ptr,
    computed_ptr,
    sampled_ptr,
    draft_ptr,
    cu_ptr,
    logits_ptr,
    next_stride,
    all_stride,
    draft_stride,
    num_lookahead,
    max_reqs,
    num_tokens,
    padded_tokens,
    HAS_PREFILL: tl.constexpr,
    BLOCK: tl.constexpr,
    LOOKAHEAD: tl.constexpr,
):
    r = tl.program_id(0)
    n = tl.num_programs(0) - 1
    offsets = tl.arange(0, BLOCK)
    if r == n:
        for base in tl.range(n, max_reqs, BLOCK):
            rows = base + offsets
            tl.store(seq_ptr + rows, 0, rows < max_reqs)
        for base in tl.range(num_tokens, padded_tokens, BLOCK):
            rows = base + offsets
            mask = rows < padded_tokens
            tl.store(input_ptr + rows, 0, mask)
            tl.store(pos_ptr + rows, 0, mask)
            tl.store(padding_ptr + rows, 1, mask)
        return

    state = tl.load(idx_ptr + r)
    start = tl.load(query_ptr + r)
    end = tl.load(query_ptr + r + 1)
    computed = tl.load(computed_ptr + state)
    prefill = tl.load(prefill_ptr + state)
    seq_len = computed + end - start
    tl.store(seq_ptr + r, seq_len)
    cu_start = tl.load(cu_ptr + r)
    cu_end = tl.load(cu_ptr + r + 1)
    num_logits = cu_end - cu_start
    num_drafts = num_logits - 1
    logits_start = end - num_logits
    generated = seq_len > prefill
    use_sample = generated & (seq_len - num_logits >= prefill)
    sampled = tl.load(sampled_ptr + state, mask=use_sample, other=0)

    for base in tl.range(0, end - start, BLOCK):
        local = base + offsets
        rows = start + local
        valid = rows < end
        tl.store(pos_ptr + rows, computed + local, valid)
        tl.store(padding_ptr + rows, 0, valid)
        values = tl.full((BLOCK,), 0, tl.int32)
        write = tl.full((BLOCK,), False, tl.int1)
        if HAS_PREFILL:
            is_prefill = computed < prefill
            values = tl.load(
                all_ptr + state * all_stride + computed + local,
                mask=valid & is_prefill,
                other=0,
            )
            write = write | is_prefill
        sample_row = use_sample & (rows == logits_start)
        draft_row = generated & (rows >= end - num_drafts)
        drafts = tl.load(
            draft_ptr + state * draft_stride + rows - (end - num_drafts),
            mask=valid & draft_row,
            other=0,
        )
        values = tl.where(sample_row, sampled, values)
        values = tl.where(draft_row, drafts, values)
        tl.store(input_ptr + rows, values, valid & (write | sample_row | draft_row))

    for base in tl.range(0, num_logits, BLOCK):
        local = base + offsets
        tl.store(
            logits_ptr + cu_start + local, logits_start + local, local < num_logits
        )

    if HAS_PREFILL:
        if computed < prefill:
            ahead = tl.arange(0, LOOKAHEAD)
            pos = computed + end - start + ahead
            tokens = tl.load(
                all_ptr + state * all_stride + pos,
                mask=(ahead < num_lookahead) & (pos < prefill),
                other=0,
            )
            tl.store(
                next_ptr + ahead * next_stride + state,
                tokens,
                mask=ahead < num_lookahead,
            )


def try_fused_prepare_inputs(
    buffers,
    states,
    idx_mapping,
    query_start_loc,
    cu_num_logits,
    total_num_logits: int,
    num_tokens: int,
    padded_tokens: int,
    has_prefill: bool,
    num_new_sampled_tokens: int = 1,
):
    """Return logits indices, or None before writing for unsupported layouts.

    Runs on the caller's current stream and uses the existing runner buffers.
    It neither changes request state nor introduces cross-slot buffer reuse.
    Fixed-width DSpark and non-speculative sampling with one bonus are supported.
    """
    if num_new_sampled_tokens != 1 or idx_mapping.numel() == 0:
        return None
    vectors = (
        buffers.input_ids,
        buffers.positions,
        buffers.seq_lens,
        buffers.is_padding,
        idx_mapping,
        query_start_loc,
        cu_num_logits,
        states.prefill_len.gpu,
        states.num_computed_tokens.gpu,
    )
    sampled = states.last_sampled_tokens
    if not sampled.is_contiguous() or not (
        sampled.ndim == 1 or (sampled.ndim == 2 and sampled.shape[1] == 1)
    ):
        return None
    matrices = (
        states.next_prefill_tokens,
        states.all_token_ids.gpu,
        states.draft_tokens,
    )
    if any(x.ndim != 1 or not x.is_contiguous() for x in vectors):
        return None
    if any(x.ndim != 2 or x.stride(1) != 1 for x in matrices):
        return None
    if any(
        x.device != buffers.input_ids.device for x in (*vectors, *matrices, sampled)
    ):
        return None
    if (
        buffers.input_ids.dtype != torch.int32
        or states.all_token_ids.gpu.dtype != torch.int32
    ):
        return None
    if not (0 < num_tokens <= padded_tokens <= buffers.input_ids.numel()):
        raise ValueError("Invalid fused preparation token capacity")
    if padded_tokens > min(buffers.positions.numel(), buffers.is_padding.numel()):
        raise ValueError("Insufficient fused preparation output capacity")
    num_reqs = idx_mapping.numel()
    if query_start_loc.numel() < num_reqs + 1 or cu_num_logits.numel() != num_reqs + 1:
        raise ValueError("Invalid fused preparation request boundaries")
    if num_reqs > buffers.seq_lens.numel() or total_num_logits < num_reqs:
        raise ValueError("Invalid fused preparation request capacity")
    logits = torch.empty(
        total_num_logits, dtype=torch.int64, device=buffers.input_ids.device
    )
    next_tokens = states.next_prefill_tokens
    _fused_prepare_kernel[(num_reqs + 1,)](
        buffers.input_ids,
        buffers.positions,
        buffers.seq_lens,
        buffers.is_padding,
        next_tokens,
        idx_mapping,
        query_start_loc,
        states.all_token_ids.gpu,
        states.prefill_len.gpu,
        states.num_computed_tokens.gpu,
        states.last_sampled_tokens,
        states.draft_tokens,
        cu_num_logits,
        logits,
        next_tokens.stride(0),
        states.all_token_ids.gpu.stride(0),
        states.draft_tokens.stride(0),
        next_tokens.shape[0],
        buffers.seq_lens.numel(),
        num_tokens,
        padded_tokens,
        HAS_PREFILL=has_prefill,
        BLOCK=256,
        LOOKAHEAD=triton.next_power_of_2(max(1, next_tokens.shape[0])),
    )
    return logits
