# SPDX-License-Identifier: Apache-2.0
"""Eager, unsharded RoPE SFA prefill views for the v0.34 cache owners."""

from dataclasses import replace

from vllm_ascend.attention.dsa_pcp_chunking import compute_pcp_chunk_geometries


def supports_indexer_views(idx, tokens):
    # Deferred QLI outputs and DCP/PCP layouts belong to the full step.
    return (
        idx is not None
        and idx.num_actual_tokens == tokens
        and not idx.uses_pcp_sharded_layout
        and idx.topk_selector is None
        and idx.kv_gather_block_ids is None
        and idx.local_visible_lengths is None
        and idx.qli_dcp_args is None
        and idx.qli_inputs is None
        and idx.qli_metadata is None
        and idx.qli_metadata_group_id is None
        and all(x is not None and x.shape[0] >= tokens for x in (idx.cos, idx.sin, idx.slot_mapping))
    )


def iter_sfa_views(meta, idx, size):
    """Compact intersecting requests and retain absolute KV indices in both tables."""
    geometries = compute_pcp_chunk_geometries(meta.chunk_starts_cpu, meta.num_actual_tokens, size)
    for g in geometries:
        rows = slice(g.start, g.end)
        ids = g.request_indices.to(meta.seq_lens.device)
        starts = g.query_start_loc.to(meta.seq_lens.device)
        tail = g.trailing_tokens.to(meta.seq_lens.device, meta.seq_lens.dtype)
        seq = meta.seq_lens.index_select(0, ids) - tail
        host_seq = meta.seq_lens_cpu[g.request_indices]
        host_seq = host_seq - g.trailing_tokens.to(host_seq.dtype)
        n = g.end - g.start
        lens = dict(num_actual_tokens=n, query_start_loc=starts, cum_query_lens=starts[1:], seq_lens=seq)
        attn = replace(
            meta,
            **lens,
            num_input_tokens=n,
            num_prefills=ids.numel(),
            block_table=meta.block_table.index_select(0, ids),
            seq_lens_cpu=host_seq,
            cos=meta.cos[rows],
            sin=meta.sin[rows],
            positions=meta.positions[rows],
            slot_mapping=meta.slot_mapping[rows],
            pcp_slot_mapping=None,
            max_query_len=int(g.query_start_loc.diff().max()),
            max_seq_len=int(host_seq.max()),
            chunk_starts_cpu=None,
            reshape_cache_event=None,
        )
        indexer = replace(
            idx,
            **lens,
            actual_seq_lengths_query=starts[1:],
            actual_seq_lengths_key=seq,
            block_table=idx.block_table.index_select(0, ids),
            cos=idx.cos[rows],
            sin=idx.sin[rows],
            slot_mapping=idx.slot_mapping[rows],
            cache_scatter_indices=None if idx.cache_scatter_indices is None else idx.cache_scatter_indices[rows],
        )
        yield rows, attn, indexer
