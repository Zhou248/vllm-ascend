# SPDX-License-Identifier: Apache-2.0
"""Split an admitted single-token decode batch without fake requests."""

from dataclasses import replace


def split_decode_output(output, capture_sizes):
    ids = list(output.num_scheduled_tokens)
    cached = output.scheduled_cached_reqs
    if (
        len(ids) < 2
        or not output.sawtooth_has_decode
        or any(n != 1 for n in output.num_scheduled_tokens.values())
        or output.scheduled_new_reqs
        or set(cached.req_ids) != set(ids)
        or any(n <= 0 for n in cached.num_output_tokens)
        or output.scheduled_spec_decode_tokens
        or output.scheduled_encoder_inputs
        or output.has_structured_output_requests
        or output.pending_structured_output_tokens
        or output.kv_connector_metadata is not None
        or output.ec_connector_metadata is not None
        or output.encoder_input_updates
        or output.has_sync_kv_loads
        or output.aux_output_connector_metadata is not None
        or output.kv_connector_block_state is not None
        or output.has_pending_kv_transfers
        or output.kv_checksum_scheduled
        or output.kv_checksums_to_send
        or output.mamba_prefill_checkpoints
        or output.encoder_cache_events
    ):
        return None
    sizes = sorted(set(capture_sizes))
    padded = next((n for n in sizes if n >= len(ids)), None)
    if padded is None or padded % 2 or padded // 2 not in sizes:
        return None
    half = padded // 2
    if half >= len(ids):
        return None
    parts = []
    for part, selected in enumerate((ids[:half], ids[half:])):
        selected_set = set(selected)
        indices = [i for i, rid in enumerate(cached.req_ids) if rid in selected_set]

        def take(values):
            return [values[i] for i in indices] if values else []  # noqa: B023 - consumed immediately in this iteration

        child_cached = replace(
            cached,
            req_ids=take(cached.req_ids),
            new_token_ids=take(cached.new_token_ids),
            new_block_ids=take(cached.new_block_ids),
            num_computed_tokens=take(cached.num_computed_tokens),
            num_output_tokens=take(cached.num_output_tokens),
        )

        def subset(values):
            return None if values is None else {k: x for k, x in values.items() if k in selected_set}  # noqa: B023 - consumed immediately in this iteration

        parts.append(
            replace(
                output,
                scheduled_cached_reqs=child_cached,
                num_scheduled_tokens={rid: 1 for rid in selected},
                total_num_scheduled_tokens=len(selected),
                sawtooth_request_steps=subset(output.sawtooth_request_steps),
                sawtooth_token_ends=subset(output.sawtooth_token_ends),
                sawtooth_decode_graph_size=half,
                finished_req_ids=output.finished_req_ids if part == 0 else set(),
                preempted_req_ids=output.preempted_req_ids if part == 0 else None,
                free_encoder_mm_hashes=output.free_encoder_mm_hashes if part == 0 else [],
                new_block_ids_to_zero=output.new_block_ids_to_zero if part == 0 else None,
                kv_cache_block_copies=output.kv_cache_block_copies if part == 0 else None,
            )
        )
    return tuple(parts)
