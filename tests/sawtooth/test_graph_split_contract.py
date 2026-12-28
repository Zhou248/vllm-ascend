# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise split logic on CPU with the current scheduler fields."""

from dataclasses import make_dataclass

import pytest

from vllm_ascend.sawtooth.decode_split import split_decode_output


def _record(**fields):
    return make_dataclass("Record", fields.keys())(**fields)


@pytest.mark.parametrize("rows, half", [(3, 2), (13, 8), (61, 32), (128, 64), (130, 128)])
def test_graph_bucket_keeps_only_real_rows(rows, half):
    ids = list(map(str, range(rows)))
    cached = _record(
        req_ids=ids[::-1],
        new_token_ids=[[i] for i in reversed(range(rows))],
        new_block_ids=[([i],) for i in reversed(range(rows))],
        num_computed_tokens=[100] * rows,
        num_output_tokens=[1] * rows,
    )
    out = _record(
        scheduled_cached_reqs=cached,
        scheduled_new_reqs=[],
        num_scheduled_tokens=dict.fromkeys(ids, 1),
        total_num_scheduled_tokens=rows,
        sawtooth_has_decode=True,
        sawtooth_request_steps=dict.fromkeys(ids, None),
        sawtooth_token_ends=dict.fromkeys(ids, 101),
        sawtooth_decode_graph_size=0,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        has_structured_output_requests=False,
        pending_structured_output_tokens=False,
        kv_connector_metadata=None,
        ec_connector_metadata=None,
        encoder_input_updates=None,
        has_sync_kv_loads=False,
        aux_output_connector_metadata=None,
        kv_connector_block_state=None,
        has_pending_kv_transfers=False,
        kv_checksum_scheduled=False,
        kv_checksums_to_send=None,
        mamba_prefill_checkpoints=None,
        encoder_cache_events=None,
        finished_req_ids={"old"},
        preempted_req_ids=None,
        free_encoder_mm_hashes=[],
        new_block_ids_to_zero=[7],
        kv_cache_block_copies=None,
    )
    sizes = [1 << i for i in range(9)]
    first, second = split_decode_output(out, sizes)
    assert first.sawtooth_decode_graph_size == second.sawtooth_decode_graph_size == half
    assert first.total_num_scheduled_tokens + second.total_num_scheduled_tokens == rows
    assert list(first.num_scheduled_tokens) + list(second.num_scheduled_tokens) == ids
    for part in (first, second):
        saved = part.scheduled_cached_reqs
        assert [int(i) for i in saved.req_ids] == [x[0][0] for x in saved.new_block_ids]
    assert first.finished_req_ids == {"old"} and not second.finished_req_ids
    assert first.new_block_ids_to_zero == [7] and second.new_block_ids_to_zero is None
    out.has_pending_kv_transfers = True
    assert split_decode_output(out, sizes) is None
    out.has_pending_kv_transfers = False
    out.scheduled_spec_decode_tokens = {ids[0]: [1, 2, 3]}
    assert split_decode_output(out, sizes) is None
