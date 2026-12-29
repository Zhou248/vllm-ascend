# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Logical admission and graph dispatch at the native v2 runner boundary."""

from types import SimpleNamespace as NS

import pytest

from vllm_ascend.worker.v2.model_runner import NPUModelRunner


def test_one_update_per_logical_step():
    runner = object.__new__(NPUModelRunner)
    batch = NS(total_num_scheduled_tokens=1)
    calls = []
    for name in ("update_pp_decode_requests", "finish_requests", "free_states", "add_requests", "update_requests"):
        setattr(runner, name, lambda *args, step=name: calls.append(step))
    runner.block_tables = NS(apply_staged_writes=lambda: calls.append("apply"))
    runner.encoder_cache = None
    runner._update_request_states(batch)
    expected = [
        "update_pp_decode_requests",
        "finish_requests",
        "free_states",
        "add_requests",
        "update_requests",
        "apply",
    ]
    assert calls == expected

    runner._sawtooth_round = batch
    runner._sawtooth_active = False
    with pytest.raises(RuntimeError, match="Missing active virtual round"):
        runner._update_request_states(batch)
    runner._sawtooth_active = True
    runner._update_request_states(batch)
    with pytest.raises(RuntimeError, match="Missing active virtual round"):
        runner._update_request_states(NS(total_num_scheduled_tokens=1))
    assert calls == expected
    with pytest.raises(RuntimeError, match="Unexpected DP microbatch"):
        runner.prepare_inputs(batch, None, NS(num_ubatches=2), 0)
