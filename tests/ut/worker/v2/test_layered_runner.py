# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Logical admission and graph dispatch at the native v2 runner boundary."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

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


def test_split_requires_exact_graph(monkeypatch):
    from vllm_ascend.worker.v2 import sawtooth_graph as graph

    manager = object.__new__(graph.SawtoothAclGraphManager)
    manager.graph_scope = object()
    manager.split_graph_size = 4
    exact = NS(cg_mode=graph.CUDAGraphMode.FULL, num_reqs=4, num_tokens=4)
    dispatch = Mock(return_value=exact)
    monkeypatch.setattr(graph.ModelAclGraphManager, "dispatch", dispatch)
    assert manager.dispatch(3, 3, 1, 0) is exact
    dispatch.assert_called_once_with(4, 4, 1, 0)
    for field, value in (("cg_mode", graph.CUDAGraphMode.NONE), ("num_reqs", 8), ("num_tokens", 8)):
        dispatch.return_value = NS(**(vars(exact) | {field: value}))
        with pytest.raises(RuntimeError, match="exact captured graph"):
            manager.dispatch(3, 3, 1, 0)


def test_split_rejects_prefill(monkeypatch):
    runner = object.__new__(NPUModelRunner)
    runner.pcp_manager = None
    runner._target_uses_flashmla = False
    runner.vllm_config = NS()
    monkeypatch.setattr(GPUModelRunner, "gather_batch_req_state", lambda *a: (NS(has_prefill=True), 1))
    with pytest.raises(RuntimeError, match="Invalid padded decode split"):
        runner.gather_batch_req_state(NS(sawtooth_decode_graph_size=4), False)


def test_reuse_only_current_round_order(monkeypatch):
    from vllm.v1.layered_pp.input_plan import build_cpu_input_plan

    runner = object.__new__(NPUModelRunner)
    runner.decode_query_len = 1
    batch = NS(num_scheduled_tokens={"p": 3, "d": 1}, total_num_scheduled_tokens=4, scheduled_spec_decode_tokens={})
    batch.sawtooth_cpu_input_plan = build_cpu_input_plan(batch)
    assert runner._get_batch_req_ids(batch) == ["d", "p"]
    runner._sawtooth_round = batch
    monkeypatch.setattr(GPUModelRunner, "_get_batch_req_ids", Mock(side_effect=AssertionError("redundant sort")))
    assert runner._get_batch_req_ids(batch) == ["d", "p"]
    batch.num_scheduled_tokens["d"] = 2
    with pytest.raises(RuntimeError, match="Stale CPU input plan"):
        runner._get_batch_req_ids(batch)
