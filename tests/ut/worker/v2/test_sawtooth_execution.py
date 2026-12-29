# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from collections import deque
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
import torch
from vllm.v1.layered_pp.pp_handler import KeyedPPHandler
from vllm.v1.layered_pp.protocol import SawtoothExecution, SawtoothRequestStep
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT

from vllm_ascend.host_submit_config import HostSubmitConfig
from vllm_ascend.worker.v2.sawtooth_execution import _admit, execute_empty, execute_round


@pytest.mark.parametrize("enabled", ["0", "1"])
def test_interleaved_prompt_chunks_restore_each_groups_own_positions(monkeypatch, enabled):
    runner = make_runner()
    runner.ascend_config.ascend_host_submit = HostSubmitConfig(batch_positions=enabled == "1")
    runner.pp_handler.allow_prefill_overlap = True
    runner.pp_handler.native.is_last_rank = True
    runner.pp_handler.native.main_stream = SimpleNamespace(
        record_event=lambda: SimpleNamespace(query=lambda: True),
        wait_event=Mock(),
    )
    runner.req_states.req_id_to_index = {"r": 0}
    runner.req_states.num_computed_tokens_np = np.zeros(1, dtype=np.int32)
    runner.req_states.num_computed_prefill_tokens = np.zeros(1, dtype=np.int32)
    runner.req_states.prefill_len = SimpleNamespace(np=np.array([16384]))
    runner.req_states.num_computed_tokens = SimpleNamespace(gpu=torch.zeros(1, dtype=torch.int32))
    runner.sawtooth_runtime.activate = lambda _: nullcontext()
    observed = []

    def forward(output, intermediate):
        observed.append(
            (
                output.sawtooth_execution.batch_id,
                output.sawtooth_execution.round_id,
                int(runner.req_states.num_computed_tokens_np[0]),
                int(runner.req_states.num_computed_tokens.gpu[0]),
            )
        )

    runner.execute_model = forward
    steps = [
        SawtoothRequestStep("r", 0, 0, 0, 10240, False),
        SawtoothRequestStep("r", 0, 1, 10240, 16384, True),
    ]
    for seq, (batch, group) in enumerate([(0, 0), (1, 0), (0, 1), (1, 1)]):
        step = steps[batch]
        output = make_output(scheduled={"r": step.token_end - step.token_start})
        output.sawtooth_request_steps = {"r": step}
        output.sawtooth_execution = SawtoothExecution(batch, group, 2, seq, batch, 1, "p")
        execute_round(runner, output, None)
        if group == 1:
            runner.pp_handler.complete_sample()
    assert observed == [
        (0, 0, 0, 0),
        (1, 0, 10240, 10240),
        (0, 1, 0, 0),
        (1, 1, 10240, 10240),
    ]


def make_runner():
    native = SimpleNamespace(queue=deque(), get_prev_sampled_outputs=Mock())
    runner = SimpleNamespace(
        ascend_config=SimpleNamespace(ascend_host_submit=HostSubmitConfig()),
        pp_handler=KeyedPPHandler(native),
        finish_requests=Mock(),
        free_states=Mock(),
        update_requests=Mock(),
        postprocess_sampled=Mock(),
        sampler=SimpleNamespace(apply_staged_writes=Mock()),
        block_tables=SimpleNamespace(apply_staged_writes=Mock()),
        req_states=SimpleNamespace(req_id_to_index={}, draft_tokens=object()),
        sawtooth_runtime=SimpleNamespace(stage_states=[Mock(), Mock()]),
    )

    def add_requests(output):
        for data in output.scheduled_new_reqs:
            runner.req_states.req_id_to_index[data.req_id] = 7
        # Upstream add_requests flushes static sampler parameters even when its
        # input list is empty. The admission guard must prevent this call.
        runner.sampler.apply_staged_writes()

    runner.add_requests = Mock(side_effect=add_requests)
    return runner


def make_output(*, scheduled=None, new=(), finished=(), preempted=()):
    return SimpleNamespace(
        num_scheduled_tokens=scheduled or {},
        scheduled_new_reqs=list(new),
        finished_req_ids=set(finished),
        preempted_req_ids=set(preempted),
    )


@pytest.mark.parametrize("kind", ["decode", "empty", "cleanup"])
def test_no_new_requests_preserves_updates_without_static_sampler_flush(kind):
    runner = make_runner()
    output = make_output(
        scheduled={"live": 1} if kind == "decode" else {},
        finished={"finished"} if kind == "cleanup" else (),
        preempted={"preempted"} if kind == "cleanup" else (),
    )
    if kind != "empty":
        needed = "live" if kind == "decode" else "finished"
        pending = SimpleNamespace(event=SimpleNamespace(query=lambda: True))
        runner.pp_handler.pending[3] = ((needed,), pending)
        runner.pp_handler.native.get_prev_sampled_outputs.return_value = {"sampled_tokens": object()}

    if kind == "decode":
        _admit(runner, output, 4)
    else:
        assert execute_empty(runner, output) is EMPTY_MODEL_RUNNER_OUTPUT

    runner.add_requests.assert_not_called()
    runner.sampler.apply_staged_writes.assert_not_called()
    runner.finish_requests.assert_called_once_with(output)
    runner.free_states.assert_called_once_with(output)
    runner.update_requests.assert_called_once_with(output)
    runner.block_tables.apply_staged_writes.assert_called_once_with()
    for state in runner.sawtooth_runtime.stage_states:
        state.add_request.assert_not_called()
        state.apply_staged_writes.assert_called_once_with()
        assert set(c.args[0] for c in state.remove_request.call_args_list) == (
            output.finished_req_ids | output.preempted_req_ids
        )
    if kind != "empty":
        runner.postprocess_sampled.assert_called_once_with(
            **runner.pp_handler.native.get_prev_sampled_outputs.return_value
        )
        assert not runner.pp_handler.pending


def test_new_request_flushes_sampler_and_stage_state_before_later_decode():
    runner = make_runner()
    data = SimpleNamespace(req_id="new")
    admission = make_output(scheduled={"new": 3}, new=[data])
    _admit(runner, admission, 0)

    runner.add_requests.assert_called_once_with(admission)
    runner.sampler.apply_staged_writes.assert_called_once_with()
    for state in runner.sawtooth_runtime.stage_states:
        state.add_request.assert_called_once_with(7, data)
        state.apply_staged_writes.assert_called_once_with()

    decode = make_output(scheduled={"new": 1})
    _admit(runner, decode, 1)
    # The subsequent logical step retains the admission's static parameters;
    # persistent request/block-table updates still happen on both steps.
    runner.add_requests.assert_called_once_with(admission)
    runner.sampler.apply_staged_writes.assert_called_once_with()
    assert runner.update_requests.call_args_list == [call(admission), call(decode)]
    assert runner.block_tables.apply_staged_writes.call_count == 2
    for state in runner.sawtooth_runtime.stage_states:
        assert state.apply_staged_writes.call_count == 2


@pytest.mark.parametrize("changed", [None, "position", "step", "count"])
def test_continuation_checks_immutable_input_version_before_forward(changed):
    runner = make_runner()
    step = SawtoothRequestStep("r", 0, 0, 3, 4, True)
    runner.req_states.req_id_to_index = {"r": 0}
    runner.req_states.num_computed_tokens_np = [4 if changed == "position" else 3]
    runner.pp_handler.current_steps = {"r": step}
    if changed == "step":
        runner.pp_handler.current_steps["r"] = SawtoothRequestStep("r", 0, 1, 4, 5, True)
    runner.sawtooth_runtime.activate = lambda _: nullcontext()
    runner.execute_model = Mock(return_value=None)
    output = make_output(scheduled={"r": 2 if changed == "count" else 1})
    output.sawtooth_request_steps = {"r": step}
    output.sawtooth_execution = SawtoothExecution(0, 1, 2, 1, 0, 1, "p")
    if changed is None:
        assert execute_round(runner, output, None) is None
        runner.execute_model.assert_called_once_with(output, None)
        assert runner.pp_handler.sample_steps == {"r": step}
    else:
        with pytest.raises(RuntimeError, match="input version"):
            execute_round(runner, output, None)
        runner.execute_model.assert_not_called()


@pytest.mark.parametrize("batched", [False, True])
def test_virtual_round_uses_its_own_lengths_instead_of_stale_sample_snapshot(batched):
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

    seq_lens = torch.zeros(2, dtype=torch.int32)
    runner = SimpleNamespace(
        ascend_config=SimpleNamespace(ascend_host_submit=HostSubmitConfig(batch_seq_lens=batched)),
        input_buffers=SimpleNamespace(seq_lens_cpu=seq_lens, seq_lens_np=seq_lens.numpy()),
        num_computed_tokens_event=Mock(),
    )
    output = SimpleNamespace(
        num_scheduled_tokens={"a": 8, "b": 1024},
        sawtooth_request_steps={
            "a": SawtoothRequestStep("a", 0, 1, 101, 109, True, 7),
            "b": SawtoothRequestStep("b", 1, 1, 1024, 2048, False),
        },
    )
    NPUModelRunner._update_seq_lens_cpu(runner, output, SimpleNamespace(req_ids=["b", "a"]))
    assert runner.input_buffers.seq_lens_cpu.tolist() == [2048, 109]
    runner.num_computed_tokens_event.synchronize.assert_not_called()


@pytest.mark.parametrize("local_tokens", [None, 2560, 1046])
def test_stage_payload_excludes_pcp_padding(local_tokens):
    from vllm.sequence import IntermediateTensors

    runner = make_runner()
    step = SawtoothRequestStep("r", 0, 0, 0, 10240, False)
    runner.req_states.req_id_to_index = {"r": 0}
    runner.req_states.num_computed_tokens_np = [0]
    runner.pp_handler.current_steps = {"r": step}
    runner.sawtooth_runtime.activate = lambda _: nullcontext()
    payload = torch.arange(10240).reshape(-1, 1)
    runner.execute_model = Mock(return_value=IntermediateTensors({"hidden_states": payload}))
    runner.pcp_manager = (
        None
        if local_tokens is None
        else SimpleNamespace(
            global_batch=SimpleNamespace(num_scheduled_tokens=np.array([10240]), is_prefilling_np=np.array([True])),
            get_num_tokens_for_dispatch=lambda *args: local_tokens,
        )
    )
    output = make_output(scheduled={"r": 10240})
    output.total_num_scheduled_tokens = 10240
    output.sawtooth_request_steps = {"r": step}
    output.sawtooth_execution = SawtoothExecution(0, 1, 2, 1, 0, 1, "p")
    result = execute_round(runner, output, None)
    expected = 10240 if local_tokens is None else local_tokens
    assert torch.equal(result["hidden_states"], payload[:expected])


@pytest.mark.parametrize("fail", [False, True])
def test_sas_cache_survives_interleaving_and_retires_on_last_round_or_failure(fail):
    runner = make_runner()
    runner.pp_handler.allow_prefill_overlap = True
    runner.req_states.req_id_to_index = {"r": 0}
    runner.req_states.num_computed_tokens_np = np.zeros(1, dtype=np.int32)
    runner.req_states.num_computed_prefill_tokens = np.zeros(1, dtype=np.int32)
    runner.req_states.prefill_len = SimpleNamespace(np=np.array([20480]))
    runner.req_states.num_computed_tokens = SimpleNamespace(gpu=torch.zeros(1, dtype=torch.int32))
    runner.model_state = SimpleNamespace()
    runner.sawtooth_runtime.activate = lambda _: nullcontext()
    runner.sawtooth_runtime.sas_metadata_caches = {}
    runner.sawtooth_runtime.plan = SimpleNamespace(
        config=SimpleNamespace(
            max_live_batches=2, enable_sas_metadata_reuse=True, enable_decode_sas_metadata_reuse=True
        )
    )
    observed = []

    def forward(output, intermediate):
        observed.append(runner.model_state.sawtooth_sas_cache)
        if fail and len(observed) == 3:
            raise RuntimeError("forward failed")

    runner.execute_model = forward
    steps = [SawtoothRequestStep("r", 0, i, i * 10240, (i + 1) * 10240, False) for i in range(2)]
    for seq, (batch, group) in enumerate([(0, 0), (1, 0), (0, 1), (1, 1)]):
        output = make_output(scheduled={"r": 10240})
        output.sawtooth_request_steps = {"r": steps[batch]}
        output.sawtooth_execution = SawtoothExecution(batch, group, 2, seq, batch, 1, "p")
        if fail and seq == 2:
            with pytest.raises(RuntimeError, match="forward failed"):
                execute_round(runner, output, None)
            break
        execute_round(runner, output, None)
    assert observed[0] is not None
    assert observed[0] is observed[2]
    assert observed[0] is not observed[1]
    assert not runner.sawtooth_runtime.sas_metadata_caches
    assert runner.model_state.sawtooth_sas_cache is None


@pytest.mark.parametrize(
    "rows,values",
    [
        ([], []),
        ([3], [10240]),
        ([3, 0, 5], [10240, 131072, 7]),
    ],
)
def test_batched_positions_preserve_unselected_rows_and_row_order(rows, values):
    from vllm_ascend.worker.v2.sawtooth_execution import _write_positions

    target = torch.arange(8, dtype=torch.int32)
    expected = target.clone()
    for row, value in zip(rows, values):
        expected[row] = value
    _write_positions(target, rows, values)
    assert torch.equal(target, expected)


def test_batched_positions_restore_older_chunk_then_reused_slot():
    from vllm_ascend.worker.v2.sawtooth_execution import _write_positions

    target = torch.zeros(4, dtype=torch.int32)
    for rows, values in [
        ([0, 2], [0, 100]),
        ([0, 2], [10240, 200]),
        ([0, 2], [0, 100]),
        ([2, 1], [0, 131072]),
    ]:
        _write_positions(target, rows, values)
        assert target[rows].tolist() == values
    assert target.tolist() == [0, 131072, 0, 0]


@pytest.mark.parametrize("enabled", ["0", "1"])
def test_multi_request_round_restores_positions_before_forward(monkeypatch, enabled):
    runner = make_runner()
    runner.ascend_config.ascend_host_submit = HostSubmitConfig(batch_positions=enabled == "1")
    runner.pp_handler.allow_prefill_overlap = True
    runner.req_states.req_id_to_index = {"a": 2, "b": 0}
    runner.req_states.num_computed_tokens_np = np.zeros(4, dtype=np.int32)
    runner.req_states.num_computed_prefill_tokens = np.zeros(4, dtype=np.int32)
    runner.req_states.prefill_len = SimpleNamespace(np=np.array([64, 0, 16384, 0]))
    runner.req_states.num_computed_tokens = SimpleNamespace(gpu=torch.zeros(4, dtype=torch.int32))
    runner.sawtooth_runtime.activate = lambda _: nullcontext()
    output = make_output(scheduled={"a": 8, "b": 1})
    output.sawtooth_request_steps = {
        "a": SawtoothRequestStep("a", 0, 0, 10240, 10248, False),
        "b": SawtoothRequestStep("b", 0, 0, 100, 101, True),
    }
    output.sawtooth_execution = SawtoothExecution(0, 0, 2, 0, 0, 1, "p")
    observed = []
    runner.execute_model = lambda *args: observed.append(runner.req_states.num_computed_tokens.gpu.tolist())
    execute_round(runner, output, None)
    assert observed == [[100, 0, 10240, 0]]
    assert runner.req_states.num_computed_prefill_tokens.tolist() == [64, 0, 10240, 0]
