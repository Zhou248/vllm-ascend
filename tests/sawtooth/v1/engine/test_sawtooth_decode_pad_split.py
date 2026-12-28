import pytest
from vllm.v1.core.sched.output import CachedRequestData

from vllm_ascend.sawtooth.decode_split import split_decode_output
from vllm_ascend.sawtooth.scheduling import SawtoothSchedulerOutput as SchedulerOutput

pytestmark = pytest.mark.cpu_test
SIZES = [1, 2, 4, 8, 16, 32, 64]


def make_output(n):
    ids = [f"r{i}" for i in range(n)]
    out = SchedulerOutput.make_empty()
    out.num_scheduled_tokens = dict.fromkeys(ids, 1)
    out.total_num_scheduled_tokens = n
    out.sawtooth_has_decode = True
    out.sawtooth_request_steps = dict.fromkeys(ids, object())
    out.sawtooth_token_ends = dict.fromkeys(ids, 101)
    out.scheduled_cached_reqs = CachedRequestData(
        req_ids=ids,
        new_token_ids=[[i] for i in range(n)],
        new_block_ids=[([i],) for i in range(n)],
        num_computed_tokens=[100] * n,
        num_output_tokens=[4] * n,
    )
    out.finished_req_ids = {"old"}
    out.new_block_ids_to_zero = [10, 20]
    return out


@pytest.mark.parametrize("n,padded", [(2, 2), (3, 4), (8, 8), (13, 16), (16, 16), (31, 32), (61, 64), (64, 64)])
def test_pad_whole_batch_then_split_keeps_request_and_kv_mapping(n, padded):
    original = make_output(n)
    a, b = split_decode_output(original, SIZES)
    half = padded // 2
    assert a.sawtooth_decode_graph_size == b.sawtooth_decode_graph_size == half
    assert len(a.num_scheduled_tokens) == half
    assert len(b.num_scheduled_tokens) == n - half
    assert set(a.num_scheduled_tokens).isdisjoint(b.num_scheduled_tokens)
    assert list(a.num_scheduled_tokens) + list(b.num_scheduled_tokens) == list(original.num_scheduled_tokens)
    for child in (a, b):
        assert child.total_num_scheduled_tokens == len(child.num_scheduled_tokens)
        assert set(child.sawtooth_request_steps) == set(child.num_scheduled_tokens)
        for rid, blocks, tokens in zip(
            child.scheduled_cached_reqs.req_ids,
            child.scheduled_cached_reqs.new_block_ids,
            child.scheduled_cached_reqs.new_token_ids,
        ):
            i = int(rid[1:])
            assert blocks == ([i],) and tokens == [i]
    assert a.finished_req_ids == {"old"} and not b.finished_req_ids
    assert a.new_block_ids_to_zero == [10, 20] and b.new_block_ids_to_zero is None
    assert original.total_num_scheduled_tokens == n
    assert len(original.scheduled_cached_reqs.req_ids) == n


@pytest.mark.parametrize(
    "field,value",
    [
        ("has_structured_output_requests", True),
        ("scheduled_spec_decode_tokens", {"r0": [1]}),
        ("scheduled_encoder_inputs", {"r0": [0]}),
        ("kv_connector_metadata", object()),
        ("encoder_input_updates", object()),
        ("sawtooth_has_decode", False),
    ],
)
def test_unsupported_batches_remain_unsplit(field, value):
    out = make_output(8)
    setattr(out, field, value)
    assert split_decode_output(out, SIZES) is None


def test_no_half_graph_and_single_request_remain_unsplit():
    assert split_decode_output(make_output(1), SIZES) is None
    assert split_decode_output(make_output(13), [1, 16, 32]) is None


def test_one_token_prompt_tail_is_not_true_decode():
    out = make_output(8)
    out.scheduled_cached_reqs.num_output_tokens[0] = 0
    assert split_decode_output(out, SIZES) is None


@pytest.mark.parametrize("cpu_prepare", [False, True])
def test_engine_interleaves_two_children_without_rescheduling_or_early_release(cpu_prepare):
    from concurrent.futures import Future
    from types import SimpleNamespace

    from ..engine.test_sawtooth_engine import make_round_slot_engine

    engine, scheduler, executor = make_round_slot_engine(count=0)
    engine.decode_split_enabled = True
    engine.pd_cpu_prepare = cpu_prepare
    engine.decode_capture_sizes = SIZES
    output = make_output(13)
    scheduler.running = [
        SimpleNamespace(request_id=rid, num_in_flight_tokens=0, is_finished=lambda: False)
        for rid in output.num_scheduled_tokens
    ]

    def schedule(throttle):
        scheduler.schedule_calls += 1
        assert scheduler.schedule_calls == 1
        for request in scheduler.running:
            request.num_in_flight_tokens = 1
        return output

    scheduler.schedule = schedule

    def update(scheduled, result):
        ids = set(scheduled.num_scheduled_tokens)
        assert not ids.intersection(scheduler.updates)
        scheduler.updates.extend(ids)
        scheduler.running[:] = [r for r in scheduler.running if r.request_id not in ids]
        return {0: list(ids)}

    scheduler.update_from_output = update

    def sample(grammar, non_block):
        f = Future()
        f.set_result(object())
        executor.samples.append(executor.commands[-1].sawtooth_execution.batch_id)
        return f

    executor.sample_tokens = sample
    for _ in range(3):
        engine.step()
    assert [(o.sawtooth_execution.batch_id, o.sawtooth_execution.round_id) for o in executor.commands] == [
        (0, 0),
        (1, 0),
        (0, 1),
    ]
    assert scheduler.schedule_calls == 1
    assert not scheduler.updates
    for _ in range(20):
        for future in executor.round_futures:
            future.ready = True
        if not engine and not scheduler.has_requests():
            break
        engine.step()
    assert not engine
    assert len(engine.slots) == 3
    assert scheduler.schedule_calls == 1
    assert set(scheduler.updates) == set(output.num_scheduled_tokens)
    assert len(scheduler.updates) == 13
    assert executor.samples == [0, 1]
    assert [(o.sawtooth_execution.batch_id, o.sawtooth_execution.round_id) for o in executor.commands] == [
        (0, 0),
        (1, 0),
        (0, 1),
        (1, 1),
    ]

    for command in executor.commands:
        plan = command.sawtooth_cpu_input_plan
        if cpu_prepare:
            assert set(plan[0]) == set(command.num_scheduled_tokens)
            assert plan[2][-1] == command.total_num_scheduled_tokens
        else:
            assert plan is None
