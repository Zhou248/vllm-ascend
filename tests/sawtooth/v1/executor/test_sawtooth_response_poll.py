# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-reader readiness preserves bytes and FIFO until complete responses exist."""

from collections import deque

import pytest
from vllm.v1.executor.multiproc_executor import FutureWrapper


def test_poll_drains_ready_fifo_only_through_target():
    pending = deque()
    ready = [False, False, True]
    calls = []

    futures = [
        FutureWrapper(pending, lambda i=i: calls.append(i) or i, response_ready=lambda i=i: ready[i]) for i in range(3)
    ]
    assert not futures[1].poll()
    assert not calls and len(pending) == 3
    ready[0] = True
    assert not futures[1].poll()
    assert calls == [0] and len(pending) == 2
    ready[1] = True
    assert futures[1].poll()
    assert calls == [0, 1] and len(pending) == 1
    assert futures[1].result() == 1
    assert futures[1].poll()
    assert not futures[2].done()
    assert futures[2].result() == 2
    assert calls == [0, 1, 2] and not pending


def test_poll_preserves_failed_future_and_legacy_blocking_result():
    pending = deque()
    error = RuntimeError("worker failure")

    def fail():
        raise error

    first = FutureWrapper(pending, fail)
    second = FutureWrapper(pending, lambda: 2, response_ready=lambda: False)
    assert first.poll()
    with pytest.raises(RuntimeError) as caught:
        first.result()
    assert caught.value is error
    assert not second.poll()
    assert second.result() == 2


def polling_executor():
    from .test_sawtooth_all_rank_rpc import executor_fixture

    executor, reads = executor_fixture()
    for mq in executor.response_mqs:
        mq.readable = lambda mq=mq: bool(mq.items)
    return executor, reads


def test_partial_ranks_are_saved_and_not_read_twice():
    from vllm.v1.executor.multiproc_executor import WorkerProc

    from .test_sawtooth_all_rank_rpc import acknowledgements, output

    executor, reads = polling_executor()
    scheduled = output()
    future = executor.execute_model(scheduled, non_block=True)
    acks = acknowledgements(scheduled.sawtooth_execution)
    executor.response_mqs[0].enqueue((1, WorkerProc.ResponseStatus.SUCCESS, acks[0]))
    assert not future.poll()
    assert reads == [0]
    assert not future.poll()
    assert reads == [0]
    for rank in range(1, 8):
        executor.response_mqs[rank].enqueue((1, WorkerProc.ResponseStatus.SUCCESS, acks[rank]))
    assert future.poll()
    assert future.result() == acks[4]
    assert reads == list(range(8))


def test_partial_poll_then_blocking_result_and_next_rpc():
    from vllm.v1.executor.multiproc_executor import WorkerProc

    from .test_sawtooth_all_rank_rpc import acknowledgements, output

    executor, reads = polling_executor()
    scheduled = output()
    first = executor.execute_model(scheduled, non_block=True)
    second = executor.collective_rpc("check_health", non_block=True)
    acks = acknowledgements(scheduled.sawtooth_execution)
    executor.response_mqs[0].enqueue((1, WorkerProc.ResponseStatus.SUCCESS, acks[0]))
    assert not first.poll()
    for rank in range(8):
        if rank:
            executor.response_mqs[rank].enqueue((1, WorkerProc.ResponseStatus.SUCCESS, acks[rank]))
        executor.response_mqs[rank].enqueue((2, WorkerProc.ResponseStatus.SUCCESS, rank))
    assert first.result() == acks[4]
    assert reads == list(range(8))
    assert second.result() == list(range(8))
    assert reads == list(range(8)) * 2


@pytest.mark.parametrize("method", ["execute_model", "check_health"])
def test_rank_failure_does_not_wait_for_absent_peer_or_read_next_rpc(method):
    from vllm.v1.executor.multiproc_executor import WorkerProc

    from .test_sawtooth_all_rank_rpc import output

    executor, reads = polling_executor()
    first = executor.collective_rpc(method, args=(output(),) if method == "execute_model" else (), non_block=True)
    terminal = executor.sample_tokens(None, non_block=True)
    executor.response_mqs[0].enqueue((1, WorkerProc.ResponseStatus.FAILURE, "rank failed"))
    with pytest.raises(RuntimeError, match="rank failed"):
        terminal.poll()
    assert first.done()
    assert reads == [0]
    with pytest.raises(RuntimeError, match="rank failed"):
        terminal.result()
    assert reads == [0]


def test_target_deadline_expires_behind_old_no_deadline_control():
    executor, reads = polling_executor()
    old = executor.collective_rpc("check_health", non_block=True)
    terminal = executor.collective_rpc("sample_tokens", args=(None,), timeout=0, unique_reply_rank=4, non_block=True)
    with pytest.raises(TimeoutError):
        terminal.poll()
    assert not reads
    with pytest.raises(TimeoutError):
        old.result()
    assert executor.is_failed and not reads
