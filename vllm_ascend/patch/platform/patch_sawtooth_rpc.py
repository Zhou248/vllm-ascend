# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Poll all physical ranks without blocking virtual round submission."""

from __future__ import annotations

from functools import wraps
from typing import TYPE_CHECKING

from vllm.distributed.device_communicators import shm_broadcast
from vllm.distributed.device_communicators.shm_broadcast import memory_fence
from vllm.v1.executor import multiproc_executor as mp
from vllm.v1.executor.multiproc_executor import (
    AsyncModelRunnerOutput,
    ExceptionWithKVConnectorOutput,
    MultiprocExecutor,
    WorkerProc,
    cloudpickle,
    get_watch_dog,
    logger,
    pickle,
    time,
    traceback,
)

from vllm_ascend.sawtooth.config import SawtoothConfig, is_sawtooth_enabled
from vllm_ascend.sawtooth.rpc import FutureWrapper, validate_rpc_result
from vllm_ascend.sawtooth.trace import TracedOutput, command_context, get_sawtooth_trace

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence, Sized
    from typing import Any

    from vllm.v1.executor.multiproc_executor import ECOutputAggregator, KVOutputAggregator, MessageQueue, VllmConfig

_init = MultiprocExecutor._init_executor
_worker_init = WorkerProc._init_message_queues
_rpc = MultiprocExecutor.collective_rpc
_handle = WorkerProc.handle_output
_enqueue = WorkerProc.enqueue_output
_execute = WorkerProc._execute_worker_rpc


@wraps(_init)
def _init_executor(self):
    self._sawtooth_enabled = is_sawtooth_enabled(self.vllm_config)
    self._sawtooth_round_slots = (
        self._sawtooth_enabled and SawtoothConfig.from_vllm_config(self.vllm_config).enable_round_slot_scheduling
    )
    self._sawtooth_failure = None
    return _init(self)


def _use_async_output(vllm_config: VllmConfig) -> bool:
    return vllm_config.scheduler_config.async_scheduling or is_sawtooth_enabled(vllm_config)


@wraps(_worker_init)
def _init_worker(self, input_shm_handle, vllm_config):
    # General plugins may load during WorkerProc.__init__ in spawned workers.
    _worker_init(self, input_shm_handle, vllm_config)
    self.use_async_output = _use_async_output(vllm_config)
    # Stock async scheduling already owns one output pump. Synchronous
    # virtual rounds also need a pump to avoid response-ring backpressure.
    if self.use_async_output and not self.use_async_scheduling:
        self.async_output_queue = mp.queue.Queue()
        self.async_output_copy_thread = mp.Thread(
            target=self.async_output_busy_loop, daemon=True, name="WorkerAsyncOutputCopy"
        )
        self.async_output_copy_thread.start()


def is_ready(self) -> bool:
    """Probe one complete message without consuming it (single reader).

    A published overflow marker can precede the socket payload. Keep its
    read flag unset until that entire multipart message is also available.
    """
    if self.shutting_down:
        raise RuntimeError("cancelled")
    if self._is_local_reader:
        with self.buffer.get_metadata(self.current_idx) as metadata:
            memory_fence()
            if not metadata[0] or metadata[self.local_reader_rank + 1]:
                return False
            memory_fence()
            with self.buffer.get_data(self.current_idx) as buf:
                overflow = buf[0] == 1
        return not overflow or bool(self.local_socket.poll(timeout=0))
    if self._is_remote_reader:
        return bool(self.remote_socket.poll(timeout=0))
    raise RuntimeError("Only readers can probe readiness")


def collective_rpc(  # type: ignore[override]
    self,
    method: str | Callable,
    timeout: float | None = None,
    args: tuple = (),
    kwargs: dict | None = None,
    non_block: bool = False,
    unique_reply_rank: int | None = None,
    kv_output_aggregator: KVOutputAggregator | None = None,
    ec_output_aggregator: ECOutputAggregator | None = None,
) -> Any:
    """Returns single result if unique_reply_rank and/or an output
    aggregator is provided, otherwise list."""
    if not getattr(self, "_sawtooth_enabled", False):
        return _rpc(
            self,
            method,
            timeout,
            args,
            kwargs,
            non_block,
            unique_reply_rank,
            kv_output_aggregator,
            ec_output_aggregator,
        )
    if failure := getattr(self, "_sawtooth_failure", None):
        raise failure
    assert self.rpc_broadcast_mq is not None, "collective_rpc should not be called on follower node"
    if self.is_failed:
        raise RuntimeError("Executor failed.")

    deadline = None if timeout is None else time.monotonic() + timeout
    kwargs = kwargs or {}

    aggregators = [a for a in (kv_output_aggregator, ec_output_aggregator) if a]
    sawtooth_all_rank = method in ("execute_model", "sample_tokens")
    aggregate: Callable[[Any], Any]
    if sawtooth_all_rank:
        if aggregators:
            raise ValueError("Sawtooth does not support KV/EC connector aggregation")
        # All workers must report host submission/async-output errors.
        # Waiting remains deferred to FutureWrapper.result(), never dispatch.
        output_rank = None
        aggregate = lambda x: x
    elif aggregators:
        output_rank = None

        def _aggregate(outputs: Any) -> Any:
            # Each aggregator merges its own connector's output onto
            # outputs[output_rank] in place and returns it, so chaining is safe.
            rank = unique_reply_rank or 0
            result = outputs[rank]
            for a in aggregators:
                result = a.aggregate(outputs, output_rank=rank)
            return result

        aggregate = _aggregate
    else:
        output_rank = unique_reply_rank
        aggregate = lambda x: x

    if isinstance(method, str):
        send_method = method
    else:
        send_method = cloudpickle.dumps(method, protocol=pickle.HIGHEST_PROTOCOL)
    self.rpc_broadcast_mq.enqueue((send_method, args, kwargs, output_rank))

    response_mqs: Sequence[MessageQueue] = self.response_mqs
    if output_rank is not None:
        response_mqs = (response_mqs[output_rank],)

    responses = []

    def poison(error):
        self._sawtooth_failure = error
        self.is_failed = True

    def check_poll():
        try:
            if failure := getattr(self, "_sawtooth_failure", None):
                raise failure
            if self.is_failed or getattr(self, "shutting_down", False):
                raise RuntimeError("Executor failed or is shutting down.")
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(f"RPC call to {method} timed out.")
        except Exception as error:
            poison(error)
            raise

    def collect_response(non_blocking=False):
        for rank in range(len(responses), len(response_mqs)):
            mq = response_mqs[rank]
            if non_blocking and not mq.is_ready():
                return False, None
            dequeue_timeout = None if deadline is None else max(0.0, deadline - time.monotonic())
            try:
                status, result = mq.dequeue(timeout=dequeue_timeout)
            except TimeoutError as e:
                raise TimeoutError(f"RPC call to {method} timed out.") from e

            if status != WorkerProc.ResponseStatus.SUCCESS:
                if sawtooth_all_rank:
                    raise RuntimeError(f"Sawtooth {method} rank {rank} failed: {result}")
                raise RuntimeError(
                    f"Worker failed with error '{result}', please check the stack trace above for the root cause"
                )
            responses.append(result)

        values = responses[0] if output_rank is not None else responses
        if sawtooth_all_rank:
            values = self._sawtooth_rpc_result(method, args, responses, unique_reply_rank)
        return True, values

    def get_response(non_blocking=False):
        try:
            if failure := getattr(self, "_sawtooth_failure", None):
                raise failure
            if non_blocking:
                check_poll()
            result = collect_response(non_blocking)
            return result if non_blocking else result[1]
        except Exception as error:
            poison(error)
            raise

    def wait_for_response(pending: Sized, deadline: float) -> None:
        for mq in response_mqs:
            if not mq.readable():
                mq.spin_until_readable(pending, deadline)
                return

    future = FutureWrapper(
        self.futures_queue,
        get_response=get_response,
        aggregate=aggregate,
        response_ready=lambda: all(mq.readable() for mq in response_mqs),
        wait_for_response=wait_for_response,
        poll_response=(lambda: get_response(True)),
        poll_check=check_poll,
    )

    return future if non_block else future.result()


def enqueue_output(self, output: Any):
    """Prepares output from the worker and enqueues it to the
    worker_response_mq. If the output is an Exception, it is
    converted to a FAILURE response.
    """
    if not isinstance(output, TracedOutput):
        return _enqueue(self, output)
    trace = get_sawtooth_trace()
    context, output = output.context, output.output
    with trace.optional_span("worker.enqueue_output", context):
        self._enqueue_output(output, trace, context)


def _enqueue_output(self, output, trace, context):
    if isinstance(output, AsyncModelRunnerOutput):
        try:
            with trace.optional_span("worker.get_output", context):
                output = output.get_output()
        except Exception as e:
            logger.exception("Error getting async model runner output")
            kv_connector_output = output.get_kv_connector_output()
            if kv_connector_output is not None and not kv_connector_output.is_empty():
                output = ExceptionWithKVConnectorOutput(str(e), kv_connector_output)
            else:
                output = e

    if isinstance(output, ExceptionWithKVConnectorOutput):
        result: tuple[WorkerProc.ResponseStatus, Any] = (
            WorkerProc.ResponseStatus.FAILURE_WITH_KV_OUTPUT,
            output.kv_connector_output,
        )
    elif isinstance(output, Exception):
        result = (WorkerProc.ResponseStatus.FAILURE, str(output))
    else:
        result = (WorkerProc.ResponseStatus.SUCCESS, output)
    if (response_mq := self.worker_response_mq) is not None:
        with trace.optional_span("worker.response_enqueue", context):
            response_mq.enqueue(result)


def handle_output(self, output: Any, trace_context=None):
    """Queue output when async scheduling or sawtooth requires it.

    This only controls the host response pump, not model scheduling.
    Otherwise output is enqueued directly to worker_response_mq.
    """
    if (
        trace_context is None
        and getattr(self, "use_async_output", self.use_async_scheduling) == self.use_async_scheduling
    ):
        return _handle(self, output)
    trace = get_sawtooth_trace()
    if trace_context is not None:
        context = dict(trace_context, output_id=id(output), output_type=type(output).__name__)
        output = TracedOutput(output, context)
    else:
        context = None
    with trace.optional_span("worker.handle_output", context):
        if getattr(self, "use_async_output", self.use_async_scheduling):
            self.async_output_queue.put(output)
        else:
            self.enqueue_output(output)


def _execute_worker_rpc(self, rpc_request: tuple[str | bytes, tuple[Any, ...], dict[str, Any], int | None]) -> None:
    """Execute one RPC in a separate frame from the dequeue loop."""
    method, args, kwargs, output_rank = rpc_request
    trace = get_sawtooth_trace()
    if not trace.enabled or method not in ("execute_model", "sample_tokens"):
        return _execute(self, rpc_request)
    if method == "execute_model":
        self._sawtooth_trace_command = command_context(args[0] if args else None)
    trace_context = dict(
        getattr(self, "_sawtooth_trace_command", {}), rpc_method=method, rank=self.rank, rpc_id=trace.next_id()
    )
    try:
        func = getattr(self.worker, method)
        watchdog = get_watch_dog()
        watchdog.feed()
        with trace.optional_span("worker.rpc", trace_context):
            output = func(*args, **kwargs)
        # Feed again: the RPC itself may run close to the watchdog
        # timeout, so the pre-call feed can go stale while the result
        # is serialized/enqueued in handle_output().
        watchdog.feed()

        if output_rank is None or self.rank == output_rank:
            self.handle_output(output, trace_context)
    except Exception as e:
        # Notes have been introduced in python 3.11
        if hasattr(e, "add_note"):
            e.add_note(traceback.format_exc())
        logger.exception("WorkerProc hit an exception.")
        # enqueue_output converts the exception to a FAILURE response
        # containing its string representation before transport.
        if output_rank is None or self.rank == output_rank:
            self.handle_output(e, trace_context)


MultiprocExecutor._init_executor = _init_executor
MultiprocExecutor.collective_rpc = collective_rpc
MultiprocExecutor._sawtooth_rpc_result = validate_rpc_result
mp._use_async_output = _use_async_output
WorkerProc._init_message_queues = _init_worker
WorkerProc.enqueue_output = enqueue_output
WorkerProc._enqueue_output = _enqueue_output
WorkerProc.handle_output = handle_output
WorkerProc._execute_worker_rpc = _execute_worker_rpc
shm_broadcast.MessageQueue.is_ready = is_ready
