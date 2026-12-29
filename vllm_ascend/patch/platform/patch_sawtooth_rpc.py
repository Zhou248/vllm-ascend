# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Use main's RPC ids, async output pump and FIFO. Check every rank before retirement."""

from functools import wraps
from time import monotonic

from vllm.v1.executor import multiproc_executor as mp
from vllm.v1.executor.multiproc_executor import MultiprocExecutor, WorkerProc
from vllm.v1.layered_pp.config import SawtoothConfig, is_sawtooth_enabled
from vllm.v1.layered_pp.rpc import validate_rpc_result

_rpc = MultiprocExecutor.collective_rpc


@wraps(_rpc)
def collective_rpc(
    self,
    method,
    timeout=None,
    args=(),
    kwargs=None,
    non_block=False,
    unique_reply_rank=None,
    kv_output_aggregator=None,
    ec_output_aggregator=None,
):
    failure = getattr(self, "_sawtooth_failure", None)
    if failure is not None:
        raise failure
    options = SawtoothConfig.from_vllm_config(self.vllm_config)
    if not options.enabled:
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
    is_round = method in ("execute_model", "sample_tokens")
    if is_round and (kv_output_aggregator is not None or ec_output_aggregator is not None):
        raise ValueError("Layered PP does not support KV/EC connector aggregation")
    if not hasattr(self, "_sawtooth_round_slots"):
        self._sawtooth_round_slots = options.enable_round_slot_scheduling
    # unique_reply_rank=None asks upstream to collect the full command. Install
    # validation before publishing the future or consuming the synchronous result.
    deadline = None if timeout is None else monotonic() + timeout
    future = _rpc(
        self,
        method,
        timeout,
        args,
        kwargs,
        True,
        None if is_round else unique_reply_rank,
        kv_output_aggregator,
        ec_output_aggregator,
    )
    aggregate = future.aggregate

    def fail_pending(completed):
        if completed.cancelled() or completed.exception() is None:
            return
        # A missing or stale rank invalidates every later slot generation.
        self._sawtooth_failure = exc = completed.exception()
        self.is_failed = True
        while self.futures_queue:
            pending = self.futures_queue.pop()
            if not pending.done():
                pending.set_exception(exc)

    if is_round:
        future.aggregate = lambda replies: validate_rpc_result(
            self, method, args, aggregate(replies), unique_reply_rank
        )
    future.add_done_callback(fail_pending)
    future.can_poll = future.response_ready is not None
    native_poll = future.poll

    def poll():
        if deadline is not None and not future.done() and monotonic() >= deadline:
            future.set_exception(TimeoutError(f"Layered PP {method} response timed out"))
        ready = native_poll()
        if ready and future.exception() is not None:
            raise future.exception()
        return ready

    future.poll = poll
    return future if non_block else future.result()


_worker_init = WorkerProc._init_message_queues
_handle = WorkerProc.handle_output


def _use_async_output(vllm_config) -> bool:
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


@wraps(_handle)
def handle_output(self, output, call_id=0):
    if not self.use_async_scheduling and getattr(self, "use_async_output", False):
        self.async_output_queue.put((call_id, output))
    else:
        _handle(self, output, call_id)


MultiprocExecutor.collective_rpc = collective_rpc
WorkerProc._init_message_queues = _init_worker
WorkerProc.handle_output = handle_output
