# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bind the virtual scheduler to vLLM main while retaining native scheduling when disabled."""

from __future__ import annotations

from functools import wraps

from vllm.v1.core.sched.async_scheduler import AsyncScheduler

# BalanceScheduler replaces the public name. Its original base is shared by
# both early and late imports of AsyncScheduler in spawned engine processes.
from vllm_ascend.patch.platform.patch_balance_schedule import Scheduler
from vllm_ascend.sawtooth import scheduling
from vllm_ascend.sawtooth.scheduler.admission import SawtoothAdmission

_init = Scheduler.__init__
_preempt = Scheduler._preempt_request
_update = Scheduler._update_after_schedule
_async_update = AsyncScheduler._update_after_schedule
_session = Scheduler._update_request_as_session
_free = Scheduler._free_request
_release = Scheduler._free_blocks
_reset = Scheduler.reset_prefix_cache
_result = Scheduler.update_from_output


@wraps(_init)
def _init_scheduler(self, vllm_config, *args, **kwargs):
    self._init_sawtooth(vllm_config)
    _init(self, vllm_config, *args, **kwargs)
    self._init_sawtooth_graphs(vllm_config, vllm_config.speculative_config)


@wraps(_preempt)
def _preempt_request(self, request, *args, **kwargs):
    if self.sawtooth_enabled:
        if request.num_in_flight_tokens:
            raise RuntimeError("Cannot preempt a live virtual pipeline step")
        self.sawtooth_request_ledger.forget(request.request_id)
    return _preempt(self, request, *args, **kwargs)


@wraps(_update)
def _update_after_schedule(self, scheduler_output):
    if not self.sawtooth_enabled:
        return _update(self, scheduler_output)
    tokens = scheduler_output.num_scheduled_tokens
    self._record_sawtooth_admission(scheduler_output, tokens)
    _update(self, scheduler_output)
    scheduler_output.sawtooth_token_ends = {rid: self.requests[rid].num_computed_tokens for rid in tokens}


@wraps(_async_update)
def _async_after_schedule(self, scheduler_output):
    _async_update(self, scheduler_output)
    if self.sawtooth_enabled and not self.sawtooth_native_decode_stagger:
        for rid in scheduler_output.num_scheduled_tokens:
            request = self.requests[rid]
            if not request.is_prefill_chunk:
                request.next_decode_eligible_step = self.current_step


@wraps(_session)
def _update_session(self, session, update):
    if self.sawtooth_enabled:
        self.sawtooth_request_ledger.forget(session.request_id)
    return _session(self, session, update)


@wraps(_free)
def _free_request(self, request, delay_free_blocks=False):
    if self.sawtooth_enabled:
        assert request.is_finished()
        if request.num_in_flight_tokens:
            self._sawtooth_retiring.add(request.request_id)
            return None, None
        self._sawtooth_retiring.discard(request.request_id)
    return _free(self, request, delay_free_blocks)


@wraps(_release)
def _free_blocks(self, request):
    _release(self, request)
    if self.sawtooth_enabled:
        self.sawtooth_request_ledger.forget(request.request_id)
        self._sawtooth_prefill_lens.pop(request.request_id, None)
        if not self.requests:
            self._sawtooth_prefill_batches = 0
            self._sawtooth_pair_next_budget = None


@wraps(_reset)
def _reset_cache(self, *args, **kwargs):
    if self.sawtooth_enabled and any(r.num_in_flight_tokens for r in self.requests.values()):
        return False
    return _reset(self, *args, **kwargs)


class _SettledKV:
    """Delegate every operation except a second publication by the native loop."""

    def __init__(self, manager, ledger):
        self.manager = manager
        self.ledger = ledger

    def __getattr__(self, name):
        return getattr(self.manager, name)

    def cache_blocks(self, request, num_computed_tokens):
        # This call is after sampling, when request.num_tokens may already
        # include new output. Never republish past the verified input.
        if self.ledger.requests[request.request_id].completed_end != num_computed_tokens:
            raise RuntimeError("Native and virtual KV completion boundaries differ")


@wraps(_result)
def _update_from_output(self, scheduler_output, model_runner_output):
    if not self.sawtooth_enabled or not scheduler_output.num_scheduled_tokens:
        return _result(self, scheduler_output, model_runner_output)
    scheduling.settle_batch(self, scheduler_output, model_runner_output)
    # Only the synchronous scheduler instance sees this view. No edits to
    # KVCacheManager methods or to other engines sharing the process.
    manager = self.kv_cache_manager
    self.kv_cache_manager = _SettledKV(manager, self.sawtooth_request_ledger)
    try:
        return _result(self, scheduler_output, model_runner_output)
    finally:
        self.kv_cache_manager = manager


_schedule = Scheduler.schedule


@wraps(_schedule)
def _schedule_requests(self, throttle_prefills=False):
    schedule = scheduling.schedule if self.sawtooth_enabled else _schedule
    return schedule(self, throttle_prefills)


# Keep the original class identity for existing imports and AsyncScheduler.
# Check every extension before binding any of the mixin methods.
_extensions = {
    name: value
    for cls in reversed(SawtoothAdmission.__mro__[:-1])
    for name, value in vars(cls).items()
    if not name.startswith("__")
}
for _name in _extensions:
    if hasattr(Scheduler, _name):
        raise RuntimeError(f"Sawtooth scheduler extension conflicts with Scheduler.{_name}")


for _name, _value in _extensions.items():
    setattr(Scheduler, _name, _value)
Scheduler.__init__ = _init_scheduler
Scheduler._preempt_request = _preempt_request
Scheduler._update_after_schedule = _update_after_schedule
AsyncScheduler._update_after_schedule = _async_after_schedule
Scheduler._update_request_as_session = _update_session
Scheduler._free_request = _free_request
Scheduler._free_blocks = _free_blocks
Scheduler.reset_prefix_cache = _reset_cache
Scheduler.schedule = _schedule_requests
Scheduler.update_from_output = _update_from_output
