# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Virtual-round scheduling for the main scheduler.

Admission must precede allocation and preemption inside the per-request
loop. At completion only the virtual KV frontier is special. Upstream owns
the token counters, stop conditions, metrics, events and client outputs.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm.v1.core.sched import output
from vllm.v1.core.sched.scheduler import (
    EngineCoreEventType,
    IterationDetails,
    NewRequestData,
    PauseState,
    RequestStatus,
    SchedulingPolicy,
    logger,
    make_scheduled_workload,
    record_function_or_nullcontext,
)

from vllm_ascend.sawtooth.protocol import SawtoothExecution, SawtoothRequestStep

if TYPE_CHECKING:
    from vllm.v1.core.sched.scheduler import KVCacheBlocks, Request, RequestQueue, SchedulerOutput


@dataclass
class SawtoothSchedulerOutput(output.SchedulerOutput):
    """Keep round metadata in dataclasses.replace and across worker RPCs."""

    # A virtual round is not a new token scheduling step.
    sawtooth_execution: SawtoothExecution | None = None
    sawtooth_token_ends: dict[str, int] | None = None
    sawtooth_request_steps: dict[str, SawtoothRequestStep] | None = None
    # Admission-time snapshot: at least one true V2 decode row, even if mixed
    # with prefill. Virtual rounds must not recompute it from live request state.
    sawtooth_has_decode: bool = False
    # Graph capacity only; padding rows never enter scheduler request state.
    sawtooth_decode_graph_size: int = 0
    # Immutable request order/counts/offsets. Worker indices remain worker-local.
    sawtooth_cpu_input_plan: (
        tuple[tuple[str, ...], tuple[int, ...], tuple[int, ...], tuple[int, tuple[int, ...]]] | None
    ) = None


def _plan_encoder(scheduler, request, start, count, budget):
    return scheduler._try_schedule_encoder_inputs(
        request, start, count, budget, shift_computed_tokens=scheduler.num_prefill_lookahead
    )


def _commit_encoder(scheduler, request, scheduled, plan, budget):
    """Book encoder inputs only after successful KV allocation."""
    inputs, _, remaining, external, duplicates = plan
    if inputs:
        scheduled[request.request_id] = inputs
        budget = remaining
    if inputs or external:
        scheduler._allocate_encoder_inputs(request, (inputs or []) + external, duplicates)
    return budget


def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
    # Remote KV transfer and EC connectors are rejected at configuration
    # time. Fail closed if another plugin injects remote work afterwards.
    if self.connector is not None or self.ec_connector is not None or self.async_kv_waiting:
        raise ValueError("Sawtooth does not support KV or EC connectors")
    # Start a fresh admission offer. No reservation may leak across calls.
    self._sawtooth_tail_candidates.clear()
    self._sawtooth_pair_candidate = None
    self._sawtooth_pair_budget_active = False
    self._sawtooth_pair_prefill_budget = None
    self.current_step += 1
    self._replay_offer = None
    self._replay_reason = "unplanned"
    if getattr(self, "_refill_window_state", None) is not None and (
        not self.waiting or self.waiting.peek_request() is not self._refill_window_state[0]
    ):
        self._refill_window_state = None
    scheduled_new_reqs: list[Request] = []
    scheduled_running_reqs: list[Request] = []
    preempted_reqs: list[Request] = []
    req_to_new_blocks: dict[str, KVCacheBlocks] = {}
    num_scheduled_tokens: dict[str, int] = {}
    token_budget = self.max_num_scheduled_tokens
    spec = self.vllm_config.speculative_config
    draft_slots = spec.max_num_new_slots_for_drafting if spec is not None else 0
    input_budget = self.scheduler_config.max_num_batched_tokens
    if self._pause_state == PauseState.PAUSED_ALL:
        token_budget = 0
    scheduled_encoder_inputs: dict[str, list[int]] = {}
    encoder_compute_budget = self.max_num_encoder_input_tokens
    scheduled_spec_decode_tokens: dict[str, list[int]] = {}
    drafts_needed = not self.can_skip_drafts
    prefill_scheduled = False
    scheduled_timestamp = time.monotonic()
    self.kv_cache_manager.new_step_starts()
    hold = self.prefill_hold
    defer_prefills = (hold.hold if hold is not None else throttle_prefills and not self.prefill_capacity_bound) and any(
        not r.is_prefill_chunk for r in self.running
    )
    defer_prefills, request_cap, pair_budget, spec_d_only, pd_hold, admission_trace, admission = (
        self._sawtooth_admission(defer_prefills, token_budget, input_budget)
    )
    num_running, num_waiting = self.get_request_counts()
    num_eligible_reqs = num_running + num_waiting
    long_prefill_token_threshold = (
        self.scheduler_config.long_prefill_token_threshold
        if self.scheduler_config.enable_chunked_prefill and num_eligible_reqs > 1
        else 0
    )
    if long_prefill_token_threshold > 0 and self.adaptive_long_prefill_threshold:
        long_prefill_token_threshold = max(long_prefill_token_threshold, input_budget // num_eligible_reqs)
    req_index = 0
    while req_index < len(self.running) and token_budget > 0:
        at_request_cap = len(num_scheduled_tokens) >= request_cap
        if at_request_cap and (not self._sawtooth_can_pack_prefill_tail(num_scheduled_tokens)):
            if admission is not None:
                admission["running_stop"] = "request_cap"
            break
        request = self.running[req_index]
        if pd_hold and request.request_id in pd_hold:
            req_index += 1
            continue
        candidate_tokens = self._sawtooth_running_tokens(request, self.current_step)
        is_decode = self._sawtooth_is_decode(request, candidate_tokens)
        if not candidate_tokens or (at_request_cap and is_decode) or (spec_d_only and (not is_decode)):
            req_index += 1
            continue
        if input_budget <= draft_slots:
            break
        if defer_prefills and request.is_prefill_chunk:
            req_index += 1
            continue
        num_new_tokens = candidate_tokens
        if 0 < long_prefill_token_threshold < num_new_tokens:
            num_new_tokens = long_prefill_token_threshold
        num_new_tokens = min(num_new_tokens, token_budget, input_budget - draft_slots)
        num_new_tokens = min(
            num_new_tokens, self.max_model_len - request.num_computed_tokens - self.num_sampled_tokens_per_step
        )
        if self.need_mamba_block_aligned_split:
            num_new_tokens = self._mamba_block_aligned_split(request, num_new_tokens)
        encoder_plan = None
        if request.has_encoder_inputs:
            encoder_plan = _plan_encoder(
                self, request, request.num_computed_tokens, num_new_tokens, encoder_compute_budget
            )
            num_new_tokens = encoder_plan[1]
        num_new_tokens = self._clip_prefill_chunk_end(request, request.num_computed_tokens, num_new_tokens)
        num_new_tokens = self._sawtooth_split_tail_tokens(
            request, request.num_computed_tokens, num_new_tokens, num_scheduled_tokens
        )
        if (
            self.num_spec_tokens
            and self._sawtooth_pair_budget_active
            and is_decode
            and (num_new_tokens != candidate_tokens)
        ):
            req_index += 1
            continue
        if num_new_tokens == 0:
            req_index += 1
            continue
        with record_function_or_nullcontext("schedule: allocate_slots"):
            while True:
                new_blocks = self.kv_cache_manager.allocate_slots(
                    request, num_new_tokens, num_lookahead_tokens=self.num_lookahead_tokens, delay_cache_blocks=True
                )
                if new_blocks is not None:
                    break
                if self.sawtooth_spec_decode_only or spec_d_only:
                    break
                # Only requests with no live device reader may be preempted.
                preemptible = [r for r in self.running if not r.num_in_flight_tokens]
                if not preemptible:
                    break
                if self.policy == SchedulingPolicy.PRIORITY:
                    preempted_req = max(preemptible, key=lambda r: (r.priority, r.arrival_time))
                else:
                    preempted_req = preemptible[-1]
                if not self._request_blocks_can_be_freed(preempted_req):
                    break
                victim_index = self.running.index(preempted_req)
                del self.running[victim_index]
                if victim_index < req_index:
                    req_index -= 1
                if preempted_req in scheduled_running_reqs:
                    preempted_req_id = preempted_req.request_id
                    scheduled_running_reqs.remove(preempted_req)
                    restored = num_scheduled_tokens.pop(preempted_req_id)
                    token_budget += restored
                    input_budget += restored + draft_slots
                    req_to_new_blocks.pop(preempted_req_id)
                    scheduled_spec_decode_tokens.pop(preempted_req_id, None)
                    preempted_encoder_inputs = scheduled_encoder_inputs.pop(preempted_req_id, None)
                    if preempted_encoder_inputs:
                        num_embeds_to_restore = sum(
                            preempted_req.get_num_encoder_embeds(i) for i in preempted_encoder_inputs
                        )
                        encoder_compute_budget += num_embeds_to_restore
                self._preempt_request(preempted_req, scheduled_timestamp, drop_stale_output=self.requires_kv_delivery)
                preempted_reqs.append(preempted_req)
                if preempted_req == request:
                    break
        if new_blocks is None:
            if self.policy == SchedulingPolicy.PRIORITY and request.status == RequestStatus.PREEMPTED:
                continue
            break
        scheduled_running_reqs.append(request)
        prefill_scheduled |= request.is_prefill_chunk
        request_id = request.request_id
        req_to_new_blocks[request_id] = new_blocks
        num_scheduled_tokens[request_id] = num_new_tokens
        token_budget -= num_new_tokens
        input_budget -= num_new_tokens + draft_slots
        req_index += 1
        drafts_needed = drafts_needed or not self._drafts_unused(request, request.num_computed_tokens, num_new_tokens)
        if request.spec_token_ids:
            num_scheduled_spec_tokens = (
                num_new_tokens + request.num_computed_tokens - request.num_tokens - request.num_output_placeholders
            )
            if num_scheduled_spec_tokens > 0:
                spec_token_ids = request.spec_token_ids
                if len(spec_token_ids) > num_scheduled_spec_tokens:
                    spec_token_ids = spec_token_ids[:num_scheduled_spec_tokens]
                scheduled_spec_decode_tokens[request.request_id] = spec_token_ids
            request.spec_token_ids = []
        if encoder_plan is not None:
            encoder_compute_budget = _commit_encoder(
                self, request, scheduled_encoder_inputs, encoder_plan, encoder_compute_budget
            )
    if (
        not preempted_reqs
        and self._pause_state != PauseState.PAUSED_ALL
        and (not self.sawtooth_spec_decode_only)
        and (not spec_d_only)
    ):
        # A skipped adapter does not consume a worker slot or token budget.
        adapters = set()
        if self.lora_config:
            adapters = {
                r.lora_request.lora_int_id for r in self.running if r.lora_request and r.lora_request.lora_int_id > 0
            }
            assert len(adapters) <= self.lora_config.max_loras
        if self.cache_aware_window and not defer_prefills:
            self._reorder_waiting_by_cached_prefix()
        step_skipped_waiting: deque[Request] = deque()
        step_skipped_kv_holding: deque[Request] = deque()
        step_started_kv_loads: list[Request] = []

        def skip_request(from_queue: RequestQueue) -> None:
            request_to_skip = from_queue.pop_request()
            self.deferred_waiting.add(request_to_skip)
            holds_blocks = self._holds_kv_blocks(request_to_skip)
            if holds_blocks and from_queue is not self.kv_holding_waiting:
                step_started_kv_loads.append(request_to_skip)
            elif holds_blocks:
                step_skipped_kv_holding.appendleft(request_to_skip)
            else:
                step_skipped_waiting.appendleft(request_to_skip)

        active_limit = self.max_num_active_reqs
        if self._sawtooth_retiring:
            active_limit = min(active_limit, self._sawtooth_worker_limit())
            if len(self.running) + self.num_waiting_for_streaming_input >= active_limit:
                logger.info_once(
                    "Sawtooth deferred replacement while a finished request still owns an in-flight runner index"
                )
        # One P budget covers running and newly admitted prefills.
        waiting_p = None
        if self.num_prefill_lookahead and pair_budget is not None:
            waiting_p = pair_budget - sum(
                (n for rid, n in num_scheduled_tokens.items() if not self._sawtooth_is_decode(self.requests[rid], n))
            )
        while waiting_p is None or waiting_p > 0:
            at_request_cap = len(num_scheduled_tokens) >= request_cap
            if at_request_cap and (not self._sawtooth_can_pack_prefill_tail(num_scheduled_tokens)):
                if admission is not None:
                    admission["waiting_stop"] = "request_cap"
                break
            num_running = len(self.running) + self.num_waiting_for_streaming_input
            if num_running >= active_limit or token_budget <= 0 or input_budget <= draft_slots:
                break
            request_queue = self.kv_holding_waiting
            if not request_queue and self._pause_state == PauseState.UNPAUSED:
                request_queue = self.waiting
            if not request_queue:
                break
            request = request_queue.peek_request()
            request_id = request.request_id
            if at_request_cap and self._sawtooth_is_decode(request, 1):
                skip_request(request_queue)
                continue
            ready_to_schedule = self._handle_blocked_waiting_request(request)
            if not ready_to_schedule:
                skip_request(request_queue)
                continue
            if request.num_stale_output_tokens and (not request.drop_stale_output):
                skip_request(request_queue)
                continue
            adapter = request.lora_request if self.lora_config else None
            if adapter and len(adapters) == self.lora_config.max_loras and adapter.lora_int_id not in adapters:
                skip_request(request_queue)
                continue
            did_prefix_cache_lookup = False
            if request.num_computed_tokens == 0:
                if request.resumable and self.num_hash_lookahead_tokens:
                    request.block_hashes.clear()
                    request.update_block_hashes()
                did_prefix_cache_lookup = True
                max_cache_hit_length = (
                    self.aux_output_connector.max_cache_hit(request) if self.aux_output_connector is not None else None
                )
                new_computed_blocks, num_new_local_computed_tokens, request.shared_prefix_boundary, _ = (
                    self._get_local_prefix_cache_hit(request, max_cache_hit_length)
                )
                num_computed_tokens = num_new_local_computed_tokens
                assert num_computed_tokens <= request.num_tokens
                if 0 < num_computed_tokens <= self.prefix_replay_tokens:
                    new_computed_blocks = self.kv_cache_manager.empty_kv_cache_blocks
                    num_new_local_computed_tokens = 0
                    num_computed_tokens = 0
                if request.prefill_stats and request.num_preemptions <= 0:
                    assert num_computed_tokens <= request.num_prompt_tokens
                    request.prefill_stats.set(
                        num_prompt_tokens=request.num_prompt_tokens,
                        num_local_cached_tokens=num_new_local_computed_tokens,
                        num_external_cached_tokens=0,
                    )
                self._set_kv_fetch_stage(request, None)
            else:
                new_computed_blocks = self.kv_cache_manager.empty_kv_cache_blocks
                num_new_local_computed_tokens = 0
                num_computed_tokens = request.num_computed_tokens
            encoder_plan = None
            pad_spec_decode = False
            num_replay_tokens = 0
            if defer_prefills and num_computed_tokens < request.num_tokens - 1:
                break
            request_token_budget = min(token_budget, input_budget - draft_slots)
            if did_prefix_cache_lookup:
                num_replay_tokens = self._mark_prefix_replay(request, num_computed_tokens, False)
                num_computed_tokens -= num_replay_tokens
            num_new_tokens = request.num_tokens - num_computed_tokens
            if (
                (self.num_spec_tokens > 0 and self.dynamic_sd_lookup is None)
                and self.num_sampled_tokens_per_step > 0
                and (num_new_tokens == 1)
                and (not prefill_scheduled)
                and (scheduled_running_reqs or num_computed_tokens > 0)
            ):
                padded_num_tokens = 1 + self.num_spec_tokens
                if num_computed_tokens + padded_num_tokens + self.num_sampled_tokens_per_step <= self.max_model_len:
                    if padded_num_tokens > request_token_budget:
                        break
                    num_new_tokens = padded_num_tokens
                    pad_spec_decode = True
            if 0 < long_prefill_token_threshold < num_new_tokens:
                num_new_tokens = long_prefill_token_threshold
            if (
                not self.scheduler_config.enable_chunked_prefill
                and num_new_tokens > request_token_budget
                and (not self.is_mm_encoder_only)
            ):
                break
            num_new_tokens = min(num_new_tokens, request_token_budget)
            assert num_new_tokens > 0
            if self.need_mamba_block_aligned_split:
                num_new_tokens = self._mamba_block_aligned_split(
                    request, num_new_tokens, num_new_local_computed_tokens, 0
                )
                if num_new_tokens == 0:
                    break
                if pad_spec_decode and num_new_tokens != 1 + self.num_spec_tokens:
                    num_new_tokens = 1
                    pad_spec_decode = False
            if request.has_encoder_inputs:
                encoder_plan = _plan_encoder(self, request, num_computed_tokens, num_new_tokens, encoder_compute_budget)
                num_new_tokens = encoder_plan[1]
            num_new_tokens = self._clip_prefill_chunk_end(request, num_computed_tokens, num_new_tokens)
            if (
                self._sawtooth_chunk_admission_enabled()
                and (not request.has_encoder_inputs)
                and (not request.use_structured_output)
                and (not request.resumable)
                and (not num_replay_tokens)
            ):
                manager = self.kv_cache_manager
                watermark = manager.watermark_blocks if self.running else 0
                num_new_tokens = self._sawtooth_chunk_kv_limit(
                    request,
                    num_computed_tokens,
                    num_new_tokens,
                    new_computed_blocks.blocks,
                    manager.block_pool.get_num_free_blocks() - watermark,
                )
            num_new_tokens = self._sawtooth_split_tail_tokens(
                request, num_computed_tokens, num_new_tokens, num_scheduled_tokens
            )
            if (
                request.has_encoder_inputs
                and (not self.scheduler_config.enable_chunked_prefill)
                and (not self.is_mm_encoder_only)
                and (num_new_tokens > 0)
                and (num_new_tokens < request.num_tokens - num_computed_tokens)
            ):
                self.encoder_cache_manager.free(request)
                num_new_tokens = 0
            if num_new_tokens == 0:
                skip_request(request_queue)
                continue
            num_encoder_tokens = 0
            if self.is_encoder_decoder and encoder_plan and encoder_plan[0]:
                num_encoder_tokens = sum(request.get_num_encoder_embeds(i) for i in encoder_plan[0])
            num_tokens_past_hit = max(num_new_tokens - num_replay_tokens, 0)
            new_blocks = self.kv_cache_manager.allocate_slots(
                request,
                num_tokens_past_hit,
                num_new_computed_tokens=num_new_local_computed_tokens,
                new_computed_blocks=new_computed_blocks,
                num_lookahead_tokens=self.num_lookahead_tokens,
                num_external_computed_tokens=0,
                delay_cache_blocks=True,
                skip_zeroing_group_ids=(),
                num_encoder_tokens=num_encoder_tokens,
                full_sequence_must_fit=self.scheduler_reserve_full_isl
                and (not self._sawtooth_finishing_prefill(num_scheduled_tokens)),
                reserved_blocks=0,
                has_scheduled_reqs=bool(self.running),
            )
            if new_blocks is None:
                if request.has_encoder_inputs:
                    self.encoder_cache_manager.free(request)
                break
            if did_prefix_cache_lookup:
                self.kv_cache_manager.record_prefix_cache_stats(request, num_new_local_computed_tokens)
            request = request_queue.pop_request()
            self.deferred_waiting.discard(request)
            self.running.append(request)
            if self.collect_stats:
                request.record_event(EngineCoreEventType.SCHEDULED, scheduled_timestamp)
            if request.status not in (RequestStatus.WAITING, RequestStatus.PREEMPTED):
                raise RuntimeError(f"Invalid request status: {request.status}")
            scheduled_new_reqs.append(request)
            if adapter:
                adapters.add(adapter.lora_int_id)
            req_to_new_blocks[request_id] = self.kv_cache_manager.get_blocks(request_id)
            num_scheduled_tokens[request_id] = num_new_tokens
            token_budget -= num_new_tokens
            input_budget -= num_new_tokens + draft_slots
            if waiting_p is not None:
                waiting_p -= num_new_tokens
            request.status = RequestStatus.RUNNING
            request.num_computed_tokens = num_computed_tokens
            self._set_kv_fetch_stage(request, None)
            drafts_needed = drafts_needed or not self._drafts_unused(request, num_computed_tokens, num_new_tokens)
            if pad_spec_decode:
                assert num_new_tokens == 1 + self.num_spec_tokens
                scheduled_spec_decode_tokens[request_id] = [-1] * self.num_spec_tokens
            if num_computed_tokens + num_new_tokens < request.num_tokens or request in self._parked_reservations:
                self._inflight_prefills.add(request)
            self._unreserve_parked(request)
            if encoder_plan is not None:
                encoder_compute_budget = _commit_encoder(
                    self, request, scheduled_encoder_inputs, encoder_plan, encoder_compute_budget
                )
        if step_skipped_kv_holding:
            self.kv_holding_waiting.prepend_requests(step_skipped_kv_holding)
        for request in step_started_kv_loads:
            self.kv_holding_waiting.add_request(request)
        if step_skipped_waiting:
            self.waiting.prepend_requests(step_skipped_waiting)
        if not defer_prefills:
            _, num_waiting = self.get_request_counts()
            self.prefill_capacity_bound = num_waiting > len(self.deferred_waiting)
    total_num_scheduled_tokens = sum(num_scheduled_tokens.values())
    assert total_num_scheduled_tokens <= self.max_num_scheduled_tokens
    assert token_budget >= 0
    assert input_budget >= 0
    assert len(self.running) <= self.max_num_running_reqs
    assert len(self.running) + self.num_waiting_for_streaming_input <= self._sawtooth_worker_limit()
    assert len(scheduled_new_reqs) + len(scheduled_running_reqs) <= len(self.running)
    new_reqs_data = [
        NewRequestData.from_request(
            req,
            req_to_new_blocks[req.request_id].get_block_ids(packed=True),
            req.prefill_token_ids,
            uses_mrope=self.model_uses_mrope,
            strip_computed_prompt_embeds=self.connector is None or not self.recompute_kv_load_failures,
        )
        for req in scheduled_new_reqs
    ]
    iteration_details = None
    if (
        self.collect_stats
        and self.observability_config.enable_logging_iteration_details
        or self.vllm_config.profiler_config.profiler is not None
    ):
        iteration_details = IterationDetails()
    with record_function_or_nullcontext("schedule: make_cached_request_data"):
        cached_reqs_data = self._make_cached_request_data(
            scheduled_running_reqs,
            num_scheduled_tokens,
            scheduled_spec_decode_tokens,
            req_to_new_blocks,
            iteration_details=iteration_details,
        )
    if iteration_details is not None:
        iteration_details.num_prefill_requests = len(num_scheduled_tokens) - iteration_details.num_decode_requests
        iteration_details.num_prefill_tokens = total_num_scheduled_tokens - iteration_details.num_decode_tokens
        iteration_details.num_encoder_inputs = sum(map(len, scheduled_encoder_inputs.values()))
        iteration_details.num_encoder_output_tokens = self.max_num_encoder_input_tokens - encoder_compute_budget
        if self.observability_config.enable_logging_iteration_details:
            iteration_details.scheduled_workload = make_scheduled_workload(
                scheduled_new_reqs, scheduled_running_reqs, num_scheduled_tokens
            )
    self.kv_cache_manager.take_boundary_state_offloads()
    kv_cache_block_copies, cow_retained_blocks = self.kv_cache_manager.take_kv_cache_block_copies()
    if kv_cache_block_copies:
        self._free_cow_retained_blocks(cow_retained_blocks, self.sched_step_seq + 1)
    pending_kv_cache_block_copies = kv_cache_block_copies or None
    num_spec_tokens_to_schedule = self.num_spec_tokens
    if self.dynamic_sd_lookup is not None and len(num_scheduled_tokens) > 0:
        num_spec_tokens_to_schedule = self.dynamic_sd_lookup[len(num_scheduled_tokens)]
    scheduler_output = SawtoothSchedulerOutput(
        scheduled_new_reqs=new_reqs_data,
        scheduled_cached_reqs=cached_reqs_data,
        num_scheduled_tokens=num_scheduled_tokens,
        total_num_scheduled_tokens=total_num_scheduled_tokens,
        scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
        scheduled_encoder_inputs=scheduled_encoder_inputs,
        iteration_details=iteration_details,
        preempted_req_ids=self.reset_preempted_req_ids,
        finished_req_ids=self.finished_req_ids,
        free_encoder_mm_hashes=self.encoder_cache_manager.get_freed_mm_hashes(),
        encoder_input_updates=self._get_encoder_input_updates(
            num_scheduled_tokens, new_reqs_data, scheduled_encoder_inputs
        ),
        new_block_ids_to_zero=self._get_new_block_ids_to_zero(),
        has_sync_kv_loads=False,
        kv_cache_block_copies=pending_kv_cache_block_copies,
        num_spec_tokens_to_schedule=num_spec_tokens_to_schedule,
        skip_drafts=not drafts_needed,
    )
    if self.aux_output_connector is not None:
        scheduler_output.aux_output_connector_metadata = self.aux_output_connector.build_connector_meta(
            scheduler_output, self.requests
        )
    if self.defer_block_free and total_num_scheduled_tokens > 0:
        self.sched_step_seq += 1
    with record_function_or_nullcontext("schedule: update_after_schedule"):
        if admission is not None:
            admission.update(
                pair_head=self.sawtooth_pair_head,
                prefill_budget=pair_budget,
                spec_d_only=spec_d_only,
                selected=dict(num_scheduled_tokens),
                selected_kinds={
                    rid: "D" if self._sawtooth_is_decode(self.requests[rid], n) else "P"
                    for rid, n in num_scheduled_tokens.items()
                },
                remaining_token_budget=token_budget,
                remaining_input_budget=input_budget,
                preempted_req_ids=[r.request_id for r in preempted_reqs],
            )
            admission_trace.emit("scheduler.admission", admission)
        self._update_after_schedule(scheduler_output)
    if (
        self._balance_plain_decode
        and self.sawtooth_defer_dependent_decode
        and (not defer_prefills)
        and (not preempted_reqs)
        and (not self.waiting)
        and (not self._inflight_prefills)
        and scheduler_output.sawtooth_request_steps
        and any(
            (
                step.token_start < self._sawtooth_prefill_end(self.requests[rid])
                for rid, step in scheduler_output.sawtooth_request_steps.items()
            )
        )
    ):
        # Plan the first D microbatch without mutating live requests.
        self._pd_next = self._sawtooth_pd_handoff(self.current_step + 1)
    return scheduler_output


def settle_batch(scheduler, batch, result):
    """Publish each immutable step once, before the stock output loop.

    The worker can reorder rows. Account for rejected drafts in the ledger
    only. Native update_from_output decrements request counters exactly once.
    """
    kv = scheduler.kv_cache_manager
    ledger = scheduler.sawtooth_request_ledger
    drafts = batch.scheduled_spec_decode_tokens
    indices = {rid: i for i, rid in enumerate(result.req_ids)} if drafts else {}
    for rid, count in batch.num_scheduled_tokens.items():
        assert count > 0
        req = scheduler.requests.get(rid)
        if req is None:
            continue
        step = batch.sawtooth_request_steps[rid]
        pending = req.num_in_flight_tokens - count
        ledger.settle(step, pending)
        if req.is_finished():
            # Only the last reader may release an aborted slot. Removal from
            # requests also tells upstream to skip this row entirely.
            if not pending:
                req.num_in_flight_tokens = 0
                scheduler._free_request(req)
            continue
        stale = req.num_stale_output_tokens > 0
        if not scheduler.num_spec_tokens:
            kv.cache_blocks(req, batch.sawtooth_token_ends[rid])
        if stale and req.drop_stale_output:
            continue
        rejected = 0
        if not stale and drafts.get(rid):
            tokens = result.sampled_token_ids[indices[rid]] if result.sampled_token_ids else ()
            bonus = scheduler.num_sampled_tokens_per_step
            if tokens or not bonus:
                rejected = len(drafts[rid]) - max(len(tokens) - bonus, 0)
                ledger.reject(step, rejected)
        if scheduler.num_spec_tokens:
            kv.cache_blocks(req, min(ledger.requests[rid].completed_end, req.num_tokens))
        if not stale and req.status == RequestStatus.RUNNING:
            kv.remove_skipped_blocks(
                request_id=rid,
                processed_computed_tokens=max(0, req.num_computed_tokens - pending - rejected),
                num_prompt_tokens=req.num_prompt_tokens,
            )
