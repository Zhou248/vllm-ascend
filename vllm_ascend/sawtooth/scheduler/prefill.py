# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill pair budgeting, refill windows and tail admission."""

import itertools
import os
import time

from vllm.logger import init_logger
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.request import Request, RequestStatus

logger = init_logger("vllm.v1.core.sched.scheduler")


class Prefill:
    _replay_mode = "broad"
    _aggregate_apc = os.getenv("SAW_PREFILL_AGGREGATE") == "1"
    _phase_measured_cost = False

    def _refill_window(self, limit, available, ends, decode):
        """Only use productive, already-ready verification pairs.

        Collect a short run of independent APC refills when other requests are
        near completion. No spins, synthetic rows, reordering, KV reservations
        or changes to the eligibility and rollback protocol.
        """
        if self._replay_mode not in ("window", "wave", "pair", "broad"):
            return False
        wide = self._replay_mode in ("wave", "pair", "broad")
        double = self._replay_mode == "broad"
        pcp = self.pcp_world_size
        q = self.num_spec_tokens + 1
        if (
            not self.waiting
            or self._inflight_prefills
            or not ends
            or len(ends) != len(self.waiting)
            or available != ends[-1]
            or not self.sawtooth_native_spec_async
            or not self.sawtooth_native_decode_stagger
            or self.decode_stagger != 2
            or not self.sawtooth_spec_prefill_supported
            or self.num_prefill_lookahead != 1
            or self.policy != SchedulingPolicy.FCFS
            or self.connector is not None
            or self.scheduler_reserve_full_isl
            or self.sawtooth_pipeline_capacity < 3
            or self.kv_holding_waiting
            or self.async_kv_waiting
            or self.num_waiting_for_streaming_input
            or not self._decode_graph_caps
            or len(decode) > self._decode_graph_caps[-1]
        ):
            return False
        if self._aggregate_apc:
            return self._aggregate_refill_window(limit, available, ends, decode, wide, double, pcp, q)
        # Bound both service time and scheduler steps. A new arrival must
        # never renew the oldest waiter's deadline. Clearing the queue or
        # cancelling its head cannot transfer an old token or KV lease.
        # A single long APC remainder may fit each head separately even
        # when two would exceed 1.5 heads. Only defer on productive decode.
        long_pair = double and len(ends) == 1 and 3 * limit < 4 * available <= 4 * limit
        pairs, seconds = (6, 0.60) if long_pair else ((12, 0.85) if wide else (6, 0.45))
        first = self.waiting.peek_request()
        now = time.monotonic()
        state = getattr(self, "_refill_window_state", None)
        if state is not None and state[0] is first:
            if self.current_step >= state[1] or now >= state[2]:
                return False
        else:
            state = (first, self.current_step + pairs * 2, now + seconds)
        # An extra whole prompt must fit. Stop early if admitting the
        # queued work now would fill a useful part of an execution pair.
        prev = 0
        for req, end in zip(self.waiting, ends):
            count = end - prev
            prev = end
            if (
                req.status != RequestStatus.WAITING
                or req.num_preemptions
                or req.num_in_flight_tokens
                or req.num_computed_tokens
                or req.num_prompt_tokens < 4 * count
                or req.max_tokens <= 1
                or req.use_structured_output
                or req.resumable
                or req.has_encoder_inputs
                or req.mm_features
                or req.num_stale_output_tokens
                or req.is_finished()
                or self.sawtooth_request_ledger.has_split_tail(req.request_id)
            ):
                return False
        # In two-head mode amortize two eager launches, subject to both budgets.
        # Never reserve a future prompt or delay beyond the same deadline.
        forecast_limit = 2 * limit if long_pair else (limit * 3 // 2 if double else limit)
        if available + max(ends[0], available // len(ends)) > forecast_limit:
            return False
        if not wide and available * 3 >= 2 * limit:
            return False
        # Predict arrivals conservatively. An estimate cannot authorize
        # an early token; the original scheduler owns every decision.
        due = closing = 0
        for req in self.running:
            if (
                req.status != RequestStatus.RUNNING
                or req.is_prefill_chunk
                or not self._sawtooth_is_decode(req, 1)
                or req.is_finished()
                or req.num_stale_output_tokens
                or req.resumable
                or req.mm_features
                or req.use_structured_output
                or req.has_encoder_inputs
                or req.next_decode_eligible_step > self.current_step + 1
            ):
                return False
            left = req.max_tokens - req.num_output_tokens
            if 0 < left <= q * pairs:
                closing += 1
            if (
                req.next_decode_eligible_step == self.current_step + 1
                and left > q + req.num_output_placeholders
                and req.num_computed_tokens + q < self.max_model_len
                and len(req.spec_token_ids) == q - 1
                and req.num_tokens_with_spec + req.num_output_placeholders - req.num_computed_tokens == q
                and (
                    not req.num_in_flight_tokens
                    or (
                        req.num_in_flight_tokens == req.num_output_placeholders == q
                        and self.sawtooth_request_ledger.can_overlap_spec(req.request_id)
                    )
                )
            ):
                due += 1
        if not closing or not pcp <= due <= self._decode_graph_caps[-1]:
            return False
        if long_pair and state is not getattr(self, "_refill_window_state", None):
            logger.info("Long APC window opened at step %d, tokens %d", self.current_step, available)
        self._refill_window_state = state
        return True

    def _aggregate_refill_window(self, limit, available, ends, decode, wide, double, pcp, q):
        """Group small APC hits after the common refill eligibility checks."""
        first = self.waiting.peek_request()
        if double:
            # Keep D graphs productive while a small group of APC hits accumulates.
            # Never sleep or renew the oldest prompt deadline on a new arrival.
            arrival = first.arrival_time
            wall_now = time.time()
            max_age = 2.5
            if not arrival <= wall_now < arrival + max_age:
                return False
            if len(ends) >= 14 or available * 3 >= 4 * limit:
                return False
            if len(decode) < 64:
                return False
            pairs, seconds = 34, arrival + max_age - wall_now
        else:
            pairs, seconds = (12, 0.85) if wide else (6, 0.45)
        now = time.monotonic()
        state = getattr(self, "_refill_window_state", None)
        new_window = state is None or state[0] is not first
        if new_window:
            state = (first, self.current_step + pairs * 2, now + seconds)
        else:
            state = (first, min(state[1], self.current_step + pairs * 2), min(state[2], now + seconds))
            if self.current_step >= state[1] or now >= state[2]:
                return False
        # An extra whole prompt must fit. Stop early if admitting the
        # queued work now would fill a useful part of an execution pair.
        prev = 0
        for req, end in zip(self.waiting, ends):
            count = end - prev
            prev = end
            if (
                req.status != RequestStatus.WAITING
                or req.num_preemptions
                or req.num_in_flight_tokens
                or req.num_computed_tokens
                or req.num_prompt_tokens < 4 * count
                or req.max_tokens <= 1
                or req.use_structured_output
                or req.resumable
                or req.has_encoder_inputs
                or req.mm_features
                or req.num_stale_output_tokens
                or req.is_finished()
                or self.sawtooth_request_ledger.has_split_tail(req.request_id)
            ):
                return False
        if not double and available + max(ends[0], available // len(ends)) > limit:
            return False
        if not wide and available * 3 >= 2 * limit:
            return False
        # Predict arrivals conservatively. An estimate cannot authorize
        # an early token; the original scheduler owns every decision.
        due = closing = partner_rows = recent = 0
        for req in self.running:
            if (
                req.status != RequestStatus.RUNNING
                or req.is_prefill_chunk
                or not self._sawtooth_is_decode(req, 1)
                or req.is_finished()
                or req.num_stale_output_tokens
                or req.resumable
                or req.mm_features
                or req.use_structured_output
                or req.has_encoder_inputs
                or req.next_decode_eligible_step > self.current_step + 1
            ):
                return False
            left = req.max_tokens - req.num_output_tokens
            if req.next_decode_eligible_step == self.current_step + 1:
                partner_rows += 1
            if double and 0 < arrival - req.arrival_time < 2 * max_age:
                recent += 1
            if not double and 0 < left <= q * pairs:
                closing += 1
            if (
                req.next_decode_eligible_step == self.current_step + 1
                and left > q + req.num_output_placeholders
                and req.num_computed_tokens + q < self.max_model_len
                and len(req.spec_token_ids) == q - 1
                and req.num_tokens_with_spec + req.num_output_placeholders - req.num_computed_tokens == q
                and (
                    not req.num_in_flight_tokens
                    or (
                        req.num_in_flight_tokens == req.num_output_placeholders == q
                        and self.sawtooth_request_ledger.can_overlap_spec(req.request_id)
                    )
                )
            ):
                due += 1
        if not pcp <= due <= self._decode_graph_caps[-1]:
            return False
        if double:
            if new_window:
                logger.info(
                    "Sawtooth refill step=%d rows=%d prompts=%d budget_ms=%.1f",
                    self.current_step,
                    available,
                    len(ends),
                    seconds * 1000,
                )
        elif not closing:
            return False
        self._refill_window_state = state
        return True

    def _sawtooth_pair_budget(self, limit: int) -> int | None:
        """Balance prompt tokens across two heads, including mixed P/D pairs.

        KV estimates are conservative hints, not allocations or reservations.
        Normal admission still validates every request, including the partner.
        """
        if (
            not self._sawtooth_prefill_overlap_supported(pair=True)
            or not self.sawtooth_balance_prefill_pairs
            or self._pause_state != PauseState.UNPAUSED
            or self.ec_connector is not None
            or self.lora_config is not None
            or self.scheduler_config.long_prefill_token_threshold
        ):
            return None
        pair_head = self._sawtooth_is_pair_head()
        if pair_head and not self.sawtooth_split_prefill_tail:
            return None

        spec_pair = bool(self.num_prefill_lookahead)
        if spec_pair:
            # A D-only partner needs no forecast or prefix-cache lookup.
            if not pair_head:
                if self._sawtooth_pair_next_budget == 0:
                    return 0
                if self._sawtooth_pair_next_budget is None:
                    return None
            elif not self.sawtooth_defer_dependent_decode:
                return None

        # Only ready decode candidates reserve room. Their admission still uses
        # the normal token budget; no future sample or arrival is awaited.
        decode = [
            (request, count)
            for request, count in self._sawtooth_running_candidates(self.current_step)
            if self._sawtooth_is_decode(request, count)
        ]
        limit = max(0, limit - sum(count for _, count in decode))
        if not pair_head:
            if self._sawtooth_pair_next_budget is None:
                return None
            return min(limit, self._sawtooth_pair_next_budget)
        if not limit:
            return 0

        manager = self.kv_cache_manager
        decode_blocks = 0
        if spec_pair or self._sawtooth_chunk_admission_enabled():
            for request, count in decode:
                if not spec_pair:
                    # Only the ordinary chunk allocator reclaims completed KV.
                    manager.coordinator.remove_skipped_blocks(
                        request.request_id,
                        max(0, request.num_computed_tokens - request.num_in_flight_tokens),
                        num_prompt_tokens=request.num_prompt_tokens,
                    )
                end = request.num_computed_tokens + count
                decode_blocks += self._sawtooth_required_blocks(
                    request,
                    request.num_computed_tokens,
                    end,
                    manager.empty_kv_cache_blocks.blocks,
                )
        free = max(0, manager.block_pool.get_num_free_blocks() - decode_blocks)
        available = 0
        waiting_slots = self._sawtooth_worker_limit() - len(self.running) - self.num_waiting_for_streaming_input
        seen: set[str] = set()
        # Drain KV-holding waiters before admitting new requests.
        # Observe the existing FCFS/KV lookahead once. Keep forecast state
        # local to this head, including the APC replay work the worker sees.
        # Forecast only the cut. Plain decode's one-row hold/release policy
        # does not apply to speculative leases or their rollback windows.
        plan_pd = self.sawtooth_defer_dependent_decode and (
            self._sawtooth_pd_enabled()
            or (
                spec_pair
                and self.sawtooth_native_spec_async
                and self.sawtooth_native_decode_stagger
                and self.decode_stagger == 2
                and self.pcp_world_size > 1
                and self.sawtooth_pipeline_capacity >= 3
                and not self.kv_holding_waiting
                and not self.async_kv_waiting
                and not self.num_waiting_for_streaming_input
                and len(self.running) + len(self.waiting) >= 2 * self.pcp_world_size
            )
        )
        finish_at = []
        replay_work = 0
        waiting = itertools.chain(self.kv_holding_waiting, self.waiting)
        for request in itertools.chain(self.running, waiting):
            if request.request_id in seen:
                continue
            seen.add(request.request_id)
            if spec_pair and (
                request.has_encoder_inputs
                or request.mm_features
                or request.use_structured_output
                or request.resumable
                or request.num_stale_output_tokens
            ):
                return None
            if (
                request.is_finished()
                or request.has_encoder_inputs
                or request.use_structured_output
                or request.resumable
                or request.num_stale_output_tokens
            ):
                plan_pd = False
                continue
            running = request.status == RequestStatus.RUNNING
            if plan_pd and (
                request.mm_features
                or request.max_tokens <= 1
                or request.status not in (RequestStatus.WAITING, RequestStatus.RUNNING)
                or (not running and (request.num_in_flight_tokens or request.num_computed_tokens))
            ):
                plan_pd = False
            blocks = manager.empty_kv_cache_blocks.blocks
            start = request.num_computed_tokens
            if running:
                if not self._sawtooth_running_tokens(request, self.current_step):
                    if plan_pd and start < self._sawtooth_prefill_end(request):
                        plan_pd = False
                    continue
            else:
                if (
                    waiting_slots <= 0
                    or request.num_in_flight_tokens
                    or request.status not in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
                ):
                    continue
                if start == 0 and manager.prefix_cache_lookup_enabled(request):
                    # Read-only lookup: get_computed_blocks also emits cache
                    # events, which must remain tied to real admission.
                    blocks, hit_tokens, _ = manager.coordinator.find_longest_cache_hit(
                        request.block_hashes,
                        request.get_max_cache_hit_length() if spec_pair else request.num_tokens - 1,
                    )
                    if spec_pair and 0 < hit_tokens <= self.prefix_replay_tokens:
                        blocks = manager.empty_kv_cache_blocks.blocks
                        hit_tokens = 0
                    # Match allocate_slots: retained groups can have hits
                    # beyond the common reusable prefix. Do not count those.
                    if manager.retained_hit_group_ids:
                        groups = list(blocks)
                        for group_id in manager.retained_hit_group_ids:
                            block_size = manager.coordinator.single_type_managers[group_id].block_size
                            groups[group_id] = groups[group_id][: (hit_tokens + block_size - 1) // block_size]
                        blocks = tuple(groups)
                    start += hit_tokens
            end = self._sawtooth_prefill_end(request)
            # APC replay costs input rows but does not grow the adopted hit.
            replay = (
                min(start, self.prefix_replay_tokens)
                if spec_pair and not running and not request.num_computed_tokens
                else 0
            )
            count = min(max(0, end - start + replay), 2 * limit - available)
            if not count:
                continue
            watermark = manager.watermark_blocks if not running else 0
            if self._sawtooth_chunk_admission_enabled():
                count = self._sawtooth_chunk_kv_limit(request, start, count, blocks, free - watermark)
                if not count:
                    plan_pd = False
                    break
                if count < min(end - start, 2 * limit - available):
                    plan_pd = False
            target = start + max(0, count - replay)
            # Honor full-sequence admission for a waiting request. Sum costs
            # conservatively: shared cache hits may be charged more than once.
            full = not running and self.scheduler_reserve_full_isl
            if full:
                target = min(request.num_tokens, self.max_model_len)
            needed = self._sawtooth_required_blocks(request, start, target, blocks, apply_admission_cap=full)
            watermark = manager.watermark_blocks if not running else 0
            if needed + watermark > free:
                # FCFS admission may stop at this waiter; don't count successors.
                plan_pd = False
                break
            free -= needed
            available += count
            if plan_pd:
                if not running and not spec_pair:
                    replay_work += min(start, self.prefix_replay_tokens)
                if target == end and (not spec_pair or start + count - replay >= end):
                    finish_at.append(available + replay_work)
            if not running:
                waiting_slots -= 1
            if available == 2 * limit:
                break
        self._replay_offer = (available, len(finish_at), free, limit)
        if available < 2:
            return None
        # Idle pipeline, single complete cache-hit remainder. If early
        # admission is safe, do not force a second launch just to pair this
        # prompt. A later arrival is admitted normally and is never awaited.
        if (
            spec_pair
            and self.sawtooth_allow_early_admission
            and self.sawtooth_native_spec_async
            and not self.running
            and self.sawtooth_available_batches == self.sawtooth_pipeline_capacity
            and len(self.waiting) == 1
            and not self.kv_holding_waiting
            and not self.async_kv_waiting
            and not self.num_waiting_for_streaming_input
            and self.policy == SchedulingPolicy.FCFS
            and self.connector is None
            and available <= limit
        ):
            lone = self.waiting.peek_request()
            if (
                lone.status == RequestStatus.WAITING
                and not lone.num_preemptions
                and not lone.num_in_flight_tokens
                and not lone.num_computed_tokens
                and lone.num_prompt_tokens > available
            ):
                self._sawtooth_pair_candidate = None
                return available
        # On a busy DSpark pair, dividing one fitting refill turns BOTH
        # full-decode graphs into mixed eager batches. Pack the prompt rows
        # on the current head, preserving the full-width D partner. This
        # only changes the forecast: real KV and lease checks still apply.
        if (
            spec_pair
            and plan_pd
            and (
                available <= limit
                or (self._replay_mode == "broad" and available < 2 * limit and finish_at and finish_at[-1] == available)
            )
            and len(decode) >= 2 * self.pcp_world_size
            and all(n == self.num_spec_tokens + 1 for _, n in decode)
            # Require a second independent cohort. This is only a hint;
            # the partner rechecks every request, including rollbacks.
            and sum(
                req.next_decode_eligible_step == self.current_step + 1
                and not req.is_finished()
                and self._sawtooth_is_decode(req, 1)
                for req in self.running
            )
            >= self.pcp_world_size
        ):
            if self._refill_window(limit, available, finish_at, decode):
                self._replay_reason = "use_ready_decode"
                self._sawtooth_pair_candidate = 0
                return 0
            if (
                self._replay_mode in ("pair", "broad")
                and len(finish_at) >= 2
                and finish_at[-1] == available
                and 3 * available >= 2 * limit
            ):
                # Minimize the worst head. P edges stay in FCFS order, D
                # verification rows (including drafts) stay indivisible.
                q = self.num_spec_tokens + 1
                ready = len(decode)
                due = sum(
                    r.next_decode_eligible_step == self.current_step + 1
                    and not r.is_finished()
                    and self._sawtooth_is_decode(r, 1)
                    for r in self.running
                )
                b_limit = min(limit, limit + (ready - due) * q)
                cut = min(
                    (
                        x
                        for x in finish_at[:-1]
                        if 2 * self.pcp_world_size <= x <= limit and 2 * self.pcp_world_size <= available - x <= b_limit
                    ),
                    key=lambda x: abs(2 * x - available + (ready - due) * q),
                    default=0,
                )
                if cut:
                    self._replay_reason = "independent"
                    self._sawtooth_pair_candidate = available - cut
                    return cut
            if available <= limit:
                self._replay_reason = "compact"
                self._sawtooth_pair_candidate = 0
                return available
        first = min(limit, (available + 1) // 2)
        if plan_pd and finish_at:
            first = self._sawtooth_pd_cut(first, available, limit, len(decode), finish_at)
            # The partner can have fewer ready D rows. Its own scheduling
            # pass still applies min(current_limit, pair_next_budget).
            self._sawtooth_pair_candidate = available - first
            return first
        self._sawtooth_pair_candidate = min(limit, available - first)
        return first

    def _sawtooth_split_tail_tokens(self, request: Request, start: int, count: int, scheduled: dict[str, int]) -> int:
        """Split only an odd final prefill batch with no live partner."""
        if self.num_spec_tokens and (
            start >= self._sawtooth_prefill_end(request) or start + count > self._sawtooth_prefill_end(request)
        ):
            return count
        if self._sawtooth_pair_prefill_budget is not None:
            if self._sawtooth_is_decode(request, count):
                return count
            used = sum(
                tokens for rid, tokens in scheduled.items() if not self._sawtooth_is_decode(self.requests[rid], tokens)
            )
            cap = min(count, max(0, self._sawtooth_pair_prefill_budget - used))
            if self.num_prefill_lookahead and cap < count:
                return self._reserve_prefill_lookahead(request, start, cap)
            return cap
        if (
            not self._sawtooth_prefill_overlap_supported()
            or self._sawtooth_pair_budget_active
            or not self.sawtooth_split_prefill_tail
            # Preserve even-numbered heads across cohort boundaries.
            or not self._sawtooth_is_pair_head()
            # Preserve normal packing when this batch already contains work.
            # A tail inside a populated batch is not an isolated batch.
            or bool(scheduled)
            or count < 2
            or request.has_encoder_inputs
            or request.use_structured_output
            or request.resumable
            or self.sawtooth_request_ledger.has_split_tail(request.request_id)
        ):
            return count
        prefill_end = self._sawtooth_prefill_end(request)
        if start + count != prefill_end:
            return count

        # Include in-flight requests with unscheduled prefill: retirement can
        # make them eligible before this cohort's continuations are submitted.
        for other in self.running:
            if other is request or other.is_finished():
                continue
            other_end = self._sawtooth_prefill_lens.get(other.request_id, other.num_prompt_tokens)
            if other.num_computed_tokens + scheduled.get(other.request_id, 0) < other_end:
                self._sawtooth_tail_candidates[request.request_id] = False
                return count
        if (
            self._pause_state == PauseState.UNPAUSED
            and len(self.running) + self.num_waiting_for_streaming_input + int(request not in self.running)
            < self._sawtooth_worker_limit()
        ):
            for queue in (self.waiting, self.kv_holding_waiting):
                for other in queue:
                    if (
                        other is not request
                        and other.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
                        and not other.num_in_flight_tokens
                        and other.num_computed_tokens < other.num_prompt_tokens
                        and not (other.num_stale_output_tokens > 0 and not other.drop_stale_output)
                    ):
                        self._sawtooth_tail_candidates[request.request_id] = False
                        return count

        # Commit the marker only if allocation actually admits this request.
        self._sawtooth_tail_candidates[request.request_id] = True
        return (count + 1) // 2

    def _sawtooth_can_pack_prefill_tail(self, scheduled: dict[str, int]) -> bool:
        """Let a chunked prompt's tail share its unused budget with prefill."""
        if not self.sawtooth_enabled or not self.scheduler_config.enable_chunked_prefill:
            return False
        has_tail = False
        for request_id, count in scheduled.items():
            request = self.requests[request_id]
            start = request.num_computed_tokens
            end = self._sawtooth_prefill_lens.get(request_id, request.num_prompt_tokens)
            if start >= end:
                return False
            has_tail |= start > 0 and start + count == end
        return has_tail

    def _sawtooth_finishing_prefill(self, scheduled: dict[str, int]) -> bool:
        if (
            not self.sawtooth_enabled
            or not self.scheduler_config.enable_chunked_prefill
            or len(self.running) != 1
            or self.num_waiting_for_streaming_input
            or self.connector is not None
        ):
            return False
        request = self.running[0]
        if (
            request.max_tokens != 1
            or request.num_output_tokens
            or request.is_finished()
            or request.resumable
            or request.use_structured_output
        ):
            return False
        if scheduled:
            return (
                len(scheduled) == 1
                and request.request_id in scheduled
                and self._sawtooth_can_pack_prefill_tail(scheduled)
            )
        # A full tail leaves no room in its own batch. Its submitted head can
        # instead partner the next request's head in another logical batch.
        # This relaxes admission only; the allocator still owns A's live KV.
        end = self._sawtooth_prefill_lens.get(request.request_id, request.num_prompt_tokens)
        return self.sawtooth_request_ledger.has_enqueued_final_prefill(request.request_id, end)
