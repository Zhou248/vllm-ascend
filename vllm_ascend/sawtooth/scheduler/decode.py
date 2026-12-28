# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Graph-aware decode caps for plain and speculative requests."""

from vllm.config import VllmConfig
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.request import Request, RequestStatus


class Decode:
    def _spec_decode_graph_caps(self, config: VllmConfig) -> tuple[int, ...]:
        """Mirror uniform target graph dispatch. Sizes are local requests, not tokens."""
        from vllm.config.compilation import (
            CUDAGraphMode,
            decode_cudagraph_capture_max_tokens,
            decode_cudagraph_capture_shapes,
        )

        cc = config.compilation_config
        q = self.num_spec_tokens + 1
        if cc.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY:
            return ()
        shapes = decode_cudagraph_capture_shapes(
            cc.decode_cudagraph_capture_request_sizes or (),
            config.get_decode_cudagraph_query_lens(q),
            decode_cudagraph_capture_max_tokens(cc),
        )
        limit = min(
            self.max_num_running_reqs,
            self.max_num_scheduled_tokens // q,
            self.scheduler_config.max_num_batched_tokens // q,
        )
        return tuple(
            sorted({min(local * self.pcp_world_size, limit) for local, width in shapes if width == q and limit > 0})
        )

    def _phase_decode_cap(self, cap: int, budget: int, *, in_window: bool) -> int:
        """Restrict only a confirmed D head. Never issue or move a scheduled row."""
        if (
            not self.sawtooth_enabled
            or not self.sawtooth_native_spec_async
            or not self.sawtooth_native_decode_stagger
            or self.decode_stagger != 2
            or self.sawtooth_pair_head is not True
            or self.sawtooth_pipeline_capacity < 3
            or self.pcp_world_size <= 1
            # Same frozen-cohort condition as PairEngine._schedule. An
            # already issued head still needs a real slot, never invented here.
            or (
                self.sawtooth_available_batches < 2
                and not (in_window and self.sawtooth_available_batches == 1 and self.sawtooth_split_prefill_tail)
            )
            or self.parallel_config.pipeline_parallel_size != 2
            or self.parallel_config.data_parallel_size != 1
            or not self.sawtooth_spec_prefill_supported
            or not self._decode_graph_caps
            or self.num_prefill_lookahead != 1
            or self.sawtooth_spec_decode_only
            or self._pause_state != PauseState.UNPAUSED
            or self.policy != SchedulingPolicy.FCFS
            or self.kv_holding_waiting
            or self.async_kv_waiting
            or self.num_waiting_for_streaming_input
            or self._inflight_prefills
            or self.connector is not None
            or self.ec_connector is not None
            or self.lora_config is not None
            or self.cache_aware_window
            or self.aux_output_connector is not None
            or self.local_prefill_interval != 1
            or self.scheduler_config.long_prefill_token_threshold
            or getattr(self, "_pd_next", None) is not None
            or bool(self.waiting) != in_window
            or (in_window and self._replay_reason != "use_ready_decode")
            or (not in_window and self.sawtooth_defer_dependent_decode)
        ):
            return cap
        n = len(self.running)
        pcp = self.pcp_world_size
        width = self.num_spec_tokens + 1
        if n < 2 * pcp or cap < pcp or n > 2 * self._decode_graph_caps[-1]:
            return cap
        step = self.current_step
        ready = sum(r.next_decode_eligible_step <= step for r in self.running)
        if ready <= (n + 1) // 2 or (in_window and n - ready < pcp):
            return cap
        from vllm_ascend.sawtooth.scheduler.cost import plan as phase_pair_plan

        target = phase_pair_plan(
            self._decode_graph_caps,
            pcp,
            width,
            n,
            ready,
            cap,
            self._phase_measured_cost,
        )
        if target is None or target >= cap or max(target, n - target) * width > budget:
            return cap
        # No partner spill outside a refill window. Native cadence and
        # rollback remain authoritative; never shrink a previously issued head.
        if not in_window and n - target > self._decode_graph_pair_cap(n):
            return cap
        found = 0
        for req in self.running:
            due = req.next_decode_eligible_step
            if (
                req.status != RequestStatus.RUNNING
                or req.is_finished()
                or req.is_prefill_chunk
                or req.use_structured_output
                or req.resumable
                or req.has_encoder_inputs
                or req.mm_features
                or req.num_stale_output_tokens
                or not self._sawtooth_is_decode(req, 1)
                or due not in (step, step + 1)
                or len(req.spec_token_ids) != width - 1
                or req.num_tokens_with_spec + req.num_output_placeholders - req.num_computed_tokens != width
                or req.num_computed_tokens + width >= self.max_model_len
                or req.num_computed_tokens + width - req.num_output_placeholders
                >= req.num_prompt_tokens + req.max_tokens
                or self.sawtooth_request_ledger.has_split_tail(req.request_id)
            ):
                return cap
            if req.num_in_flight_tokens or req.num_output_placeholders:
                if (
                    req.num_in_flight_tokens != width
                    or req.num_output_placeholders != width
                    or not self.sawtooth_allow_early_admission
                    or not self.sawtooth_request_ledger.can_overlap_spec(req.request_id)
                ):
                    return cap
            if due == step:
                if self._sawtooth_running_tokens(req, step) != width:
                    return cap
                found += 1
        if found != ready:
            return cap
        return target

    def _spec_pair_admission(self, live: list[Request]) -> int:
        # Size only new admissions, never move issued rows across broadcast
        # slots. The second cohort still passes the normal stagger/lease checks.
        n = len(live)
        half = (n + 1) // 2
        cap = self._decode_graph_pair_cap(n)
        from bisect import bisect_left

        tiers = self._decode_graph_caps
        if not tiers or half > tiers[-1]:
            return half
        high = tiers[bisect_left(tiers, half)]
        if cap == half == high:
            return half
        q = self.num_spec_tokens + 1
        if (
            self.sawtooth_pipeline_capacity < 3
            or not self.sawtooth_spec_prefill_supported
            or self.async_kv_waiting
            or self.num_waiting_for_streaming_input
            or self.connector is not None
            or self.ec_connector is not None
            or self.lora_config is not None
            or self.policy != SchedulingPolicy.FCFS
            or self._pause_state != PauseState.UNPAUSED
            or any(
                r.is_prefill_chunk
                or r.num_stale_output_tokens
                or r.has_encoder_inputs
                or r.mm_features
                or len(r.spec_token_ids) != q - 1
                or r.num_tokens_with_spec + r.num_output_placeholders - r.num_computed_tokens != q
                or r.num_computed_tokens + q >= self.max_model_len
                or r.num_computed_tokens + q - r.num_output_placeholders >= r.num_prompt_tokens + r.max_tokens
                for r in live
            )
        ):
            return half
        # A ceiling alone cannot shrink an existing stagger. At a
        # pair boundary, use the smaller graph first if both current cohorts
        # would otherwise pad to the larger graph. Do not edit an issued
        # SchedulerOutput, draft state, order, or the eligibility clock.
        small = n - cap
        step = self.current_step
        ready = sum(r.next_decode_eligible_step <= step for r in live)
        # Preserve an existing unequal partner if it fits the very
        # same graph capacities. Avoid spilling its last row to a third head.
        if self.sawtooth_pair_head is False and cap < ready <= min(high, n - self.pcp_world_size):
            return ready
        if (
            self.sawtooth_pair_head is True
            and not self.sawtooth_defer_dependent_decode
            and not self.sawtooth_spec_decode_only
            and not self.cache_aware_window
            and self.aux_output_connector is None
            and self.local_prefill_interval == 1
            and len(live) == len(self.running)
        ):
            if small < ready < cap and all(
                r.next_decode_eligible_step in (step, step + 1)
                and r.status == RequestStatus.RUNNING
                and (
                    r.next_decode_eligible_step > step
                    or (
                        self._sawtooth_running_tokens(r, step) == q
                        and (
                            (not r.num_in_flight_tokens and not r.num_output_placeholders)
                            or (
                                # Limit fresh admissions only. The one active producer
                                # must already own a full-width enqueued tail. Existing
                                # rollback and live-generation guards still apply.
                                self.sawtooth_allow_early_admission
                                and r.num_in_flight_tokens == r.num_output_placeholders == q
                                and self.sawtooth_request_ledger.can_overlap_spec(r.request_id)
                            )
                        )
                    )
                )
                for r in live
            ):
                # The partner sees the ordinary FCFS queue, including all
                # skipped rows. No second reduction for an overdue request.
                return small
        return cap

    def _decode_graph_pair_cap(self, n: int) -> int:
        """Minimize total padded rows without increasing the larger graph.

        Only cap new admissions. If multiple splits use the same graphs,
        prefer the smallest imbalance. Never defer a request to fill a graph.
        """
        from bisect import bisect_left

        half = (n + 1) // 2
        tiers = self._decode_graph_caps
        if not tiers or n < 2 * self.pcp_world_size or half > tiers[-1]:
            return half
        large = tiers[bisect_left(tiers, half)]
        small = tiers[bisect_left(tiers, max(self.pcp_world_size, n - large))]
        return max(half, n - small)

    def _plain_decode_pair_cap(self, cap: int, budget: int) -> int:
        """Limit only new PP2 admissions. Never split an issued SchedulerOutput."""
        n = len(self.running)
        target = self._decode_graph_pair_cap(n)
        if (
            n < 2 * self.pcp_world_size
            or target >= cap
            or budget < n
            or self.sawtooth_pipeline_capacity < 3
            or self.sawtooth_pair_head is None
            or self._pause_state != PauseState.UNPAUSED
            or self.waiting
            or self.kv_holding_waiting
            or self.async_kv_waiting
            or self.num_waiting_for_streaming_input
            or self.sawtooth_defer_dependent_decode
            or self.sawtooth_spec_decode_only
            or self.num_spec_tokens
            or self.connector is not None
            or self.ec_connector is not None
            or self.lora_config is not None
            or self.policy != SchedulingPolicy.FCFS
        ):
            return cap

        step = self.current_step
        # Steady state: stagger alone bounds this head. Avoid a second
        # eligibility/ledger walk when the cap cannot change the selection.
        if sum(r.next_decode_eligible_step > step for r in self.running) >= n - target:
            return cap

        # Keep FCFS and native stagger. A row held back at step t can join
        # the previous cohort at t+1. Restore ordinary admission if overdue.
        for req in self.running:
            due = req.next_decode_eligible_step
            if (
                req.is_finished()
                or req.is_prefill_chunk
                or not self._sawtooth_is_decode(req, 1)
                or req.use_structured_output
                or req.resumable
                or req.has_encoder_inputs
                or req.mm_features
                or req.num_stale_output_tokens
                or req.num_in_flight_tokens > 1
                or (req.num_tokens_with_spec + req.num_output_placeholders - req.num_computed_tokens != 1)
                or req.num_computed_tokens + 1 >= self.max_model_len
                or req.num_computed_tokens + 2 - req.num_output_placeholders >= req.num_prompt_tokens + req.max_tokens
                or due > step + 1
                or due < step
            ):
                return cap
            # For a second head, its partner cannot be due yet. Both tails
            # must be enqueued before the engine admits the next pair.
            if (
                req.num_in_flight_tokens
                and (self.sawtooth_pair_head or due <= step)
                and not self.sawtooth_can_schedule(req)
            ):
                return cap
        return target

    def _sawtooth_request_cap(self, defer_prefills: bool) -> int:
        """Leave independent requests for the other free pipeline slots.

        Count only waiting requests that can fit in the remaining request
        capacity. An arbitrarily large backlog must not turn a full running
        set back into one batch. This is a request cap, not a token cap: long
        prefill chunks retain the configured token budget.
        """
        if self.sawtooth_enabled and self.sawtooth_pipeline_capacity > 1:
            live = [request for request in self.running if not request.is_finished()]
            if (
                live
                and not (self.waiting or self.kv_holding_waiting)
                and all(self._sawtooth_is_decode(request, 1) for request in live)
            ):
                # Two staggered decode microbatches share the live requests.
                # Keep all three physical slots, including the wrap consumer.
                # Never count an ineligible request as runnable or wait for it.
                if (
                    self.sawtooth_native_spec_async
                    and self.sawtooth_native_decode_stagger
                    and self.decode_stagger == 2
                    and self.parallel_config.pipeline_parallel_size == 2
                    and self.pcp_world_size > 1
                    and len(live) >= 2 * self.pcp_world_size
                    and not any(r.use_structured_output or r.resumable for r in live)
                ):
                    return min(self.max_num_running_reqs, self._spec_pair_admission(live))
                return self.max_num_running_reqs
        if self.sawtooth_spec_decode_only:
            return self.max_num_running_reqs
        slots = self.sawtooth_available_batches
        if not self.sawtooth_enabled or slots <= 1:
            return self.max_num_running_reqs

        eligible = 0
        has_decode = False
        has_prefill = False
        for request, count in self._sawtooth_running_candidates(self.current_step, defer_prefills=defer_prefills):
            is_decode = self._sawtooth_is_decode(request, count)
            has_decode |= is_decode
            has_prefill |= not is_decode
            eligible += 1

        waiting_capacity = max(
            0,
            self._sawtooth_worker_limit() - len(self.running) - self.num_waiting_for_streaming_input,
        )
        for queue in (self.kv_holding_waiting, self.waiting):
            if waiting_capacity == 0:
                break
            for request in queue:
                if waiting_capacity == 0:
                    break
                if not self._sawtooth_waiter_ready(request) or (
                    defer_prefills and request.num_computed_tokens < request.num_tokens - 1
                ):
                    continue
                has_prefill = True
                eligible += 1
                waiting_capacity -= 1

        # Cohort splitting must not leave ready P/D apart while token budget
        # remains. Pure workloads retain their pipeline batching policy.
        if has_decode and has_prefill:
            return self.max_num_running_reqs

        # A blocked waiter can become ready during the regular admission loop.
        # Keep that opportunity even when the initial estimate was zero.
        slots = max(1, slots)
        return max(1, (eligible + slots - 1) // slots)
