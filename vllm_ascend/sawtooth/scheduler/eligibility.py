# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Request eligibility, pipeline dependencies and local KV limits."""

from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.request import Request, RequestStatus


class Eligibility:
    def sawtooth_can_schedule(self, request: Request) -> bool:
        if not request.num_in_flight_tokens:
            return True
        # A PP2 verification successor may share a prompt batch only after
        # its full-width producer's tail has entered the FIFO. Keep the
        # producer event, token lease and the worker position snapshot.
        pd_successor = (
            self.sawtooth_defer_dependent_decode
            and not self.sawtooth_spec_decode_only
            and self.sawtooth_native_spec_async
            and self.sawtooth_native_decode_stagger
            and self.sawtooth_allow_early_admission
            and self.decode_stagger == 2
            and self.parallel_config.pipeline_parallel_size == 2
            and self.pcp_world_size > 1
            and self.num_spec_tokens > 0
            and request.num_in_flight_tokens == self.num_spec_tokens + 1
            and request.num_output_placeholders == self.num_spec_tokens + 1
            and len(request.spec_token_ids) == self.num_spec_tokens
            and self.current_step >= request.next_decode_eligible_step
            and self._sawtooth_is_decode(request, 1)
            and not request.is_prefill_chunk
            and not request.use_structured_output
            and not request.resumable
            and not request.mm_features
            and not request.num_stale_output_tokens
            and self.sawtooth_request_ledger.can_overlap_spec(request.request_id)
        )
        # Verification can shorten the prior interval. The opt-in async path
        # retains an exact successor lease and rebases only rejected suffixes;
        # other speculative paths still require host acceptance first.
        if self.num_spec_tokens and not (
            self.sawtooth_request_ledger.can_overlap_prefill(request.request_id)
            or (
                self.sawtooth_native_spec_async
                and self._sawtooth_is_decode(request, 1)
                and (
                    self.sawtooth_spec_decode_only
                    or pd_successor
                    or (
                        not self.waiting
                        and not self.kv_holding_waiting
                        and all(self._sawtooth_is_decode(req, 1) for req in self.running)
                    )
                )
                and self.sawtooth_request_ledger.can_overlap_spec(request.request_id)
            )
        ):
            return False
        if (
            self.sawtooth_defer_dependent_decode and not pd_successor and not self.sawtooth_spec_decode_only
        ) and self._sawtooth_is_decode(request, 1):
            # A pending sampled token must not gate an otherwise ready P batch.
            return False
        return bool(
            (
                self.sawtooth_allow_early_admission
                or self.sawtooth_request_ledger.can_overlap_prefill(request.request_id)
            )
            and not request.is_finished()
            and not request.use_structured_output
            and not request.resumable
            and self.sawtooth_request_ledger.can_advance(request.request_id)
        )

    def sawtooth_mark_head_enqueued(self, output: SchedulerOutput) -> None:
        for step in (output.sawtooth_request_steps or {}).values():
            self.sawtooth_request_ledger.mark_head_enqueued(step)

    def sawtooth_mark_tail_enqueued(self, output: SchedulerOutput) -> None:
        for step in (output.sawtooth_request_steps or {}).values():
            self.sawtooth_request_ledger.mark_tail_enqueued(step)

    def _sawtooth_running_tokens(self, request: Request, step: int) -> int:
        """Pure admission guards shared by lookahead and actual scheduling.

        KV/encoder allocation and waiting-status promotion remain exclusively
        in schedule(); a positive result is a candidate, not a resource promise.
        """
        if (
            self._pause_state == PauseState.PAUSED_ALL
            or request.is_finished()
            or (self.sawtooth_spec_decode_only and not self._sawtooth_is_decode(request, 1))
            or step < request.next_decode_eligible_step
            or not self.sawtooth_can_schedule(request)
            or request.num_computed_tokens >= self.max_model_len - self.num_sampled_tokens_per_step
            or (
                request.num_output_placeholders > 0
                and request.num_computed_tokens + 2 - request.num_output_placeholders
                >= request.num_prompt_tokens + request.max_tokens
            )
        ):
            return 0
        return max(
            0,
            request.num_tokens_with_spec + request.num_output_placeholders - request.num_computed_tokens,
        )

    def _sawtooth_is_decode(self, request: Request, num_tokens: int) -> bool:
        # The fallback supports old direct fixtures. Real V2 admissions always
        # snapshot the worker boundary in _update_after_schedule below.
        prefill_len = self._sawtooth_prefill_lens.get(request.request_id, request.num_prompt_tokens)
        return 0 < num_tokens <= 1 + self.num_spec_tokens and request.num_computed_tokens >= prefill_len

    def _sawtooth_running_candidates(self, step: int, *, defer_prefills: bool = False):
        for request in self.running:
            count = self._sawtooth_running_tokens(request, step)
            if count and not (defer_prefills and request.is_prefill_chunk):
                yield request, count

    def sawtooth_has_decode_candidate(self) -> bool:
        """Read-only hint for the next schedule call, never allocate or promote."""
        return self.sawtooth_enabled and any(
            self._sawtooth_is_decode(request, count)
            for request, count in self._sawtooth_running_candidates(self.current_step + 1)
        )

    def _sawtooth_waiter_ready(self, request: Request) -> bool:
        """Readiness hint only; native admission owns promotion and KV updates."""
        if request.num_in_flight_tokens or (request.num_stale_output_tokens > 0 and not request.drop_stale_output):
            return False
        if request.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED):
            return True
        if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
            return request.request_id in self.finished_recving_kv_req_ids
        if request.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR:
            structured = request.structured_output_request
            grammar = structured.grammar if structured is not None else None
            return grammar is not None and not isinstance(grammar, Exception)
        return False

    def _sawtooth_worker_limit(self) -> int:
        return self.max_num_running_reqs - len(self._sawtooth_retiring)

    def sawtooth_has_prefill_candidate(self, *, require_eligible: bool = False) -> bool:
        """A waiting P may still be blocked; one native admission may try it."""
        if not self.sawtooth_enabled:
            return False
        if self._pause_state == PauseState.PAUSED_ALL:
            return False
        if self._pause_state == PauseState.UNPAUSED:
            if not require_eligible and (self.waiting or self.kv_holding_waiting):
                return True
            if require_eligible and (
                len(self.running) + self.num_waiting_for_streaming_input < self._sawtooth_worker_limit()
            ):
                for queue in (self.waiting, self.kv_holding_waiting):
                    if any(self._sawtooth_waiter_ready(request) for request in queue):
                        return True
        # Checking whether P exists need not probe every D lease (each
        # full-width successor can otherwise rescan the whole running list).
        # Match _sawtooth_running_tokens exactly for positive candidate sizes.
        if self.num_spec_tokens and self.sawtooth_native_spec_async:
            for request in self.running:
                count = request.num_tokens_with_spec + request.num_output_placeholders - request.num_computed_tokens
                if count > 0 and not self._sawtooth_is_decode(request, count):
                    if self._sawtooth_running_tokens(request, self.current_step + 1):
                        return True
            return False
        return any(
            not self._sawtooth_is_decode(request, count)
            for request, count in self._sawtooth_running_candidates(self.current_step + 1)
        )

    def _sawtooth_is_pair_head(self) -> bool:
        if self.sawtooth_pair_head is not None:
            return self.sawtooth_pair_head
        return self._sawtooth_prefill_batches % 2 == 0

    def _sawtooth_prefill_overlap_supported(self, *, pair: bool = False) -> bool:
        """Shared prerequisites; each admission policy keeps its own guards."""
        return (
            self.sawtooth_enabled
            and self.sawtooth_request_ledger.allow_prefill_overlap
            and self.scheduler_config.enable_chunked_prefill
            and not self.need_mamba_block_aligned_split
            # A fixed DSpark drafter reads only the next known prompt token.
            # Scope this exception to pair planning, never to KV reclamation.
            and (
                not self.num_prefill_lookahead
                or (
                    pair
                    and self.sawtooth_spec_prefill_supported
                    and self.num_prefill_lookahead == 1
                    and self.num_spec_tokens > 0
                    and self.parallel_config.pipeline_parallel_size == 2
                    and self.parallel_config.data_parallel_size == 1
                    and self.sawtooth_pair_head is not None
                    and self.policy == SchedulingPolicy.FCFS
                    and not self.cache_aware_window
                    and self.local_prefill_interval == 1
                    and self.aux_output_connector is None
                )
            )
            and (not self.num_spec_tokens or self.sawtooth_spec_prefill_supported)
            and self.connector is None
        )

    def _sawtooth_chunk_admission_enabled(self) -> bool:
        return (
            self._sawtooth_prefill_overlap_supported()
            and self.sawtooth_balance_prefill_pairs
            and not self.scheduler_reserve_full_isl
            and ((not self.num_lookahead_tokens and not self.num_spec_tokens) or self.sawtooth_spec_prefill_supported)
            and self.ec_connector is None
            and self.lora_config is None
        )

    def _sawtooth_required_blocks(self, request: Request, start: int, end: int, blocks, **kwargs) -> int:
        """Use the allocator's geometry for read-only admission estimates."""
        return self.kv_cache_manager.coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=min(end + self.num_lookahead_tokens, self.max_model_len),
            new_computed_blocks=blocks,
            num_encoder_tokens=0,
            total_computed_tokens=start,
            num_local_computed_tokens=start,
            num_tokens_main_model=end,
            prefill_end=max(request.num_prompt_tokens, request.num_tokens - 1),
            **kwargs,
        )

    def _sawtooth_chunk_kv_limit(self, request: Request, start: int, count: int, blocks, free: int) -> int:
        """Find a fitting chunk with the allocator's block geometry."""

        def fits(tokens: int) -> bool:
            return self._sawtooth_required_blocks(request, start, start + tokens, blocks) <= free

        if free < 0:
            return 0
        if fits(count):
            return count
        # Verification/padded APC tails must retain their complete query width.
        if self.num_spec_tokens and (
            start >= self._sawtooth_prefill_end(request) or start + count > self._sawtooth_prefill_end(request)
        ):
            return 0
        low, high = 0, count
        while low < high:
            mid = (low + high + 1) // 2
            if fits(mid):
                low = mid
            else:
                high = mid - 1
        return low

    def _sawtooth_prefill_end(self, request: Request) -> int:
        if request.status == RequestStatus.RUNNING:
            return self._sawtooth_prefill_lens.get(request.request_id, request.num_prompt_tokens)
        # A resumed V2 worker receives all known tokens, including old outputs.
        return request.num_tokens
