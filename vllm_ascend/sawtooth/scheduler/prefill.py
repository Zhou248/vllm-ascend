# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill pair budgeting, refill windows and tail admission."""

from vllm.v1.core.sched.interface import PauseState
from vllm.v1.request import Request, RequestStatus


class Prefill:
    def _sawtooth_split_tail_tokens(self, request: Request, start: int, count: int, scheduled: dict[str, int]) -> int:
        """Split only an odd final prefill batch with no live partner."""
        if self.num_spec_tokens and (
            start >= self._sawtooth_prefill_end(request) or start + count > self._sawtooth_prefill_end(request)
        ):
            return count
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
