# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Safe prefill cuts and one-step decode handoff forecasts."""

from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.request import RequestStatus


class Handoff:
    def _sawtooth_pd_cut(self, first, total, limit, ready, ends):
        """Move the P cut only if fewer next-step decode rows would be skewed."""
        from bisect import bisect_right

        # A sample on head t can next decode at t+2. Those due on t+1
        # contribute to t+3 instead. A pending sample is never made eligible.
        partner = 0
        width = self.num_spec_tokens + 1
        for req in self.running:
            if not self._sawtooth_is_decode(req, 1):
                continue
            due = req.next_decode_eligible_step
            if self.num_spec_tokens and (
                req.num_in_flight_tokens
                or req.num_output_placeholders
                or len(req.spec_token_ids) != self.num_spec_tokens
                or req.num_tokens + width >= req.num_prompt_tokens + req.max_tokens
                or req.num_computed_tokens + width >= self.max_model_len
            ):
                # No prediction across an unresolved acceptance or a short tail.
                return first
            if (
                req.is_finished()
                or req.num_stale_output_tokens
                or req.use_structured_output
                or req.resumable
                or req.has_encoder_inputs
                or req.mm_features
                or req.num_computed_tokens + 2 >= self.max_model_len
                or req.num_tokens + req.num_output_placeholders - req.num_computed_tokens != 1
                or req.num_tokens + req.num_output_placeholders + 1 >= req.num_prompt_tokens + req.max_tokens
                or due not in (self.current_step, self.current_step + 1)
                or (due == self.current_step and req.num_in_flight_tokens)
            ):
                return first
            partner += int(due > self.current_step)

        # 'limit' already excludes all currently ready D rows. Do not borrow
        # a row from D on either head, nor reduce the total prompt budget.
        stripe = 2 * self.pcp_world_size
        shift = first // 8
        partner_limit = limit + width * (ready - partner)
        low = max(stripe, first - shift, total - partner_limit)
        high = min(limit, first + shift, total - stripe)
        if low >= high or not low <= first <= high:
            return first
        count = bisect_right(ends, total)
        if not count:
            return first
        at = bisect_right(ends, first)
        delta = ready - partner + 2 * at - count
        if abs(delta) <= 1:
            return first

        # Consider only FCFS prefix boundaries. Never strand a newly split
        # prompt in the replay window or create a sub-stripe piece.
        best, skew = first, abs(delta)
        for i in range(count + 1):
            diff = abs(ready - partner + 2 * i - count)
            if diff >= skew:
                continue
            left = ends[i - 1] if i else 0
            right = ends[i] if i < count else total
            if i > at:
                cut = left
            else:
                # Prefer an existing boundary. If it is too far away, retain
                # enough of this prompt for a useful partner chunk.
                cut = left if low <= left else right - max(stripe, self.block_size)
                if cut != left and cut - left < self.prefix_replay_tokens + stripe:
                    continue
            if low <= cut <= high and left <= cut < right:
                best, skew = cut, diff
        return best

    def _sawtooth_pd_enabled(self):
        return (
            self._balance_plain_decode
            and getattr(self, "decode_stagger", 1) == 2
            and self.sawtooth_pipeline_capacity >= 3
            and self.sawtooth_pair_head is not None
            and self._pause_state == PauseState.UNPAUSED
            and not self.num_spec_tokens
            and not self.sawtooth_spec_decode_only
            and not self.num_waiting_for_streaming_input
            and not self.kv_holding_waiting
            and not self.async_kv_waiting
            and not self.cache_aware_window
            and self.local_prefill_interval == 1
            and self.aux_output_connector is None
            and self.policy == SchedulingPolicy.FCFS
            and not self.scheduler_config.long_prefill_token_threshold
            and self._sawtooth_chunk_admission_enabled()
            and len(self.running) + len(self.waiting) >= 2 * self.pcp_world_size
        )

    def _sawtooth_pd_handoff(self, step):
        """Forecast the first two pure heads after the last actual P, once.

        In mixed batches, dependent D waits behind independent P. On exit
        there can be three cohorts: overdue, due now, and due next step.
        Only an ordinary, newly due D may yield one admission to the partner.
        """
        if self.waiting or not self._sawtooth_pd_enabled():
            return None
        fingerprint, flexible = [], []
        ready = 0
        for r in self.running:
            due = r.next_decode_eligible_step
            state = self.sawtooth_request_ledger.requests.get(r.request_id)
            if (
                state is None
                or r.status != RequestStatus.RUNNING
                or r.is_prefill_chunk
                or not self._sawtooth_is_decode(r, 1)
                or r.is_finished()
                or r.num_stale_output_tokens
                or r.use_structured_output
                or r.resumable
                or r.has_encoder_inputs
                or r.mm_features
                or r.num_computed_tokens + 2 >= self.max_model_len
                or r.num_tokens + r.num_output_placeholders - r.num_computed_tokens != 1
                or r.num_tokens + r.num_output_placeholders + 1 >= r.num_prompt_tokens + r.max_tokens
                or not step - 1 <= due <= step + 1
            ):
                return None
            fingerprint.append((r.request_id, state.generation, r.num_computed_tokens, due))
            # The previous mixed head can leave independent rows one step
            # overdue. Keep every such row and every new first-D row eligible.
            if due <= step:
                ready += 1
                if (
                    due == step
                    and r.num_in_flight_tokens <= 1
                    and (r.num_computed_tokens > self._sawtooth_prefill_end(r))
                ):
                    flexible.append(r.request_id)

        excess = ready - self._decode_graph_pair_cap(len(fingerprint))
        if excess <= 0 or excess > len(flexible):
            return None
        return step, fingerprint, frozenset(flexible[-excess:])

    def _sawtooth_pd_apply(self, cap, budget):
        """Single-use hint. Revalidate at admission, never change request state."""
        hint, self._pd_next = self._pd_next, None
        n = len(self.running)
        if (
            hint[0] != self.current_step
            or self.sawtooth_defer_dependent_decode
            or cap < n
            or budget < n
            or n != len(hint[1])
            or hint != self._sawtooth_pd_handoff(self.current_step)
        ):
            return None
        kv = self.kv_cache_manager
        free = kv.block_pool.get_num_free_blocks() - kv.watermark_blocks
        for r in self.running:
            if r.next_decode_eligible_step > self.current_step:
                continue
            if self._sawtooth_running_tokens(r, self.current_step) != 1:
                return None
            start = r.num_computed_tokens
            free -= self._sawtooth_required_blocks(r, start, start + 1, kv.empty_kv_cache_blocks.blocks)
            if free < 0:
                return None
        return hint[2]
