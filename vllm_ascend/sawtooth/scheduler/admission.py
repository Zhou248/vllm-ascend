# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Interleaved admission. Native scheduling owns allocation, queues and rollback."""

from vllm_ascend.sawtooth.config import SawtoothConfig
from vllm_ascend.sawtooth.protocol import SawtoothRequestLedger
from vllm_ascend.sawtooth.trace import admission_snapshot, get_sawtooth_schedule_trace

from .eligibility import Eligibility
from .prefill import Prefill


class SawtoothAdmission(Eligibility, Prefill):
    """Mixin over the upstream scheduler. Do not copy or shadow its live queues."""

    def _init_sawtooth(self, vllm_config):
        config = SawtoothConfig.from_vllm_config(vllm_config)
        self.sawtooth_enabled = config.enabled
        # Completed requests can still own a runner index until the async
        # successor retires. They are no longer counted in self.running.
        self._sawtooth_retiring: set[str] = set()
        self.sawtooth_native_decode_stagger = config.enabled and config.enable_native_decode_stagger
        # The engine supplies the number of free logical-batch slots before
        # admission. Direct scheduler callers retain ordinary batch sizing.
        self.sawtooth_available_batches = 1
        self.sawtooth_pipeline_capacity = 1
        self.sawtooth_split_prefill_tail = False
        self.sawtooth_pair_head: bool | None = None
        self._sawtooth_prefill_batches = 0
        self.sawtooth_balance_prefill_pairs = False
        self._sawtooth_pair_next_budget: int | None = None
        self._sawtooth_pair_candidate: int | None = None
        self._sawtooth_pair_budget_active = False
        self._sawtooth_pair_prefill_budget: int | None = None
        # Per-schedule decisions: split this tail, or reserve its other partner.
        self._sawtooth_tail_candidates: dict[str, bool] = {}
        self.sawtooth_allow_early_admission = False
        self.sawtooth_defer_dependent_decode = False
        self.sawtooth_native_spec_async = False
        self.sawtooth_spec_decode_only = False
        # Match V2's fixed prefill_len, including output replay after preemption.
        self._sawtooth_prefill_lens: dict[str, int] = {}
        self.sawtooth_request_ledger = SawtoothRequestLedger()

    def _init_sawtooth_graphs(self, vllm_config, speculative_config):
        self.sawtooth_spec_prefill_supported = bool(
            speculative_config is not None
            and speculative_config.method == "dspark"
            and not speculative_config.enable_adaptive_verification
            and not speculative_config.num_speculative_tokens_per_batch_size
        )
        self.pcp_world_size = getattr(self.parallel_config, "prefill_context_parallel_size", 1)

    def _sawtooth_admission(self, defer_prefills, token_budget, input_budget):
        defer_prefills = defer_prefills or self.sawtooth_spec_decode_only
        request_cap = self.max_num_running_reqs
        pair_budget = None
        spec_d_only = False
        pd_hold = None
        admission_trace = get_sawtooth_schedule_trace()
        admission = None
        if self.sawtooth_enabled and admission_trace.enabled:
            admission = admission_snapshot(self, request_cap, token_budget, defer_prefills)
        return defer_prefills, request_cap, pair_budget, spec_d_only, pd_hold, admission_trace, admission

    def _record_sawtooth_admission(self, scheduler_output, num_scheduled_tokens):
        for data in scheduler_output.scheduled_new_reqs:
            assert data.prefill_token_ids is not None
            self._sawtooth_prefill_lens[data.req_id] = len(data.prefill_token_ids)
        # Snapshot before advancing optimistic counters. The bool is copied
        # unchanged with every virtual-round SchedulerOutput replacement.
        scheduler_output.sawtooth_has_decode = any(
            self._sawtooth_is_decode(self.requests[rid], count) for rid, count in num_scheduled_tokens.items()
        )
        # Count accepted prefill heads, including packed batches, once.
        # Empty probes, decode and virtual continuations do not advance parity.
        has_prefill = any(
            not self._sawtooth_is_decode(self.requests[rid], count) for rid, count in num_scheduled_tokens.items()
        )
        if has_prefill:
            self._sawtooth_prefill_batches += 1
        scheduler_output.sawtooth_request_steps = {
            rid: self.sawtooth_request_ledger.admit(
                rid,
                self.requests[rid].num_computed_tokens,
                count,
                self.requests[rid].num_computed_tokens + count
                >= self.requests[rid].num_tokens + self.requests[rid].num_output_placeholders,
                split_tail=self._sawtooth_tail_candidates.get(rid, False),
                num_speculative_tokens=len(scheduler_output.scheduled_spec_decode_tokens.get(rid, ())),
                async_spec=bool(
                    self.sawtooth_native_spec_async
                    and self._sawtooth_is_decode(self.requests[rid], count)
                    and count == 1 + len(scheduler_output.scheduled_spec_decode_tokens.get(rid, ()))
                    and not self.requests[rid].use_structured_output
                    and not self.requests[rid].resumable
                ),
            )
            for rid, count in num_scheduled_tokens.items()
        }
