# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Interleaved admission. Native scheduling owns allocation, queues and rollback."""

from vllm_ascend.sawtooth.config import SawtoothConfig, is_sawtooth_enabled
from vllm_ascend.sawtooth.protocol import SawtoothRequestLedger
from vllm_ascend.sawtooth.trace import admission_snapshot, get_sawtooth_schedule_trace

from .decode import Decode
from .eligibility import Eligibility
from .handoff import Handoff
from .prefill import Prefill


class SawtoothAdmission(Eligibility, Handoff, Prefill, Decode):
    """Mixin over the upstream scheduler. Do not copy or shadow its live queues."""

    def _init_sawtooth(self, vllm_config):
        self.sawtooth_enabled = is_sawtooth_enabled(vllm_config)
        # Completed requests can still own a runner index until the async
        # successor retires. They are no longer counted in self.running.
        self._sawtooth_retiring: set[str] = set()
        self.sawtooth_native_decode_stagger = (
            self.sawtooth_enabled and SawtoothConfig.from_vllm_config(vllm_config).enable_native_decode_stagger
        )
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
        self.num_spec_tokens = vllm_config.num_speculative_tokens
        self._balance_plain_decode = (
            self.sawtooth_native_decode_stagger
            and speculative_config is None
            and self.parallel_config.pipeline_parallel_size == 2
            and self.parallel_config.data_parallel_size == 1
            and self.pcp_world_size > 1
            and SawtoothConfig.from_vllm_config(vllm_config).enable_round_slot_scheduling
        )
        self._decode_graph_caps = ()
        self._phase_measured_cost = (
            self.sawtooth_enabled
            and self.sawtooth_spec_prefill_supported
            and getattr(getattr(vllm_config.model_config, "hf_text_config", None), "num_hidden_layers", None) == 40
            and SawtoothConfig.from_vllm_config(vllm_config).layer_boundaries == (0, 10, 20, 32, 40)
        )
        if self._balance_plain_decode and self.parallel_config.pcp_shard_decode_requests:
            sizes = vllm_config.compilation_config.cudagraph_capture_sizes or ()
            if not vllm_config.model_config.enforce_eager:
                # One query row per request, decoded on one PCP owner.
                self._decode_graph_caps = tuple(
                    sorted({min(rows * self.pcp_world_size, self.max_num_running_reqs) for rows in sizes if rows > 0})
                )
        elif (
            self.sawtooth_native_decode_stagger
            and self.sawtooth_spec_prefill_supported
            and self.parallel_config.pipeline_parallel_size == 2
            and self.parallel_config.data_parallel_size == 1
            and self.pcp_world_size > 1
            and self.parallel_config.pcp_shard_decode_requests
            and not vllm_config.model_config.enforce_eager
            and SawtoothConfig.from_vllm_config(vllm_config).enable_round_slot_scheduling
        ):
            self._decode_graph_caps = self._spec_decode_graph_caps(vllm_config)

    def _sawtooth_admission(self, defer_prefills, token_budget, input_budget):
        defer_prefills = defer_prefills or self.sawtooth_spec_decode_only
        request_cap = self._sawtooth_request_cap(defer_prefills)
        pair_budget = None if defer_prefills else self._sawtooth_pair_budget(min(token_budget, input_budget))
        spec_d_only = bool(self.num_spec_tokens and self.num_prefill_lookahead and pair_budget == 0)
        self._replay_defer = defer_prefills
        if pair_budget is not None:
            self._sawtooth_pair_prefill_budget = pair_budget
            if not spec_d_only:
                request_cap = self.max_num_running_reqs
            self._sawtooth_pair_budget_active = True

        # The request cap was estimated before the refill forecast. A waiting
        # prompt is compatible with a confirmed D/D window, never with a
        # speculative forecast alone. Keep the original cap for mixed work.
        if (
            self.num_spec_tokens
            and not defer_prefills
            and self.sawtooth_pair_head is True
            and (
                (spec_d_only and self._replay_reason == "use_ready_decode")
                or (not self.waiting and pair_budget is None)
            )
        ):
            request_cap = self._phase_decode_cap(request_cap, min(token_budget, input_budget), in_window=spec_d_only)

        # A zero prefill budget for the partner used to lift the request cap.
        # Keep the prefill policy intact and constrain only plain decode here.
        if self._balance_plain_decode and getattr(self, "decode_stagger", 1) == 2 and not defer_prefills:
            request_cap = self._plain_decode_pair_cap(request_cap, min(token_budget, input_budget))

        pd_hold = None
        if getattr(self, "_pd_next", None) is not None:
            if defer_prefills:
                self._pd_next = None
            else:
                pd_hold = self._sawtooth_pd_apply(request_cap, min(token_budget, input_budget))

        admission_trace = get_sawtooth_schedule_trace()
        admission = None
        if self.sawtooth_enabled and admission_trace.enabled:
            admission = admission_snapshot(
                self,
                request_cap,
                token_budget,
                defer_prefills,
            )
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
        if num_scheduled_tokens and (self.sawtooth_pair_head is not None or has_prefill):
            # Publish a plan only after successful admission. Empty probes
            # do not consume the partner budget or advance pair parity.
            if self._sawtooth_is_pair_head() and not has_prefill and self.sawtooth_balance_prefill_pairs:
                # 纯 D 开头时，第二块只允许已就绪的 D，不拆小 P 凑对。
                # 这里限制的是 P 预算，D 仍按原依赖和 token 预算准入。
                # 无可用 D 则空调度，推进本批；P 留到下一对重新算预算。
                self._sawtooth_pair_next_budget = 0
            else:
                self._sawtooth_pair_next_budget = (
                    self._sawtooth_pair_candidate
                    if self._sawtooth_is_pair_head() and has_prefill and self._sawtooth_pair_budget_active
                    else None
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
