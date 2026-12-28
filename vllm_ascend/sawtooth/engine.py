# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded interleaved PP dispatch without re-scheduling virtual rounds."""

from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any

from vllm_ascend.sawtooth.config import get_sawtooth_plan
from vllm_ascend.sawtooth.decode_split import split_decode_output
from vllm_ascend.sawtooth.input_plan import build_cpu_input_plan
from vllm_ascend.sawtooth.protocol import (
    SawtoothExecution,
    SawtoothRoundCompleted,
    SawtoothRoundSubmitted,
)
from vllm_ascend.sawtooth.trace import (
    command_context,
    get_sawtooth_schedule_trace,
    get_sawtooth_trace,
)


@dataclass
class LogicalBatch:
    batch_id: int
    slot_id: int
    generation: int
    scheduler_output: Any
    next_round: int = 1
    exec_future: Any = None
    terminal_future: Any = None
    command_futures: list = field(default_factory=list)


class SawtoothEngine:
    def __init__(self, core):
        self.core = core
        self.trace = get_sawtooth_trace()
        config = core.vllm_config
        self.plan = get_sawtooth_plan(config, config.model_config.hf_text_config.num_hidden_layers)
        assert self.plan is not None
        core.scheduler.sawtooth_balance_prefill_pairs = self.plan.config.enable_prefill_pair_balance
        if core.is_pooling_model:
            raise ValueError("Sawtooth requires a generation model")
        self.capacity = config.max_concurrent_batches
        self.round_slot_scheduling = self.plan.config.enable_round_slot_scheduling
        if self.round_slot_scheduling and not (
            self.plan.pipeline_size == 2
            and self.plan.virtual_size == 2
            and self.plan.config.enable_prefill_chunk_overlap
            and self.capacity >= 3
        ):
            # Two heads need a third entry for the first wrap consumer before
            # waiting for completion; two entries alone can deadlock HCCL.
            raise ValueError(
                "Round slot scheduling requires PP2/V2, prefill chunk overlap and at least 3 execution slots"
            )
        core.scheduler.sawtooth_pipeline_capacity = self.capacity
        # These leases still protect logical state through terminal sampling.
        self.slots = deque(range(self.capacity))
        self.generations = [0] * self.capacity
        self.active: deque[LogicalBatch] = deque()
        self.rounds: deque[LogicalBatch] = deque()
        self.controls = deque()
        self.execution_queue: deque[tuple[LogicalBatch, SawtoothExecution, Any]] = deque()
        self.pd_cpu_prepare = self.plan.config.enable_pd_cpu_prepare
        self.cpu_plan_query_len = getattr(config, "num_speculative_tokens", 0) + 1
        self.decode_split_enabled = self.plan.config.enable_single_decode_pad_split
        self.pending_decode_split = None
        self.decode_split_cohort = False
        self.decode_capture_sizes = (
            tuple(config.compilation_config.cudagraph_capture_sizes or ()) if self.decode_split_enabled else ()
        )
        if self.decode_split_enabled:
            if (
                not self.round_slot_scheduling
                or config.parallel_config.data_parallel_size != 1
                or config.speculative_config is not None
                or config.lora_config is not None
                or not self.decode_capture_sizes
            ):
                raise ValueError(
                    "Single decode pad split requires round slots, DP1, "
                    "captured decode graphs, no speculative decoding or LoRA"
                )
        self.submit_ahead = (
            self.plan.config.enable_spec_decode_submit_ahead
            and self.round_slot_scheduling
            and config.speculative_config is not None
        )
        self.spec_decode_pd_overlap = self.plan.config.enable_spec_decode_pd_overlap
        self.native_spec_async = (
            self.plan.config.enable_native_spec_async
            and self.round_slot_scheduling
            and config.speculative_config is not None
        )
        if self.native_spec_async:
            if config.speculative_config.enable_adaptive_verification:
                raise ValueError("Native spec async does not support adaptive verification")
            self.core.scheduler.sawtooth_native_spec_async = True
            self.core.scheduler.sawtooth_request_ledger.allow_spec_overlap = True
        self.two_spec_cohorts = (
            self.plan.config.enable_spec_decode_two_cohorts
            and self.round_slot_scheduling
            and config.speculative_config is not None
        )
        self.pending_sample_batch = None
        self.submit_ahead_heads = self.submit_ahead_tails = 0
        self.next_batch_id = 0
        self.command_seq = 0
        self.phase_limit: int | None = None

    def __bool__(self):
        return bool(self.active or self.controls)

    def _dispatch(self, batch, round_id):
        if round_id == 0 and self.pd_cpu_prepare:
            batch.scheduler_output = replace(
                batch.scheduler_output,
                sawtooth_cpu_input_plan=build_cpu_input_plan(batch.scheduler_output, self.cpu_plan_query_len),
            )
        command = SawtoothExecution(
            batch.batch_id,
            round_id,
            self.plan.virtual_size,
            self.command_seq,
            batch.slot_id,
            batch.generation,
            self.plan.plan_id,
        )
        self.command_seq += 1
        output = replace(batch.scheduler_output, sawtooth_execution=command)
        context = command_context(output) if self.trace.enabled else None
        if context is not None:
            context.update(
                phase_limit=self.phase_limit,
                free_slots=len(self.slots),
                active_batches=len(self.active),
                free_execution_slots=self.capacity - len(self.execution_queue) if self.round_slot_scheduling else None,
            )
        with self.trace.span("engine.dispatch", context):
            batch.exec_future = self.core.model_executor.execute_model(output, non_block=True)
        batch.command_futures.append((command, batch.exec_future))
        if command.is_first_round and self.plan.config.enable_prefill_chunk_overlap:
            self.core.scheduler.sawtooth_mark_head_enqueued(batch.scheduler_output)
        if command.is_last_round:
            grammar = self.core.scheduler.get_grammar_bitmask(batch.scheduler_output)
            with self.trace.span("engine.sample_enqueue", context):
                batch.terminal_future = self.core.model_executor.sample_tokens(grammar, non_block=True)
            # Every worker receives final execute + sample before a successor's
            # round zero on the same FIFO. This is not a device completion.
            self.core.scheduler.sawtooth_mark_tail_enqueued(batch.scheduler_output)
        if self.round_slot_scheduling:
            self.execution_queue.append((batch, command, batch.exec_future))

    def _validate_acknowledgement(self, command, acknowledgement):
        if self.round_slot_scheduling:
            valid = isinstance(acknowledgement, SawtoothRoundCompleted) and acknowledgement.execution == command
        else:
            valid = command.is_last_round or (
                isinstance(acknowledgement, SawtoothRoundSubmitted) and acknowledgement.execution == command
            )
        if not valid:
            raise RuntimeError("Mismatched virtual pipeline submission/completion")

    def _owns_request_steps(self, output):
        steps = output.sawtooth_request_steps or {}
        if steps.keys() != output.num_scheduled_tokens.keys():
            return False
        ledger = self.core.scheduler.sawtooth_request_ledger
        return all(
            (lease := ledger.requests.get(rid)) is not None
            and step.request_generation == lease.generation
            and step in lease.live
            for rid, step in steps.items()
        )

    def _pure_spec_decode(self, batch):
        out = batch.scheduler_output
        prefill_lens = self.core.scheduler._sawtooth_prefill_lens
        return bool(
            out.num_scheduled_tokens
            and self._owns_request_steps(out)
            and all(
                (end := prefill_lens.get(rid)) is not None and step.token_start >= end
                for rid, step in out.sawtooth_request_steps.items()
            )
            and out.sawtooth_has_decode
            and not out.scheduled_new_reqs
            and not out.has_structured_output_requests
            and not out.preempted_req_ids
            and not out.finished_req_ids
            and not out.scheduled_encoder_inputs
            and all(
                len(out.scheduled_spec_decode_tokens.get(rid, ())) + 1 == count
                for rid, count in out.num_scheduled_tokens.items()
            )
        )

    def _can_submit_early(self):
        # Never insert a dependent head before an older ready continuation.
        return self.plan.config.enable_early_admission and (
            not self.rounds
            or (self.phase_limit is not None and all(batch.batch_id > self.phase_limit for batch in self.rounds))
        )

    def _submit_before_sample(self, oldest):
        """Offer one command slot without releasing any logical ownership."""
        scheduler = self.core.scheduler
        active_pure = None
        mixed = False
        if getattr(self, "spec_decode_pd_overlap", False):
            has_prefill = scheduler.sawtooth_has_prefill_candidate(require_eligible=False)
            if not has_prefill:
                active_pure = all(self._pure_spec_decode(b) for b in self.active)
            mixed = has_prefill or not active_pure
        if (
            self.controls
            or self.pending_decode_split is not None
            or any(req.use_structured_output or req.resumable for req in scheduler.running)
        ):
            return
        if mixed:
            if not self._pure_spec_decode(oldest):
                return
            # A decode-only offer must not consume a ready P partner. Let the
            # normal scheduler admit it together with all eligible D rows.
            if (
                has_prefill
                and getattr(scheduler, "_sawtooth_pair_next_budget", None)
                and self._unpaired_heads()
                and scheduler.sawtooth_has_prefill_candidate(require_eligible=True)
            ):
                return
            for batch in self.active:
                out = batch.scheduler_output
                if (
                    not self._owns_request_steps(out)
                    or out.preempted_req_ids
                    or out.finished_req_ids
                    or out.has_structured_output_requests
                    or out.scheduled_encoder_inputs
                ):
                    return
        elif (
            scheduler.waiting
            or scheduler.kv_holding_waiting
            or not (active_pure if active_pure is not None else all(self._pure_spec_decode(b) for b in self.active))
            or scheduler.sawtooth_has_prefill_candidate(require_eligible=False)
        ):
            return

        if mixed:
            previous_only = scheduler.sawtooth_spec_decode_only
            previous_early = scheduler.sawtooth_allow_early_admission
        try:
            if mixed:
                scheduler.sawtooth_spec_decode_only = True
                scheduler.sawtooth_allow_early_admission = self._can_submit_early()
            if (
                self.slots
                and self._can_admit()
                and any(
                    scheduler._sawtooth_running_tokens(req, scheduler.current_step + 1)
                    if mixed
                    else (
                        (
                            not req.num_in_flight_tokens
                            or (getattr(self, "native_spec_async", False) and scheduler.sawtooth_can_schedule(req))
                        )
                        and not req.is_finished()
                        and scheduler._sawtooth_is_decode(req, 1)
                    )
                    for req in scheduler.running
                )
            ):
                output = self._schedule()
                if (
                    mixed
                    and output.total_num_scheduled_tokens
                    and (
                        output.scheduled_new_reqs
                        or output.preempted_req_ids
                        or not output.sawtooth_has_decode
                        or any(
                            not scheduler._sawtooth_is_decode(scheduler.requests[rid], n)
                            for rid, n in output.num_scheduled_tokens.items()
                        )
                    )
                ):
                    raise RuntimeError("PD decode offer admitted non-decode work")
                if self._submit_scheduled(output) and self.trace.enabled:
                    self.submit_ahead_heads += 1
                return
        finally:
            if mixed:
                scheduler.sawtooth_spec_decode_only = previous_only
                scheduler.sawtooth_allow_early_admission = previous_early

        # A ready tail uses the same FIFO/disjoint-request rule for P/D and D.
        if not self.rounds:
            return
        batch = self.rounds[0]
        if batch is oldest or batch.next_round != self.plan.virtual_size - 1 or batch.terminal_future is not None:
            return
        ids = batch.scheduler_output.num_scheduled_tokens.keys()
        for prior in self.active:
            if prior is batch:
                break
            if prior.terminal_future is None or not ids.isdisjoint(prior.scheduler_output.num_scheduled_tokens):
                return
        # The normal step freezes both heads before the first wrap. An
        # early wrap needs the same boundary before older samples retire.
        if self._pairs_enabled() and getattr(self, "spec_decode_pd_overlap", False):
            self._advance_submitted_pair()
            if self.phase_limit is None:
                self.phase_limit = self.next_batch_id - 1
        self.rounds.popleft()
        self._dispatch(batch, batch.next_round)
        batch.next_round += 1
        if self.trace.enabled:
            self.submit_ahead_tails += 1

    def _submit_scheduled(self, output):
        if output.total_num_scheduled_tokens:
            self._submit_head(output)
            return True
        # Empty schedules still carry cleanup/preemption notifications.
        future = self.core.model_executor.execute_model(output, non_block=True)
        self.controls.append((output, future))
        return False

    def _submit_head(self, output):
        slot = self.slots.popleft()
        self.generations[slot] += 1
        batch = LogicalBatch(self.next_batch_id, slot, self.generations[slot], output)
        self.next_batch_id += 1
        self.active.append(batch)
        self._dispatch(batch, 0)
        self.rounds.append(batch)

    def _retire_round(self):
        batch, command, future = self.execution_queue[0]
        context = None
        if self.trace.enabled:
            context = command_context(replace(batch.scheduler_output, sawtooth_execution=command))
            context.update(
                free_execution_slots=self.capacity - len(self.execution_queue),
                free_slots=len(self.slots),
            )
        with self.trace.span("engine.round_retire_wait", context):
            acknowledgement = future.result()
            self._validate_acknowledgement(command, acknowledgement)
        if command.is_last_round:
            if not self.active or self.active[0] is not batch:
                raise RuntimeError("Out-of-order logical batch retirement")
            # Keep sample publication and logical-state release on the existing
            # terminal path, even though execution capacity is per round.
            if (
                self.submit_ahead
                and self._pure_spec_decode(batch)
                and (self.rounds or self.slots)
                and getattr(batch.terminal_future, "can_poll", False)
                and (getattr(self, "native_spec_async", False) or not batch.terminal_future.poll())
            ):
                self.pending_sample_batch = batch
                result = (None, True)
            else:
                result = self._retire()
        else:
            # Completion is progress; False triggers Core's 1 ms idle backoff.
            result = (None, True)
        with self.trace.span("engine.round_retire_commit", context):
            self.execution_queue.popleft()
        # Never schedule here: EngineCore must first drain newly arrived input.
        return result

    def _pairs_enabled(self):
        return (
            self.plan.config.enable_prefill_chunk_overlap
            and self.plan.pipeline_size == 2
            and self.plan.virtual_size == 2
        )

    def _unpaired_heads(self):
        return [batch for batch in self.rounds if self.phase_limit is None or batch.batch_id > self.phase_limit]

    def _pair_blocks_admission(self):
        if not (self._pairs_enabled()):
            return False
        # Slot capacity bounds live ownership, not the size of a batch pair.
        # Older frozen tails may still own the third slot while the next two
        # heads form a pair. Never let a third head extend that new pair.
        if self.phase_limit is not None and any(batch.batch_id <= self.phase_limit for batch in self.rounds):
            # Finish submitting both tails before admitting the next pair.
            return True
        return len(self._unpaired_heads()) >= 2

    def _advance_submitted_pair(self):
        # Host retirement owns KV publication and slot reuse. It need not gate
        # submitting another complete pair after all older tails are already
        # on every worker's FIFO. Request-ledger guards certify successors.
        if not (
            self._pairs_enabled()
            and self.phase_limit is not None
            and len(self.rounds) == 2
            and all(batch.batch_id > self.phase_limit for batch in self.rounds)
            and not self.controls
        ):
            return
        self.phase_limit = self.rounds[-1].batch_id

    def _can_admit(self):
        scheduler = self.core.scheduler
        # Keep two logical decode cohorts on PP2 while retaining the third
        # physical slot needed to issue a wrap consumer. Existing cohorts
        # drain normally when the workload transitions from mixed to decode.
        if (
            self.two_spec_cohorts
            and len(self.active) >= self.plan.pipeline_size
            and not scheduler.waiting
            and not scheduler.kv_holding_waiting
            and not scheduler.sawtooth_has_prefill_candidate(require_eligible=False)
            and all(self._pure_spec_decode(batch) for batch in self.active)
        ):
            return False
        if self.pending_decode_split is not None:
            return bool(self.slots)
        if self.decode_split_cohort and self.active:
            return False
        if self._pair_blocks_admission():
            return False
        if not self.slots or not scheduler.has_requests():
            return False
        return bool(scheduler.waiting or scheduler.kv_holding_waiting) or any(
            scheduler.sawtooth_can_schedule(req) and not req.is_finished() for req in scheduler.running
        )

    def _retire(self):
        batch = self.active.popleft()
        context = None
        if self.trace.enabled:
            context = command_context(
                replace(
                    batch.scheduler_output,
                    sawtooth_execution=batch.command_futures[-1][0],
                )
            )
            context.update(phase_limit=self.phase_limit, free_slots=len(self.slots))
        with self.trace.span("engine.retire_wait", context):
            output = batch.terminal_future.result()
        for submitted in (batch, *self.active):
            for command, future in submitted.command_futures:
                if not future.done():
                    continue
                acknowledgement = future.result()
                self._validate_acknowledgement(command, acknowledgement)
        # Reading a later Multiproc future marks older failed futures done,
        # but does not raise their exceptions. Validate completed submissions
        # (including other batches) and controls before publishing KV or tokens.
        for _, future in self.controls:
            if not future.done():
                break
            future.result()
        if output is None:
            batch.exec_future.result()
            raise RuntimeError("Final sawtooth sampling returned no result")
        with self.trace.span("engine.retire_commit", context):
            self.core._process_aborts_queue()
            result = self.core.scheduler.update_from_output(batch.scheduler_output, output)
            self.slots.append(batch.slot_id)
            if batch.batch_id == self.phase_limit:
                self.phase_limit = None
        return result, True

    def _retire_control(self):
        output, future = self.controls.popleft()
        result = future.result()
        if result is None:
            raise RuntimeError("Metadata-only pipeline command returned no output")
        self.core._process_aborts_queue()
        return self.core.scheduler.update_from_output(output, result), False

    def _schedule(self):
        if self.pending_decode_split is not None:
            output = self.pending_decode_split
            self.pending_decode_split = None
            return output
        self.core.scheduler.sawtooth_available_batches = len(self.slots)
        # P, PD and D heads all occupy a position in the same execution pair.
        self.core.scheduler.sawtooth_pair_head = (
            not self._unpaired_heads() if self.core.scheduler.sawtooth_balance_prefill_pairs else None
        )
        # A frozen older cohort may still own slots, but cannot partner a new
        # head. Its FIFO retirement releases room before the new continuation.
        self.core.scheduler.sawtooth_split_prefill_tail = bool(
            self._pairs_enabled()
            and self.capacity >= 2
            and (len(self.slots) >= 2 or self.phase_limit is not None)
            and not self._unpaired_heads()
        )
        output = self.core.scheduler.schedule(self.core._should_throttle_prefills())
        if (
            self.decode_split_enabled
            and not self.active
            and not self.controls
            and len(self.slots) >= 2
            and set(output.num_scheduled_tokens)
            == {req.request_id for req in self.core.scheduler.running if not req.is_finished()}
            and not self.core.scheduler.waiting
            and not self.core.scheduler.kv_holding_waiting
            and not self.core.scheduler.sawtooth_has_prefill_candidate(require_eligible=False)
        ):
            pair = split_decode_output(output, self.decode_capture_sizes)
            if pair is not None:
                output, self.pending_decode_split = pair
                self.decode_split_cohort = True
        trace = get_sawtooth_schedule_trace()
        if trace.enabled:
            trace.emit(
                "engine.admission",
                dict(
                    scheduler_step=self.core.scheduler.current_step,
                    batch_id=self.next_batch_id if output.total_num_scheduled_tokens else None,
                    num_tokens=output.total_num_scheduled_tokens,
                    selected=dict(output.num_scheduled_tokens),
                    phase_limit=self.phase_limit,
                    active_batch_ids=[batch.batch_id for batch in self.active],
                    pending_rounds=[
                        dict(
                            batch_id=batch.batch_id,
                            next_round=batch.next_round,
                            has_decode=batch.scheduler_output.sawtooth_has_decode,
                        )
                        for batch in self.rounds
                    ],
                ),
            )
        return output

    def step(self):
        if self.pending_sample_batch is not None:
            oldest = self.pending_sample_batch
            self.pending_sample_batch = None
            assert self.active[0] is oldest and len(self.execution_queue) < self.capacity
            self._submit_before_sample(oldest)
            if self.trace.enabled:
                self.trace.emit(
                    "engine.spec_submit_ahead",
                    {
                        "batch_id": oldest.batch_id,
                        "heads": self.submit_ahead_heads,
                        "tails": self.submit_ahead_tails,
                    },
                )
            return self._retire()
        if not self.active and self.pending_decode_split is None:
            self.decode_split_cohort = False
        if self.round_slot_scheduling and len(self.execution_queue) >= self.capacity:
            return self._retire_round()
        if self.plan.config.enable_prefill_chunk_overlap:
            ledger = self.core.scheduler.sawtooth_request_ledger
            ledger.allow_prefill_overlap = True
            ledger.max_live_prefill_steps = self.capacity
        # An early dependent head must not insert a sample wait ahead of older
        # ready continuations.
        self.core.scheduler.sawtooth_allow_early_admission = self._can_submit_early()
        if self.controls and self.controls[0][1].done():
            return self._retire_control()

        scheduler = self.core.scheduler
        scheduler.sawtooth_defer_dependent_decode = False
        # A sampled successor must not insert a wait ahead of ready prompt
        # work. Independent decodes remain eligible in the same batch.
        scheduler.sawtooth_defer_dependent_decode = (
            self.plan.config.enable_prefill_chunk_overlap
            and scheduler.sawtooth_has_prefill_candidate(require_eligible=True)
        )

        if self._can_admit() and self._submit_scheduled(self._schedule()):
            return None, True

        self._advance_submitted_pair()
        if self.phase_limit is None and self.rounds:
            # Freeze the cohort when its first continuation is submitted. A
            # refill can submit round zero. Complete two-round pairs may
            # advance above without waiting for host retirement.
            self.phase_limit = self.next_batch_id - 1
        eligible = None
        if self.phase_limit is not None:
            eligible = next(
                (index for index, batch in enumerate(self.rounds) if batch.batch_id <= self.phase_limit),
                None,
            )
        if eligible is not None:
            batch = self.rounds[eligible]
            del self.rounds[eligible]
            self._dispatch(batch, batch.next_round)
            batch.next_round += 1
            if batch.next_round < self.plan.virtual_size:
                self.rounds.append(batch)
            return None, True

        if self.active:
            if self.round_slot_scheduling:
                return self._retire_round()
            terminal = self.active[0].terminal_future
            if (
                self.slots
                and not self.controls
                and self._pairs_enabled()
                and all(not batch.scheduler_output.sawtooth_has_decode for batch in self.active)
                and terminal is not None
                and getattr(terminal, "can_poll", False)
                and not terminal.poll()
            ):
                # Leave KV and slots owned by the pending batch. Returning to
                # EngineCore lets newly arrived requests fill the spare slot;
                # response consumption remains single-reader FIFO.
                return None, False
            # done() on a Multiproc FutureWrapper does not poll responses.
            # Explicitly drain only after all rounds of this cohort have been
            # submitted; otherwise a host wait can stall the physical pipe.
            return self._retire()
        if self.controls:
            return self._retire_control()

        if self.core.scheduler.has_requests():
            output = self._schedule()
            if output.total_num_scheduled_tokens:
                raise RuntimeError("Schedulable work bypassed sawtooth admission")
            future = self.core.model_executor.execute_model(output, non_block=True)
            result = future.result()
            if result is not None:
                return self.core.scheduler.update_from_output(output, result), False
        return {}, False
