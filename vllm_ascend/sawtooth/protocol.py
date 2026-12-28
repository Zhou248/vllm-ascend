# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Control-plane identities for a logical interleaved pipeline step."""

from collections import deque
from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class SawtoothExecution:
    batch_id: int
    round_id: int
    num_rounds: int
    command_seq: int
    slot_id: int
    slot_generation: int
    plan_id: str

    def __post_init__(self) -> None:
        if self.batch_id < 0 or self.command_seq < 0:
            raise ValueError("Pipeline command identities must be nonnegative")
        if self.num_rounds < 2 or not 0 <= self.round_id < self.num_rounds:
            raise ValueError("Invalid sawtooth virtual round")
        if self.slot_id < 0 or self.slot_generation < 0:
            raise ValueError("Invalid pipeline buffer lease")

    @property
    def is_first_round(self) -> bool:
        return self.round_id == 0

    @property
    def is_last_round(self) -> bool:
        return self.round_id + 1 == self.num_rounds


@dataclass(frozen=True)
class SawtoothRoundSubmitted:
    execution: SawtoothExecution


@dataclass(frozen=True)
class SawtoothRoundCompleted:
    """All device work and activation transfers for this round have completed."""

    execution: SawtoothExecution


@dataclass(frozen=True)
class SawtoothRequestStep:
    """Immutable input interval and producer identity, independent of slots."""

    request_id: str
    request_generation: int
    step_id: int
    token_start: int
    token_end: int
    produces_sample: bool
    num_speculative_tokens: int = 0
    rollback_at_admission: int = 0
    max_pending_rollback: int = 0
    async_spec: bool = False

    def rebase(self, actual_start: int, prefill_end: int):
        if not (
            self.async_spec
            and self.token_start - self.max_pending_rollback <= actual_start <= self.token_start
            and actual_start >= prefill_end
        ):
            raise RuntimeError("Unsafe async speculative input position")
        return replace(
            self,
            token_start=actual_start,
            token_end=actual_start + self.token_end - self.token_start,
        )

    def follows(self, previous: "SawtoothRequestStep") -> bool:
        """Allow only the verified suffix rollback of the exact predecessor."""
        if self.async_spec and previous.async_spec:
            correction = self.rollback_at_admission - previous.rollback_at_admission
            return (
                self.predecessor == previous.key
                and 0 <= correction <= (previous.max_pending_rollback + previous.num_speculative_tokens)
                and self.token_start == previous.token_end - correction
            )
        return (
            self.predecessor == previous.key
            and previous.token_end - previous.num_speculative_tokens <= self.token_start <= previous.token_end
        )

    @property
    def key(self) -> tuple[str, int, int]:
        return self.request_id, self.request_generation, self.step_id

    @property
    def predecessor(self) -> tuple[str, int, int] | None:
        if self.step_id == 0:
            return None
        return self.request_id, self.request_generation, self.step_id - 1


@dataclass
class _RequestSteps:
    generation: int
    scheduled_end: int
    completed_end: int
    next_step: int = 0
    tail_enqueued: int = -1
    head_enqueued: int = -1
    tail_split: bool = False
    rejected_total: int = 0
    last_settled: SawtoothRequestStep | None = None
    last_rejected_step: int = -1
    live: deque[SawtoothRequestStep] = field(default_factory=deque)


class SawtoothRequestLedger:
    """FIFO token leases. Submission permits compute, never reclamation."""

    def __init__(self):
        self.requests: dict[str, _RequestSteps] = {}
        self.next_generation = 0
        self.allow_prefill_overlap = False
        self.max_live_prefill_steps = 2
        self.allow_spec_overlap = False

    def can_advance(self, request_id: str) -> bool:
        state = self.requests.get(request_id)
        return self.can_overlap_prefill(request_id) or bool(
            state is not None and len(state.live) == 1 and state.tail_enqueued == state.live[-1].step_id
        )

    def can_overlap_spec(self, request_id: str) -> bool:
        state = self.requests.get(request_id)
        return bool(
            self.allow_spec_overlap
            and state is not None
            and len(state.live) == 1
            and state.live[0].async_spec
            and state.live[0].produces_sample
            and state.tail_enqueued == state.live[0].step_id
        )

    def can_overlap_prefill(self, request_id: str) -> bool:
        state = self.requests.get(request_id)
        return bool(
            self.allow_prefill_overlap
            and state is not None
            and 0 < len(state.live) < self.max_live_prefill_steps
            and all(not step.produces_sample for step in state.live)
            and state.head_enqueued == state.live[-1].step_id
            # Older pairs may still own KV while their terminal commands are
            # already on every worker FIFO. Only the newest head can be ahead
            # of its tail; this admits its partner without opening a third head
            # before the older pair's tails. Submission never releases KV.
            and (len(state.live) == 1 or state.tail_enqueued >= state.live[-2].step_id)
        )

    def has_enqueued_final_prefill(self, request_id: str, end: int) -> bool:
        state = self.requests.get(request_id)
        return bool(
            self.allow_prefill_overlap
            and state is not None
            and state.live
            and state.live[-1].produces_sample
            and state.live[-1].token_end == end
            and state.head_enqueued == state.live[-1].step_id
        )

    def has_split_tail(self, request_id: str) -> bool:
        state = self.requests.get(request_id)
        return state is not None and state.tail_split

    def admit(
        self,
        request_id,
        start,
        count,
        produces_sample,
        *,
        split_tail=False,
        num_speculative_tokens=0,
        async_spec=False,
    ):
        if not 0 <= num_speculative_tokens < count:
            raise ValueError("Speculative lease must include a non-draft token")
        state = self.requests.get(request_id)
        if state is None:
            state = _RequestSteps(self.next_generation, start, start)
            self.next_generation += 1
            self.requests[request_id] = state
        capacity = max(2, self.max_live_prefill_steps) if self.allow_prefill_overlap else 2
        if count <= 0 or state.scheduled_end != start or len(state.live) >= capacity:
            raise RuntimeError("Invalid sawtooth request token lease")
        if state.live and not self.can_advance(request_id):
            raise RuntimeError("Sawtooth predecessor has unsent terminal commands")
        if async_spec and (not self.allow_spec_overlap or not produces_sample):
            raise RuntimeError("Async speculation requires an enabled sampled lease")
        step = SawtoothRequestStep(
            request_id,
            state.generation,
            state.next_step,
            start,
            start + count,
            produces_sample,
            num_speculative_tokens,
            state.rejected_total,
            sum(item.num_speculative_tokens for item in state.live),
            async_spec,
        )
        state.next_step += 1
        state.scheduled_end = step.token_end
        state.tail_split |= split_tail
        state.live.append(step)
        return step

    def mark_head_enqueued(self, step: SawtoothRequestStep) -> None:
        state = self.requests[step.request_id]
        if step not in state.live or step.step_id != state.head_enqueued + 1:
            raise RuntimeError("Out-of-order sawtooth head submission")
        state.head_enqueued = step.step_id

    def mark_tail_enqueued(self, step: SawtoothRequestStep) -> None:
        state = self.requests[step.request_id]
        if step not in state.live or step.step_id != state.tail_enqueued + 1:
            raise RuntimeError("Out-of-order sawtooth terminal submission")
        state.tail_enqueued = step.step_id

    def settle(self, step: SawtoothRequestStep, in_flight_after: int) -> None:
        state = self.requests[step.request_id]
        correction = state.rejected_total - step.rollback_at_admission
        if (
            not state.live
            or state.live[0] != step
            or correction < 0
            or correction > step.max_pending_rollback
            or state.completed_end != step.token_start - correction
            or state.scheduled_end - in_flight_after != step.token_end - correction
        ):
            raise RuntimeError("Non-contiguous sawtooth request completion")
        state.live.popleft()
        state.completed_end = step.token_end - correction
        state.last_settled = step

    def reject(self, step: SawtoothRequestStep, num_rejected: int) -> None:
        """Rebase a settled suffix and its exact, still-owned async successor."""
        state = self.requests[step.request_id]
        correction = state.rejected_total - step.rollback_at_admission
        successor = state.live[0] if len(state.live) == 1 else None
        safe_successor = bool(
            self.allow_spec_overlap
            and step.async_spec
            and successor is not None
            and successor.async_spec
            and successor.predecessor == step.key
            and successor.token_start - (state.rejected_total - successor.rollback_at_admission) == state.completed_end
        )
        if (
            not 0 <= num_rejected <= step.num_speculative_tokens
            or state.last_settled != step
            or state.last_rejected_step >= step.step_id
            or state.completed_end != step.token_end - correction
            or (state.live and not safe_successor)
            or state.next_step != step.step_id + 1 + len(state.live)
            or state.scheduled_end
            != state.completed_end + sum(item.token_end - item.token_start for item in state.live)
        ):
            raise RuntimeError("Unsafe sawtooth speculative rollback")
        state.completed_end -= num_rejected
        state.scheduled_end -= num_rejected
        state.rejected_total += num_rejected
        state.last_rejected_step = step.step_id

    def forget(self, request_id: str) -> None:
        state = self.requests.get(request_id)
        if state is not None:
            if state.live:
                raise RuntimeError("Cannot release a live sawtooth request")
            del self.requests[request_id]
