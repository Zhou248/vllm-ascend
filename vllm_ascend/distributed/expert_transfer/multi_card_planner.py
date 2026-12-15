# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Deterministic host planning, independent of transport and map publication.

Adapted from the source branch's multi-card planner. Canonical Host owners do
not constrain residency. Previous active residents keep their rank and slot;
new active experts use load-aware placement and the current LRC eviction order.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from numbers import Integral

from .global_store.owner import ExpertOwnerLayout
from .global_store.types import ExpertLayerKey


def _integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    return int(value)


@dataclass(frozen=True)
class ExpertResidency:
    """Immutable, layer-scoped snapshot of a committed global slot map.

    Rows are EP ranks, columns are local slots, and -1 denotes an empty slot.
    Each logical expert has at most one physical location. This is offload
    state, separate from the native EPLB map and canonical Host ownership.
    """

    layer_key: ExpertLayerKey
    num_experts: int
    per_rank_experts: tuple[tuple[int, ...], ...]
    log2phy: tuple[int, ...] = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.layer_key, ExpertLayerKey):
            raise ValueError("residency requires a model/role/layer namespace")
        num_experts = _integer(self.num_experts, "num_experts")
        if num_experts < 1:
            raise ValueError("num_experts must be positive")
        rows = tuple(tuple(_integer(eid, "resident expert ID") for eid in row) for row in self.per_rank_experts)
        if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
            raise ValueError("residency requires equally sized, nonempty rank slot rows")
        log2phy = [-1] * num_experts
        for rank, row in enumerate(rows):
            for slot, eid in enumerate(row):
                if eid == -1:
                    continue
                if not 0 <= eid < num_experts:
                    raise ValueError("resident expert ID is outside the global vocabulary")
                if log2phy[eid] != -1:
                    raise ValueError("a logical expert cannot occupy multiple resident slots")
                log2phy[eid] = rank * len(row) + slot
        object.__setattr__(self, "num_experts", num_experts)
        object.__setattr__(self, "per_rank_experts", rows)
        object.__setattr__(self, "log2phy", tuple(log2phy))

    @property
    def ep_size(self) -> int:
        return len(self.per_rank_experts)

    @property
    def num_slots(self) -> int:
        return len(self.per_rank_experts[0])

    @classmethod
    def from_owner_shards(
        cls, layer_key: ExpertLayerKey, num_experts: int, ep_size: int, num_slots: int
    ) -> "ExpertResidency":
        """Mirror each binding's owner-first initialization on every EP rank."""
        layout = ExpertOwnerLayout(num_experts, ep_size)
        num_slots = _integer(num_slots, "num_slots")
        if not 1 <= num_slots <= layout.num_owned_experts:
            raise ValueError("initial resident slots must fit each complete owner shard")
        rows = tuple(
            tuple(range(rank * layout.num_owned_experts, rank * layout.num_owned_experts + num_slots))
            for rank in range(ep_size)
        )
        return cls(layer_key, num_experts, rows)


@dataclass(frozen=True)
class Placement:
    """A proposal only: it never loads weights or commits any map.

    An overflow proposal is diagnostic and cannot supply executable local loads.
    The coordinator must select a common fallback before any rank starts copies.
    """

    previous: ExpertResidency
    residency: ExpertResidency
    per_rank_load: tuple[int, ...]
    unassigned: tuple[int, ...]

    @property
    def fits_capacity(self) -> bool:
        return not self.unassigned

    @property
    def log2phy(self) -> tuple[int, ...]:
        return self.residency.log2phy

    @property
    def per_rank_experts(self) -> tuple[tuple[int, ...], ...]:
        return self.residency.per_rank_experts

    def local_loads(self, ep_rank: int) -> tuple[tuple[int, int], ...]:
        """Return exact (global expert ID, local destination slot) misses."""
        if not self.fits_capacity:
            raise ValueError("active experts exceed global resident capacity; use a coordinated fallback")
        ep_rank = _integer(ep_rank, "ep_rank")
        if not 0 <= ep_rank < self.residency.ep_size:
            raise ValueError("ep_rank is outside the placement")
        return tuple(
            (eid, slot)
            for slot, eid in enumerate(self.per_rank_experts[ep_rank])
            if eid >= 0 and eid != self.previous.per_rank_experts[ep_rank][slot]
        )


def plan_placement(
    global_counts: Sequence[int],
    previous: ExpertResidency,
    *,
    eviction_order: Sequence[int] | None = None,
    balance_transfers: bool = False,
) -> Placement:
    """Place active experts using identical global inputs on every rank.

    Counts determine admission and compute load. With balance_transfers,
    minimize new copies first, using compute load to break ties.
    LRC supplies a coldest-first
    permutation of all logical experts, including last-used and ID tie breaks.
    Rank ties use rank ID; new routes use (-count, expert ID); empty slots use
    slot ID. No set/dict insertion order participates in a placement decision.
    """
    counts = tuple(_integer(value, "route count") for value in global_counts)
    if len(counts) != previous.num_experts or any(value < 0 for value in counts):
        raise ValueError("global counts must be a nonnegative vector over all logical experts")
    order = (
        tuple(range(previous.num_experts))
        if eviction_order is None
        else tuple(_integer(eid, "eviction expert ID") for eid in eviction_order)
    )
    if len(order) != previous.num_experts or set(order) != set(range(previous.num_experts)):
        raise ValueError("eviction order must be a permutation of all logical experts")
    eviction_priority = {eid: index for index, eid in enumerate(order)}
    active = sorted((eid for eid, count in enumerate(counts) if count), key=lambda eid: (-counts[eid], eid))
    capacity = previous.ep_size * previous.num_slots
    admitted, unassigned = active[:capacity], tuple(active[capacity:])
    rank_of, rank_load = _assign_ranks(admitted, counts, previous, balance_transfers)
    rows = []
    for rank in range(previous.ep_size):
        active_on_rank = [eid for eid in admitted if rank_of[eid] == rank]
        rows.append(_assign_slots(active_on_rank, previous.per_rank_experts[rank], eviction_priority))
    residency = ExpertResidency(previous.layer_key, previous.num_experts, tuple(rows))
    return Placement(previous, residency, tuple(rank_load), unassigned)


def _assign_ranks(
    active: Sequence[int], counts: Sequence[int], previous: ExpertResidency, balance_transfers: bool
) -> tuple[dict[int, int], list[int]]:
    rank_of: dict[int, int] = {}
    rank_load = [0] * previous.ep_size
    rank_count = [0] * previous.ep_size
    # All experts of this layer have equal native byte sizes. Hits cost no H2D.
    rank_misses = [0] * previous.ep_size
    # Reserve all admitted cache hits before placing any miss. A heavy new
    # expert must not displace a later, lighter hit and cause another H2D.
    for eid in active:
        pid = previous.log2phy[eid]
        if pid >= 0:
            rank = pid // previous.num_slots
            rank_of[eid] = rank
            rank_load[rank] += counts[eid]
            rank_count[rank] += 1
    for eid in active:
        if eid in rank_of:
            continue
        candidates = [rank for rank in range(previous.ep_size) if rank_count[rank] < previous.num_slots]
        rank = min(candidates, key=lambda r: (rank_misses[r] if balance_transfers else 0, rank_load[r], r))
        rank_misses[rank] += 1
        rank_of[eid] = rank
        rank_load[rank] += counts[eid]
        rank_count[rank] += 1
    return rank_of, rank_load


def _assign_slots(
    active: Sequence[int], previous_slots: tuple[int, ...], eviction_priority: dict[int, int]
) -> tuple[int, ...]:
    slots = list(previous_slots)
    protected = set(active)
    residents = set(previous_slots)
    for eid in active:
        if eid in residents:
            continue
        empty = next((slot for slot, resident in enumerate(slots) if resident == -1), None)
        if empty is None:
            candidates = [slot for slot, resident in enumerate(slots) if resident not in protected]
            empty = min(candidates, key=lambda slot: eviction_priority[slots[slot]])
        slots[empty] = eid
        residents.add(eid)
    return tuple(slots)
