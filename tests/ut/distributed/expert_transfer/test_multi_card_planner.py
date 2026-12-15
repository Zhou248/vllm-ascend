# SPDX-License-Identifier: Apache-2.0
"""Observable placement contracts, independent of NPU and collectives."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from vllm_ascend.distributed.expert_transfer.global_store.types import ExpertLayerKey
from vllm_ascend.distributed.expert_transfer.multi_card_planner import ExpertResidency, plan_placement

LAYER_KEY = ExpertLayerKey("test-model", "backbone", "model.layers.0.mlp.experts")


def test_load_aware_cold_start_and_stable_ties():
    previous = ExpertResidency(LAYER_KEY, 8, ((-1, -1), (-1, -1)))
    plan = plan_placement([10, 8, 4, 2, 0, 0, 0, 0], previous)
    assert plan.per_rank_experts == ((0, 3), (1, 2))
    assert plan.per_rank_load == (12, 12)
    assert plan.log2phy == (0, 2, 3, 1, -1, -1, -1, -1)
    assert plan.local_loads(0) == ((0, 0), (3, 1))
    assert plan.local_loads(1) == ((1, 0), (2, 1))
    assert plan.fits_capacity
    tied = plan_placement([1] * 8, previous)
    assert tied.per_rank_experts == ((0, 2), (1, 3))
    assert tied.unassigned == (4, 5, 6, 7)


def test_balance_transfers_prioritizes_misses_over_route_load():
    previous = ExpertResidency(LAYER_KEY, 12, ((0, 1, 2, 3), (6, 7, 8, 9)))
    counts = [100, 0, 0, 0, 4, 3, 0, 0, 0, 0, 2, 1]
    baseline = plan_placement(counts, previous)
    assert [len(baseline.local_loads(r)) for r in range(2)] == [0, 4]
    plan = plan_placement(counts, previous, balance_transfers=True)
    assert [len(plan.local_loads(r)) for r in range(2)] == [2, 2]
    assert plan.log2phy[0] == 0
    assert plan.per_rank_load == (104, 6)
    assert plan == plan_placement(counts, previous, balance_transfers=True)


def test_balance_transfers_respects_protected_slots():
    previous = ExpertResidency(LAYER_KEY, 12, ((0, 1, 2), (6, 7, 8)))
    plan = plan_placement([1] * 6 + [0] * 6, previous, balance_transfers=True)
    assert plan.per_rank_experts == ((0, 1, 2), (3, 4, 5))
    assert not plan.local_loads(0)
    assert len(plan.local_loads(1)) == 3


def test_reserve_all_active_hits_before_heavy_misses():
    previous = ExpertResidency(LAYER_KEY, 8, ((0, 1), (4, 5)))
    # Both light hits must stay on rank 0 even though misses sort first.
    plan = plan_placement([1, 1, 100, 0, 0, 0, 90, 0], previous)
    assert plan.per_rank_experts == ((0, 1), (2, 6))
    assert plan.local_loads(0) == ()
    assert plan.local_loads(1) == ((2, 0), (6, 1))
    repeated = plan_placement([1, 1, 100, 0, 0, 0, 90, 0], plan.residency)
    assert repeated.residency == plan.residency
    assert all(repeated.local_loads(rank) == () for rank in range(2))


def test_lrc_order_evicts_cold_inactive_residents_and_retains_other_slots():
    previous = ExpertResidency(LAYER_KEY, 12, ((0, 1, 2), (6, 7, 8)))
    counts = [0] * 12
    counts[3] = counts[9] = 5
    cold_first = (2, 7, 0, 1, 3, 4, 5, 6, 8, 9, 10, 11)
    plan = plan_placement(counts, previous, eviction_order=cold_first)
    assert plan.per_rank_experts == ((0, 1, 3), (6, 9, 8))
    assert plan.local_loads(0) == ((3, 2),)
    assert plan.local_loads(1) == ((9, 1),)
    assert plan.per_rank_load == (5, 5)
    # A subsequent idle round retains the complete persistent hot set.
    idle = plan_placement([0] * 12, plan.residency)
    assert idle.residency == plan.residency
    assert idle.per_rank_load == (0, 0)
    assert idle.local_loads(0) == idle.local_loads(1) == ()


def test_empty_slots_are_used_before_lrc_victims():
    previous = ExpertResidency(LAYER_KEY, 8, ((0, -1), (4, -1)))
    plan = plan_placement([0, 0, 2, 0, 0, 0, 1, 0], previous)
    assert plan.per_rank_experts == ((0, 2), (4, 6))
    assert plan.local_loads(0) == ((2, 1),)
    assert plan.local_loads(1) == ((6, 1),)


def test_global_residency_is_not_restricted_to_canonical_owner_shards():
    previous = ExpertResidency.from_owner_shards(LAYER_KEY, 12, 2, 2)
    # All new active experts belong to canonical owner 1, but use both NPUs.
    counts = [0] * 12
    counts[8], counts[9], counts[10], counts[11] = 8, 6, 3, 1
    plan = plan_placement(counts, previous)
    assert plan.per_rank_experts == ((8, 11), (9, 10))
    assert set(eid for row in plan.per_rank_experts for eid in row) == {8, 9, 10, 11}
    assert previous.per_rank_experts == ((0, 1), (6, 7))


@pytest.mark.parametrize("active_count", [3, 4, 5, 8])
def test_capacity_boundary_and_no_executable_partial_plan(active_count):
    previous = ExpertResidency.from_owner_shards(LAYER_KEY, 8, 2, 2)
    counts = [active_count - eid if eid < active_count else 0 for eid in range(8)]
    plan = plan_placement(counts, previous)
    assert plan.fits_capacity == (active_count <= 4)
    assert plan.unassigned == tuple(range(4, active_count))
    assert previous.per_rank_experts == ((0, 1), (4, 5))
    if not plan.fits_capacity:
        for rank in range(2):
            with pytest.raises(ValueError, match="coordinated fallback"):
                plan.local_loads(rank)
    for eid in range(min(active_count, 4)):
        assert plan.log2phy[eid] >= 0


@pytest.mark.parametrize("ep_size", [1, 2, 4])
@pytest.mark.parametrize("num_slots", [1, 2, 3])
def test_repeated_random_workloads_preserve_hits_maps_and_exact_load_sets(ep_size, num_slots):
    rng = np.random.default_rng(20261210)
    previous = ExpertResidency.from_owner_shards(LAYER_KEY, 24, ep_size, num_slots)
    for _ in range(50):
        counts = [0] * 24
        active_count = int(rng.integers(0, ep_size * num_slots + 1))
        for eid in rng.choice(24, active_count, replace=False).tolist():
            counts[eid] = int(rng.integers(1, 100))
        cold_first = rng.permutation(24).tolist()
        before = previous.per_rank_experts
        plan = plan_placement(counts, previous, eviction_order=cold_first)
        assert plan == plan_placement(tuple(counts), previous, eviction_order=tuple(cold_first))
        assert previous.per_rank_experts == before
        assert plan.fits_capacity
        residents = [eid for row in plan.per_rank_experts for eid in row if eid >= 0]
        assert len(residents) == len(set(residents)) == ep_size * num_slots
        for eid, count in enumerate(counts):
            if count:
                assert plan.log2phy[eid] >= 0
                if previous.log2phy[eid] >= 0:
                    assert plan.log2phy[eid] == previous.log2phy[eid]
        for rank, row in enumerate(plan.per_rank_experts):
            assert len(row) == num_slots
            assert plan.per_rank_load[rank] == sum(counts[eid] for eid in row)
            expected = tuple((eid, slot) for slot, eid in enumerate(row) if eid != before[rank][slot])
            assert plan.local_loads(rank) == expected
            for slot, eid in enumerate(row):
                assert plan.log2phy[eid] == rank * num_slots + slot
        previous = plan.residency


@pytest.mark.parametrize(
    "rows",
    [
        (), ((),), ((0,), (1, 2)), ((0, 0),), ((0, 1), (2, 0)),
        ((-2, 1),), ((8, 1),), ((True, 1),), ((1.5, 2),),
    ],
)
def test_invalid_residency_is_rejected(rows):
    with pytest.raises(ValueError):
        ExpertResidency(LAYER_KEY, 8, rows)


@pytest.mark.parametrize("num_experts", [0, -1, True, 2.5])
def test_invalid_global_expert_count(num_experts):
    with pytest.raises(ValueError):
        ExpertResidency(LAYER_KEY, num_experts, ((-1,),))


@pytest.mark.parametrize("counts", [[0] * 7, [-1] + [0] * 7, [0.5] * 8, [True] * 8])
def test_invalid_counts_do_not_mutate_previous_residency(counts):
    previous = ExpertResidency.from_owner_shards(LAYER_KEY, 8, 2, 2)
    with pytest.raises(ValueError):
        plan_placement(counts, previous)
    assert previous.per_rank_experts == ((0, 1), (4, 5))


@pytest.mark.parametrize("order", [(0,), (0,) * 8, tuple(range(1, 9)), (0.0,) + tuple(range(1, 8))])
def test_invalid_eviction_permutations(order):
    previous = ExpertResidency.from_owner_shards(LAYER_KEY, 8, 2, 2)
    with pytest.raises(ValueError):
        plan_placement([0] * 8, previous, eviction_order=order)


@pytest.mark.parametrize("rank", [-1, 2, True, 0.5])
def test_local_loads_validate_rank(rank):
    previous = ExpertResidency.from_owner_shards(LAYER_KEY, 8, 2, 2)
    with pytest.raises(ValueError):
        plan_placement([0] * 8, previous).local_loads(rank)


@pytest.mark.parametrize("experts,ranks,slots", [(7, 2, 1), (8, 0, 1), (8, 2, 0), (8, 2, 5)])
def test_initial_owner_residency_requires_uniform_shards_and_valid_slots(experts, ranks, slots):
    with pytest.raises(ValueError):
        ExpertResidency.from_owner_shards(LAYER_KEY, experts, ranks, slots)


def test_residency_snapshots_own_values_and_are_immutable():
    rows = [[0, 1], [4, 5]]
    previous = ExpertResidency(LAYER_KEY, 8, rows)
    rows[0][0] = 2
    assert previous.per_rank_experts == ((0, 1), (4, 5))
    with pytest.raises(FrozenInstanceError):
        previous.num_experts = 9
