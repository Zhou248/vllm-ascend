# Deterministic expert placement and global LRC observation

## Status and scope

Step 3 adds CPU planning and a binding adapter on top of the topology and
canonical-storage contracts. The planner itself performs no distributed I/O.
The [multi-worker eager coordinator](expert_offload_eager.md) now supplies shared
bootstrap, routing exchange, transfer, READY and mapping publication. Global
graph startup and unsupported topology combinations remain guarded.

Implemented components:

| Component | Responsibility |
| --- | --- |
| `global_routing.py` | Immutable real-row snapshots, complete-rank validation, ordered global LRC observation |
| `multi_card_planner.py` | Immutable global residency, load-aware assignment, stable slots, exact local misses |
| `LayerOffloadBinding.plan_global_expert_loads` | Validate committed inputs, observe current LRC, return a proposal without weight or map writes |

The optional `expert_offload_config.balance_transfers` flag applies to
`global_sharded` execution and defaults to false.
See [topology](expert_offload_topology.md) and
[canonical storage](expert_offload_storage.md) for the previous contracts.

## Inputs and capacity

`E` is the global logical vocabulary, `P` the EP size, and `S` the number
of resident slots per worker. Total resident capacity is `C=P*S`.
`num_device_experts` still means `S`, not `C`.

`ExpertResidency` contains a model/role/layer/layout namespace and an immutable
`P x S` matrix of global expert IDs. A logical expert may occur at most once
globally; -1 denotes an empty slot. Its inverse is:

```text
log2phy[expert] = rank * S + local_slot
log2phy[nonresident_expert] = -1
```

`from_owner_shards` constructs the initial snapshot from the first `S` experts
of each canonical shard, matching binding initialization. Subsequent placement
does not consult canonical owners. Remote experts may reside on any EP rank.

Planning supports holes for cold-start tests. A binding starts with all slots
occupied, retains a complete cache, and its existing loader continues to require
a full local row. An empty planning slot is not a valid dispatched expert.

The previous snapshot must be the last globally committed snapshot. The binding
checks its namespace, global vocabulary, EP size, local capacity, and equality
with its own current local slots before touching LRC history. A future
coordinator must establish cross-rank agreement and reject stale rounds;
a local equality check does not establish distributed agreement.

## Ordered routes preserve the current LRC

`RankRoutingSnapshot.from_cpu` accepts only a two-dimensional integer CPU ID
tensor, optional matching CPU scores, and explicit `num_tokens`. The latter is
the real-row prefix before padding. Use zero for idle/dummy/profile input.
No implicit NPU copy or synchronization occurs. Snapshots own tuple values,
so reusing the source pinned host buffer cannot change an existing proposal.

`merge_rank_routes` requires exactly one snapshot for each rank in
`0..P-1`, even when a rank has no routes. Arrival order is ignored. It validates
all ranks before LRC is called, then concatenates observations in ascending EP
rank and original token order.

For each row:

- Only IDs in `[0,E)` contribute to global route counts.
- Duplicate routes count separately for load and recent frequency.
- A row with no valid routes is omitted completely, without aging history.
- Partial invalid rows retain original score positions.
- Valid routes require finite scores when scores are supplied.
- Scores cover every observed rank or are omitted everywhere. Empty and fully
  invalid ranks do not need scores.

The resulting real rows are passed to the existing `LRCExpertCachePolicy.observe`.
This retains its exact semantics:

| LRC quantity | Global observation meaning |
| --- | --- |
| Step | One increment per retained real token row in rank/token order |
| Recent window | Last `cache_recent_window` retained rows globally |
| Frequency | Route multiplicity within that window |
| EMA | Decay once per retained row; each hit expert receives one update per row |
| Last-used | Global ordered token step of the latest hit |
| Router score | Last valid route score in the same ordered traversal |
| Victim order | Increasing hotness, then last-used step, then expert ID |

Counts alone cannot reproduce this history. Equal aggregated counts with
different token order can produce different EMA, last-used values and victims.
No old `observe_global_counts` or `hotness_array` policy API is introduced.

Physical TP does not add a multiplier here. The future prepare/runner integration
must provide each real logical token partition once; duplicated snapshots of the
same token stream would double-count it.

## Deterministic placement

Given identical previous residency, ordered observations and LRC state, all
workers compute the same proposal:

1. Sort active experts by decreasing route count, then increasing expert ID.
2. If more than `C` are active, admit the first `C` for diagnostics and record
   the rest in `unassigned`. The proposal cannot execute.
3. Reserve rank and slot for every admitted expert already resident. Reserve all
   such hits before assigning any miss.
4. Assign new experts in the sorted order to a rank with remaining capacity,
   minimizing `(admitted route load, rank ID)` by default. With
   `balance_transfers=true`, minimize `(new copies, admitted route load, rank ID)`.
   Each missing expert costs the same number of bytes within a layer. Two ranks
   with sufficient available slots differ by at most one copy per round. A
   rank with many protected hits can run out of slots earlier. This policy
   trades potential compute imbalance for a shorter transfer phase.
5. Retain previous inactive residents until space is needed. Fill the lowest empty
   slot first; otherwise evict the coldest nonactive resident according to the
   current LRC ordering.
6. Compute the immutable global inverse map and per-rank admitted route loads.
   `local_loads(rank)` returns only changed nonempty slots as
   `(global expert ID, local destination slot)`.

The all-hit reservation tightens the source algorithm's stability: an earlier,
heavy miss cannot occupy capacity and force a later light hit to move.
This is a residency-first policy. Existing hits may preserve load imbalance;
no optimal bin packing or measured performance improvement is claimed.

The planner uses the existing bulk `choose_victims` over the global vocabulary.
It retains the target LRC's score precision and last-used/ID ties, rather than
reimplementing the old source policy. New miss order is route-count/ID order;
the LRC order controls eviction. The original single-worker eager/graph
`plan_expert_loads` path remains unchanged.

## Transfer wait accounting

Set `expert_offload_config.log_transfer_wait=true` to enable measurement
with either placement policy in `global_sharded` mode. The default is false.
When disabled, workers skip clock reads and statistics and use the original
failure-only READY packet.

When enabled, EP rank 0 emits one cumulative `[EXPERT-OFFLOAD-WAIT]` line at the last
registered layer of a resident forward. The counters start at coordinator
creation. Subtract snapshots at the boundaries of a measurement window.

- `resident_rounds` counts committed layer calls with real routes in eager
  or FULL replay. Full-owner prefill, overflow, empty rounds and failures
  are excluded. `transfer_rounds` counts those with at least one global miss.
- `loads_per_rank` counts changed expert slots in EP rank order.
- For a transfer round, each worker timestamps its arrival after materialization
  (including staged copy completion) and before the existing READY gather.
  Same-container workers share the host monotonic clock. The gather carries
  timestamps and load counts, including those from workers with zero misses.
- `wait_ms_per_rank` accumulates `max(ready_ns) - ready_ns[rank]` in milliseconds
  over transfer rounds. `fast_rank_wait_total_ms` sums these per-rank waits.
  With two ranks this is the sum of absolute READY differences, even if the
  faster rank changes. With more ranks it measures aggregate idle rank-time.

The skew includes host scheduling, staging and differences in when workers
exit planning. It excludes the READY collective duration. Compare it with
end-to-end latency, throughput and total loads when evaluating the policy.

## Proposal, observation and commit are separate

`plan_global_expert_loads` updates LRC history exactly once for the supplied
global round, including a real round that overflows. It does not call a transfer
backend, change `slot_to_expert`, update host/device maps, or modify native
EPLB state.

`Placement.local_loads` refuses an overflow proposal on every rank. Callers must
coordinate the full-owner fallback before copying any rank's partial proposal.

A later coordinator must own round identity and exactly-once observation.
Calling this adapter twice for the same round would observe the same real tokens
twice. A transfer retry should reuse its existing proposal, not invoke observation
again.

The remaining runtime sequence is:

```text
collect complete real-route snapshots
    -> validate committed global state
    -> ordered LRC observation and deterministic proposal
    -> agree resident versus complete-owner fallback
    -> load native bytes
    -> all-rank READY / failure handling
    -> publish global residency and dispatch mapping
```

The planner stops at proposal generation. The eager coordinator implements
process-shared bootstrap, READY/commit and dispatch mapping, using real-row
metadata from MRV2 before TP padding. Global graph admission remains future work. An old map after
a failed in-place copy does not imply old slot bytes survived; the coordinator
still needs a fatal or recovery protocol.

## Configuration

Existing user-facing configuration is unchanged:

| Setting | Meaning |
| --- | --- |
| `enabled` | Existing expert offload enablement |
| `num_device_experts` | Positive per-layer, per-worker resident capacity `S` |
| `host_storage.mode` | `local`, or single-container `global_sharded` for TP>1/DP1 and TP1/DP>1 eager |
| `parallel_config.expert_placement_strategy` | Existing upstream `linear` placement defines canonical checkpoint shards |

LRC tuning stays in binding constructor options, not JSON config or environment
variables. Defaults remain recent window 32, EMA beta 0.9, recent/EMA/router/age
weights 1.0/0.5/0.3/0.01, and statistics interval 0. Its cache-size metadata is
global `P*S` for global observation; `S` is unchanged for the single worker.

## Validation and hardware follow-up

The CPU suite covers deterministic ties, cold starts, persistent inactive experts,
all-hit reservation, exact capacity/overflow, immutable snapshots, invalid
namespace/geometry, and 450 seeded workload transitions across EP1/EP2/EP4.
It compares merged LRC history field by field with ordinary ordered observations,
including duplicate and invalid routes, padding, idle ranks, missing ranks and
missing/nonfinite scores.

Binding integration covers TP-only and DP-only topology contracts, EP2/EP4, and
MXFP4/MXFP8 using CPU ACL/layout doubles. Replicated bindings produce identical
plans without weight/map writes; explicit test-only application then checks every
native field's physical bytes and a repeated zero-miss round. This is not a real
distributed READY protocol or NPU execution.

The current implementation round passed 716 CPU tests, including 98 new cases.
The repository formatter was attempted but its Ruff hook download was blocked by
an HTTP proxy 407 response. See the task verification record for separate lint
and documentation checks.

Before enabling runtime, require real multi-process and NPU validation:

1. Supply exact real token partitions for TP-only and DP-only, including four workers; compare global
   histories and proposals on every rank, including idle and zero-miss ranks.
2. Inject load and READY failures; prove no worker proceeds with a partial map.
3. Compare native MXFP bytes and logits with offload disabled for repeated cache
   churn, prefill and global overflow.
4. Validate prepare/dispatch/combine/finalize with the physical `P*S` map.
5. Add MRV2 graph replay and graph/eager transitions after the eager path works.
