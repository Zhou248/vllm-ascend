# Multi-worker expert offload with MRV2 eager and FULL decode

## Scope and validation status

The runtime connects the existing owner storage, global routing snapshots,
LRC and deterministic placement planner. Supported runtime topologies are
TP>1/DP1 and TP1/DP>1 with static EP size P=TP*DP, in one container and PID
namespace. Runtime admission follows the actual EP group size.

Ascend 950 uses W4A8MXFP and W8A8MXFP. A3 uses per-channel dynamic W4A8
and W8A8. A3 runs the native scheme on each owner row before publishing
the NZ storage. W4A8 transfers both scale biases, including those computed
from compressed tensors. W8A8 transfers the FP32 GMM1 scale created during
post-processing. The full pool and resident slots use identical field sets.
The two-device A3 test uses generated ModelSlim checkpoints in eager mode.
Run `pytest tests/e2e/pull_request/two_card/test_expert_offload_a3.py` in an
A3 environment with two visible devices. The test matches the communication
method on the non-offloaded reference to isolate weight movement. It does
not establish parity with the automatic reference dispatch policy. The MXFP
results below refer to A5.

CPU tests use real 2/3/4/8-process Gloo exchanges with native-layout and ACL doubles.
They verify physical bytes and deterministic weighted outputs, not real NPU GMM
precision or full-model accuracy. Separate hardware checks on the target stack
used a generated three-layer Qwen3MoE MXFP4 checkpoint (H=1024, I=256, E=8,
top-k=2, one resident slot per worker). TP4/DP1 and TP1/DP4 each matched all
62 generated token IDs and selected-token logprobs exactly across seven requests,
with both owner and resident execution observed. TP2/DP1 and TP1/DP2
also matched all 27 generated tokens and selected-token logprobs exactly across
three requests each, using the same reference policy.

Those checks used a test-only worker extension to select AllToAll in both
reference and offload workers. The ordinary automatic MC2 reference did not
match this checkpoint (three requests differed for TP4 and two for DP4).
This is evidence for the same-communication offload path, not for numerical
equivalence across MC2/AllToAll or arbitrary production checkpoints. The driver
below keeps the ordinary reference policy; it does not silently apply that
test override. Production checkpoint acceptance and performance measurements
remain separate work.

The single-worker local path and its existing graph hooks remain available.
DP-only graphs and speculation, distributed DSpark expert pools, fault tolerance,
combined TP>1/DP>1 and cross-container/node execution
are rejected. EPLB, elastic EP, SP, biased/fused shared experts and the existing
offload configuration conflicts remain unsupported.

## Runtime order

1. The production weight-creation hook supplies the resolved topology, actual
   EP group rank and model/backbone/layer namespace to each binding.
2. After native loading, workers create a separate Gloo control group with a
   300-second operation timeout. The native EP group is neither changed nor
   destroyed. TP-only execution checks identical TP/EP/MC2 rank order.
3. Workers agree on layer order, native field layouts, capacity, topology and
   LRC parameters. Different containers/PID namespaces fail before source mapping.
4. Each owner publishes exact prepared native bytes into anonymous memfd regions.
   Descriptors are exchanged over the control group; peers map the regions through
   `/proc/PID/fd/FD`. Only metadata is serialized. Each directory is sealed after
   all owners and fields validate, and the owner releases its private prepared copy.
5. The runner preserves its real local token count before TP padding. Global
   offload keeps DP coordination enabled. Idle, dummy and profile rows contribute
   zero routing history; TP token partitions contribute each real token once.
6. Before MoE prepare, TP-only decode selects MC2 if every layer fits the
   global slot budget and the execution size fits standard MC2. Other batches
   use AllToAll. A FULL graph always captures resident MC2, including warmup.
7. Prefill on any active rank and all-dummy/profile forwards use complete owner
   shards. Decode snapshots are gathered in EP rank order and observed once by the
   existing LRC. A global overflow proposal selects owner mode on every rank.
8. Resident loads materialize without publishing a map. Every rank, including idle
   and zero-miss ranks, joins READY after copies finish. Then each local slot map
   and the complete logical-to-physical map are committed.
9. Resident IDs are `rank*S + slot`; owner mode uses global logical IDs and
   `E/P` local rows. Padding route weights are zeroed; resident padding uses a
   valid cached expert. Owner mode preserves valid profile routes to keep the
   dummy workload distributed and clamps invalid padding IDs. Finalize removes
   TP padding.

Source mappings are not pinned tensors. On NPU, each worker owns two pinned
staging banks, independent of TP size. Let `B` be the largest sum of physical
field sizes for one expert across layers, rounded up to a multiple of 64 bytes.
Each worker reserves `2 * experts_per_bank * B` bytes. The positive integer
`expert_offload_config.experts_per_bank` defaults to `2` and must match across
ranks. It controls byte capacity, so a batch can span fields and expert IDs.
Setting it to `1` still uses both banks. Local copies bypass staging.
One persistent packing thread and three native helpers split each bank along
64-byte cache lines. All four finish before H2D submission. While that bank
transfers, the same threads pack the next bank. An event protects each bank
against reuse, and the load stream drains before READY publication or source
release.

At bootstrap the worker resolves the physical NPU and intersects its topology
CPU list with the calling thread's allowed CPUs. Devices sharing a list use
separate slices when each can retain at least four CPUs. The packing threads
inherit this affinity. Pinned allocation and the owner's first writes to shared
pages run under the same temporary mask. The original mask is restored after
each scope. For A3 link matrices without a CPU column, workers split the allowed CPU set by physical device ID when each can retain four CPUs. This fallback does not guarantee NUMA locality. If topology is unavailable or fewer than four local CPUs are
allowed, packing retains the existing affinity. Memory placement is best effort.
The staging code does not migrate existing pages.

During NPU bootstrap, each rank prefaults every peer mapping once with
Linux `MADV_POPULATE_READ`, falling back to one read per page when the
advice is unavailable. This moves first-access work to startup and adds
page-table memory in each process. It preserves the shared physical bytes.
The startup log reports `peer_prefault_bytes`, `prefault_ms` and
`fallback_shards`. Pages can still be reclaimed later.

On A3 and Ascend 950 with CPU binding enabled, the final worker binding after graph
capture takes precedence over the initial mask. The four H2H threads use
distinct physical cores from the worker's final CPU pool. When at least eight
physical cores are available, the other threads in this worker avoid those
four cores and their SMT siblings. With four through seven cores the worker
keeps its full pool and the four copies share it with other work. If fewer
than four cores are available or binding fails, the worker keeps its normal
affinity. Check `packing_cpus` in the startup log for the final masks in
the same thread order as the per-fill statistics.

`expert_offload_config.log_h2h_stats` enables per-fill diagnostics on each
rank. The native copy path samples a steady clock and Linux
`getrusage(RUSAGE_THREAD)` only when enabled. Logs are emitted after the
stream drains so formatting stays outside the overlap window.

Native batching reduces Python/native crossings while retaining descriptor and
allocation boundaries; it does not combine all fields into one DMA operation.
Copies preserve physical NZ padding and packed scales without registering all
shared pages. CPU execution retains the existing transport.

The native helper builds once at coordinator initialization through the PyTorch
C++ extension loader and requires a C++17 compiler, Ninja, torch-npu headers and
the matching CANN runtime (`libascendcl.so`). Build/load failures are surfaced;
there is no silent fallback.

A failed in-place load may already have overwritten resident bytes. All workers
fail the round without committing a new map; the coordinator becomes unusable
until workers restart. Retrying with the old map is unsafe. Shutdown drains the
pool and device work before releasing mapped views, file descriptors and the
job-owned control group. Anonymous regions disappear when their last reference
is released; there is no shared path cleanup or global service configuration.

## Configuration

Use the typed additional config. `num_device_experts` remains slots per worker.
Require `top_k <= P*S < E` and `E % P == 0`, with linear native EP placement and
expert-internal TP=1. Enable `--enable-expert-parallel`. DP-only runs require
`--enforce-eager`. TP-only runs support both eager and FULL decode.

```json
{
  "enable_fused_mc2": 0,
  "expert_offload_config": {
    "enabled": true,
    "num_device_experts": 32,
    "host_storage": {"mode": "global_sharded"}
  }
}
```

Set TP>1 with DP=1, or TP=1 with DP>1, using the existing upstream flags. Adjust 32 to the
checkpoint's expert count and top-k. The two shared owner-pool buffers contain
`E/P` experts each and are reused across compatible layers; account for both
buffers and per-layer resident weights in the NPU memory budget.

## TP-only DSpark

For DeepSeek V4 and V4.1 use the same checkpoint and TP size for the target
and draft. See the [TP2 example](../../user_guide/configuration/additional_config.md#expert_offload_config).
The draft retains its own native weights and communication policy. Its eager
forward does not contribute to the target's expert cache history.

With five draft tokens, a full target verification has six rows per request
including the anchor. A graph padded to two requests needs room for up to
`2 * 6 * 6 = 72` routes at top-k 6. This fits 42 slots per rank on TP2 if the
standard MC2 token limit also admits 12 rows. Three requests need up to 108
routes and use eager AllToAll. Incomplete or mixed verification batches skip
the verification graph. Ordinary one-token decode remains eligible.

## TP-only FULL decode

Remove `--enforce-eager` for graph execution. For TP=EP=2, DP=1, S=42,
top-k=6 and a scheduler limit of at least 16 requests, one example is

```bash
--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,4,8,12,14]}'
```

Use the same offload configuration as above with `num_device_experts` set
to 42. `enable_fused_mc2=0` allows ordinary MC2. A descriptor of size G is
eligible if `G * top_k <= TP * S` for each layer and G fits standard MC2.
Here G=14 fits exactly. Larger batches run eager AllToAll. Decode without
a captured bucket can still use eager MC2 when its execution size fits.
Prefill, mixed batches and profiling use eager AllToAll.

The runner snapshots the real DP row count R before padding. TP rank r
owns `clamp(R - r * L, 0, L)` real rows, where `L = ceil(G / TP)`.
The graph computes the active mask from the device count on each replay.
It copies that count and routes to pinned buffers in stream order. The host
callback follows the same route, plan, load and READY protocol as eager.
A rank with zero source rows can still receive work and must join every
collective. Any overflow after MC2 admission is fatal. The graph cannot
change the communication algorithm while executing.

Run `tests/e2e/pull_request/two_card/test_expert_offload_tp_graph.py`
on two Ascend 950 devices to compare FULL against automatic eager offload.
The test uses a generated checkpoint and checks padding, admission at the
boundary, overflow, and graph reentry.

## Output acceptance

First run the relevant CPU mock suite, including
`tests/ut/distributed/expert_transfer/test_eager_distributed.py`.
The 2/3/4/8-process cases cover both MXFP layouts and topology families, zero-miss rounds,
remote resident churn, unequal real rows, overflow, mixed prefill/decode,
all-dummy input, partial-load failure, map nonpublication and resource release.
The TP round-trip tests cover TP=1/2/3/4/8, including zero, fewer than TP,
exact multiples and nonmultiples greater than TP. Control bootstrap tests also
check actual EP rank order and close only the job-owned Gloo group.

The checkpoint driver accepts a JSON object of `LLM` keyword arguments, including
the actual model path, quantization, TP/DP and model-specific additional config:

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 python examples/offline_inference/expert_offload_eager_accuracy.py \
  --engine-config /home/l00955465/eager_tp4.json --slots 32 \
  --output /home/l00955465/eager_accuracy_tp4
```

Select exactly TP*DP reserved devices before running; the numbers above are examples.
Run again with a TP1/DP4 engine config and a separate output directory. The driver
follows upstream's process-per-DP-rank bootstrap and uses fresh workers for the
offload-disabled and enabled phases. Seed, prompts, weights, quantization and
topology are identical; greedy token IDs must match. Selected-token logprobs are
also checked, with explicit adjustable `--logprob-atol` and `--logprob-rtol`
(both default to 0.01). These defaults are acceptance settings, not measured
precision claims. This driver does not dump full logits.

Keep `baseline.json`, `offload.json` and `comparison.json`. When a baseline needs
a separate run because of memory limits, use `--phase baseline`, then
`--phase offload --reference /path/to/baseline.json` with otherwise identical
settings. A source-branch or different-topology comparison is a separate
compatibility check and does not replace the same-target/same-topology reference.

If token IDs diverge, locate the first differing step and capture teacher-forced
layer outputs/logits under the same prefix before changing numerical tolerances.
After these cases pass on NPUs, expand batch sizes and resident-capacity
boundaries. Graph replay and optimized transfer backends are later work.
