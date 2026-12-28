# Sawtooth native-style batching snapshot (2026-11-26)

This branch publishes the complete code used for the native_batch experiment,
including the existing PCP8/DSpark adaptations and HangqiDuan physical-round
scheduling history. It is an experimental branch, not an upstream release.

## Paired repositories

- vLLM base: 78ad019f1ba02d63078b5c0bace0d0a3dc9ba7d5.
- vLLM Ascend: 91d74f0b166446dd6e0b3f90694444a77744121a.
- Both repositories expose branch `codex/sawtooth-native-batch-20261126`.

## Policy

`Scheduler._sawtooth_request_cap` returns the normal maximum running-request
capacity. `_sawtooth_pair_budget` returns None. Ready requests are therefore not
partitioned into cohorts by these sawtooth-specific heuristics. Token budgets,
normal KV allocation/admission, request dependencies and the sawtooth ownership
ledger still apply. This imitates native PP batch capacity; it does not replace
the sawtooth execution lifecycle with native PP.

Disabling pair-budget prediction also removes its conservative KV-pressure
reservation. Mixed/recompute workloads can therefore preempt where the original
pair-balancing policy avoided preemption. The pure-decode benchmark below had no
preemption; it does not establish performance or equivalence for all workloads.

## Measured configuration

DP1 / TP1 / PCP8 / PP2, 16 logical NPUs, W8A8, MC2=1, three physical slots,
async scheduling, FULL_DECODE_ONLY, max_num_batched_tokens=10240,
max_num_seqs=64. DSpark, static kernels and super kernels were disabled.
Ordinary decode graph execution remained enabled.

Input 131072, output 1024, data_num=concurrency, requested prefix reuse 100%,
seed 42. Each point resets cache, warms the prefix with one output token, then
runs the measured wave. Actual input length including template was 131155.
The experiment froze the generated data; the public generator's 100% prefix
path alone does not reliably freeze data using seed 42.

| Concurrency | TPOT per round (ms) | Mean (ms) |
|---|---|---|
| 8 | 41.0822 / 41.1765 / 41.1688 | 41.1425 |
| 16 | 46.3442 / 44.0872 / 44.5437 | 44.9917 |

All six points succeeded, with 72 requests and 1024 output tokens per request.
Service variants were tested sequentially, not in randomized service order.
These values are not a fresh native-PP-vs-sawtooth comparison and are not a
guarantee for a different dataset or cache/warmup state. Full numerical model
equivalence and DSpark performance were not established by this experiment.

## Launch and validation

`examples/offline_inference/ascend/run_sawtooth_native_batch_no_dspark_mc2.sh`
preserves the tested launcher settings and source paths on the original machine.
Review its local model/environment/source paths before using it elsewhere.
The profiler is configured but capture must be started explicitly.

The runtime scheduler is byte-identical to the measured snapshot:
SHA256 `3fff10f8e2503b72f99e50d5c5fc3841843f2da52a70bb0879f0fe654ef4ee51`.
Publication changes outside runtime code align test expectations with the new
batch policy and document the measured scope. Existing CPU policy checks (12)
and independent ownership-ledger tests (18) passed in the experiment.

Publication validation: 61 scheduler tests passed (CPU-only, no model/device
execution), including in-flight ownership, cancellation, mixed admission and
KV-pressure behavior. The test module was run outside repository-wide conftest
using the unchanged shared scheduler fixtures. The launcher passed `bash -n`
and `CHECK_CONFIG_ONLY=1`. Runtime source was not reformatted: its pre-existing
import-order lint warning remains, so this is not a claim of clean repository-wide
lint or CI.

AI assistance was used to prepare this publication. No running service was
stopped or changed to publish this branch.
