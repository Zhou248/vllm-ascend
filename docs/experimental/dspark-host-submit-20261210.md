# DSpark target metadata preparation fusion
Date: 2026-12-10

## Scope and evidence
Parent: runs/20261210-dspark-host-submit-v2.
Profile: parent/profiling/user, 20261210150944.
No running service was stopped or switched. No NPU execution or performance validation was performed.

Rank0/8 timeline audit: same host thread, CPU aten calls sorted by start within each group.
Rank0 copy_: 26157 calls, longest same-name consecutive sequence 10.
Rank8 group-only copy_: 25941 calls, longest sequence 3.
These are PyTorch invocation counts, NOT equivalent to DMA count or removable critical-path time.
Nested events can interrupt apparent same-name runs. Whole-trace rank8 copy count33157 includes sample/outside-group work.
Most rank8 masked_fill calls are outside the target group intervals, so they are not indiscriminately fused into group metadata.
All-rank aggregate counts are in all-ranks-operator-counts.json.

## Changes
1. A3 target slot preparation: compressed physical slots, padding validity, C2 odd positions, optional skip-update, block/offset and flat slot outputs in one _target_slots launch.
2. A3 C2 ring preparation: query lengths, live rows, used tokens, five ring rows, complete mask and source positions in one _target_ring launch.
Both write caller-owned original buffers. No cross-slot scratch, new allocation or change to stream/lifecycle semantics.
C2 cosine/sine gather remains after metadata producer. A5 packed path remains unchanged.
Unsupported dtype/layout/device falls back to original implementation.
Feature is default false, additionally gated on sawtooth enabled.
Request/token sizes are runtime arguments to avoid specialization per input length.

## Deliberately not combined
- Metadata producer output copies: graph-address and cache-ownership constraints need separate validation.
- Copies across group communication or layer dependencies.
- CPU-to-NPU staging with device-only calculations.
- Draft sampling masks and per-layer operators, merely because their names match.
- Existing safe KV clearing, cancellation, replay and slot-lifecycle checks.

## Launch
bash /mnt/share/z00909726/deepseek-sawtooth-v034/run_deepseek_v41_flash_sawtooth_target_metadata_fused_dspark_synthetic_4of7.sh

Same W4A8, DP1 TP1 PCP8 PP2, 10/10/10/10, three slots, native async,
DSpark7 synthetic advancement4, OMP1, port14752, gpu utilization0.85, prefix OFF.
Includes parent draft fusion/metadata-v2/PD settings.
Additional config: ascend_host_submit.fused_target_metadata=true.
Profiling: this directory/profiling/user.
Existing service must be stopped by the operator before launching; script does not kill processes.

## Validation
108 CPU/interpreter tests pass, including negative slots, ratios1/2/4/128,
padding, empty inputs, skip-update, strided output rows, mixed int32/int64 and guard fallback.
10 A3 Ascend910_9391 offline variants generate npubin.
Regression: 942 pass, 2 failures. Both failures reproduce on parent:
test_decode_scope_excludes_capture_dummy_prefill_speculation_and_device_producer
test_global_decode_scope_keeps_capture_dummy_and_prefill_guards
Do not report all regression tests passing.
AST and bash syntax pass. Launcher parameters normalized against parent and checked equal.
Actual NPU startup/correctness/performance NOT yet validated; this is an experimental candidate.

## Rollback / experiment
Set fused_target_metadata=false for same-source ablation, or use rollback.sh to launch parent.
Expected new device names: _target_slots and _target_ring.
Compare same requests, acceptance, preemption, warmup and measured wall-time; fewer operators alone does not prove lower TPOT.
