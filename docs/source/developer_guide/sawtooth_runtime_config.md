# Sawtooth runtime configuration

The Ascend plugin supplies Layered PP for the supported DeepSeek models.
Keep the vLLM package at the revision in `.github/vllm-main-verified.commit`.
Changes to the virtual-stage API require a fresh review of the compatibility manifest.

## Configuration ownership

- `additional_config.sawtooth_pipeline`: Ascend scheduler extensions and virtual-stage
  policy (`vllm_ascend.sawtooth.config.SawtoothConfig`). Validation is performed
  once per construction; the frozen object also owns all policy defaults.
- `additional_config.pp_transport.pack_samples`: non-speculative sampled-token
  packing, shared by native and Sawtooth PP. `PPHandler` receives an explicit
  constructor argument. Speculative decoding retains its original protocol.
- `additional_config.ascend_host_submit`: frozen, strictly typed Ascend host
  submission options. The normal Ascend configuration factory validates this
  block; workers and layers retain the resolved values.

All eight migrated options default to **false**. Unknown keys and non-boolean
values are rejected. Old feature environment variables no longer control them.
Operational environment settings (CANN, visible devices, HCCL, OMP, allocator,
cache paths, logging and profiler endpoints) retain their existing mechanisms.

| Previous environment variable | New configuration key |
| --- | --- |
| `VLLM_ASCEND_PACKED_PP_SAMPLES` | `pp_transport.pack_samples` |
| `VLLM_ASCEND_SAWTOOTH_BATCH_SEQ_LENS` | `ascend_host_submit.batch_seq_lens` |
| `VLLM_ASCEND_SAWTOOTH_DIRECT_SHARED_ADD` | `ascend_host_submit.direct_shared_add` |
| `VLLM_ASCEND_SAWTOOTH_BATCH_POSITIONS` | `ascend_host_submit.batch_positions` |
| `VLLM_ASCEND_SAWTOOTH_SAS_STREAM_FASTPATH` | `ascend_host_submit.sas_stream_fastpath` |
| `VLLM_ASCEND_SAWTOOTH_PACKED_INPUTS` | `ascend_host_submit.packed_inputs` |
| `VLLM_ASCEND_FUSED_PCP_BLOCK_TABLES` | `ascend_host_submit.fused_pcp_block_tables` |
| `VLLM_ASCEND_FUSED_ROPE_GATHER` | `ascend_host_submit.fused_rope_gather` |

The launcher's `ENABLE_*` shell substitutions are replaced by literal fields in
`sawtooth_pipeline`. `PACKED_STAGE_CARRY` and `DECODE_QLI_METADATA_REUSE` had no
implementation in the source snapshot and were explicitly disabled; the new
launcher drops those ineffective assignments.

## Preserved behavior

- Three physical round slots, early admission, prefill overlap and PD pairing
  retain their existing scheduling rules and applicability checks.
- Single decode pad splitting and native decode stagger remain mutually
  exclusive. The baseline launcher selects pad splitting, not native stagger.
- Immutable request versions, cancellation/preemption invalidation, KV writes,
  graph/dummy handling and slot lifetime checks are unchanged.
- SAS reuse retains clone ownership and `record_stream`. The fast path omits
  a wait only when producer and consumer use the same stream. Cross-stream
  consumers still wait for the producer event.
- Packed inputs retain the active-Sawtooth, non-speculative and
  non-adaptive-verification checks. Direct shared addition remains an
  out-of-place operation and requires Sawtooth to be enabled.
- Fused RoPE gathering retains all existing graph, decode, metadata and
  non-speculative conditions. PCP block-table gathering retains its warmup and
  capture/fallback rules.
- Unsupported parallel configurations still fail through the existing
  capability validator. This refactor does not enable new DP/PCP combinations.

## Launchers and comparison

See `examples/sawtooth_runtime/run_deepseek_v4_flash_{native,sawtooth}.sh`.
They use the same source trees, model, MBT=16384, HCCL buffers=2048 MiB, PCP8,
MC2 and FULL_DECODE_ONLY. Native PP uses its original automatic graph sizes and
standard scheduler. Its transport and host-submit options default to off. The
Sawtooth launcher selects explicit capture sizes and enables its optimizations.

The scripts deliberately use `FULL_DECODE_ONLY`, with static and super kernels
disabled. They do not include the later decode-tier experiment. Profiling is
configured but starts only when requested through the profiling endpoint.

This delivery is code/build/CPU validated only. NPU service startup, numerical
equivalence and performance regression require a later authorized device run.

## Baseline provenance

The source snapshot comes from the deployed
`host-dispatch-20261130/direct-shared-add-candidate/sources` trees, not from a
fresh upstream update. The core vLLM snapshot matches commit
`1c341db550f69dc94d40f0e2508fb7670fd46d74`. Ascend starts from
`891a46c8e8b52c8402f989b97a4a6331f8f2eab9` plus the five deployed host-submit
files preserved in a separate baseline commit. This separation lets reviewers
distinguish existing optimizations from the configuration refactor.
