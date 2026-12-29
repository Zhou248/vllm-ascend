# Sawtooth runtime configuration

The Ascend plugin supplies Layered PP for the supported DeepSeek models.
Use the matching Layered PP branch of vLLM. Run the interface check before serving.
Changes to the virtual-stage API require a fresh review of the compatibility manifest.

## Configuration ownership

- `additional_config.sawtooth_pipeline`: vLLM scheduler extensions and virtual-stage
  policy (`vllm.v1.layered_pp.config.SawtoothConfig`). Validation is performed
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

## Using the paired branches

Use the same feature level of the two Layered PP branches. Run
`python tools/sawtooth/verify_baseline.py ../vllm` from vLLM-Ascend
to verify the paired interfaces before starting a worker. A missing or
incompatible adapter rejects Layered PP during initialization.

The A5 example in `examples/sawtooth/run_v41_a5_dspark3.sh` uses three
live slots, native decode staggering and DSpark verification. Its group
boundaries are 0, 10, 20, 32 and 40. Single-batch padded decode splitting
and native staggering are mutually exclusive. Each stage retains its KV
and transport leases until the outstanding work retires.

Compare with native PP using identical weights, request order, prefix
state, graph budgets and speculative settings. Check output tokens and
acceptance before comparing throughput.
