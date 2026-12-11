# Sawtooth DSpark draft graph
Enable sawtooth_pipeline.enable_dspark_draft_graph (boolean, default false)
in additional_config together with speculative_config.enforce_eager=false.
Requires the matching Zhou248 vllm and vllm-ascend branch
codex/dsv41-dspark-host-submit-20261210.
The validated path is DeepSeek V4.1, DP1/TP1/PCP8/PP2 with two virtual stages.
Only the terminal physical/virtual stage owns draft capture and replay.
Dedicated stable query-start storage, stage identity, capacity and captured-address
guards preserve context KV writes, padding and rejection processing.
Native PP retains the upstream graph path. Existing async scheduling is unchanged;
this change does not introduce low-concurrency forced coalescing.
Node101 synthetic 7-draft/4-token-step tests: cc4/data8, cc8/data16, cc16/data32,
three scored repeats after warmup per case, 336 requests, no errors or preemption.
Total-throughput median gains versus native with draft graphs: 2.6%, 7.4%, 9.6%.
CC4 TPOT remains 3.5% slower. KV capacity differs between layouts.
Synthetic performance is not real-sampling correctness validation.

