# Fused input preparation

## Description
Function: prepare target-model input tokens, positions, sequence lengths, logits indices and padding in one kernel launch, before PCP partitioning and model graph execution.
Formula: position = computed + local_query_index; sequence_length = computed + query_length; logits_index = query_end - num_logits + local_logit_index.
Each request is processed independently; one additional program clears padded sequence lengths and token rows. Prompt-tail and lookahead semantics follow the original kernels exactly.
Supported modes: experimental fixed DSpark (one bonus) and non-speculative Sawtooth. A3 target offline compilation verified; A2/A5 hardware validation pending.

## Parameters
| Parameter | Role | Type / layout |
|---|---|---|
| buffers | In-place input IDs, positions, lengths, padding | contiguous 1D int32/int64/bool |
| states | prompt IDs, computed/prefill lengths, sampled/draft IDs; next-prefill output | existing runner tensors; matrices require inner stride 1 |
| idx_mapping, query_start_loc, cu_num_logits | request mapping and boundaries | contiguous 1D integer tensors |
| total_num_logits, num_tokens, padded_tokens | output extents | positive host integers |
| has_prefill | CPU-known prompt progress | bool |
| num_new_sampled_tokens | bonus count | only 1 supported |

## Constraints
Caller retains existing sample, communication and stream dependencies. No new stream, event, host readback or cross-slot cache.
Input mapping must contain unique valid request-state indices. Boundaries are monotonic with positive query/logit widths; logits cannot exceed query widths.
Static output addresses and buffer ownership are unchanged. Adaptive verification and other speculation methods use the existing path.
Unsupported layout or bonus count returns None before writes. Invalid host capacities raise before launch.
Compilation failure is not silently suppressed.
CED selection, attention metadata, block tables, PCP partitioning and RoPE remain downstream; this operator does not fuse them.

## Origin and Differences
Equivalent to vLLM input_batch.prepare_prefill_inputs, prepare_pos_seq_lens, combine_sampled_and_draft_tokens plus Ascend padding writes.
Reuses intermediate scalar values in registers rather than storing sequence lengths and rereading them in another launch.
Unlike a capture/replay graph, one Triton kernel executes the work.
The request-count launch grid and dynamic loop bounds are runtime values. HAS_PREFILL, BLOCK=256 and LOOKAHEAD power-of-two are constexpr; pointer dtypes and compiler scalar alignment may also specialize. Serving-time compilation counts remain unmeasured.

## Configuration
additional_config.ascend_host_submit.fused_input_prepare: strict bool, default false.
Only active Sawtooth target runner calls use it. Set false to return to the prior preparation implementation while retaining other optimizations.

## Test Cases
test_fused_prepare.py compares actual Triton source through the CPU interpreter with the original kernels, bit-exactly, for cc1/4/16/64, non-speculative and speculative decode, mixed prefill, APC prompt tails and padding.
Includes ModelRunner entry-point on/off comparison and strict config validation.
compile-offline.py emits npubin for HAS_PREFILL=false/true on Ascend910_9391 without executing on a card.
NPU launch, graph replay, full-model real rejection accuracy and TTFT/TPOT measurement remain pending.
