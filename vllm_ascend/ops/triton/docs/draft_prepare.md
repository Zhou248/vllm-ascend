# Draft preparation

## Description
- Function: exact data movement and integer address conversion for DeepSeek V4.1 DSpark eager preparation.
- Formula: valid slot s -> (floor(s / block_size), s % block_size); negative slot -> (-1,-1). HC output y[n,c,h]=x[n,h]; mix[n,c]=1 if c=0, otherwise 0.
- Algorithm: contiguous flattened output partitions; each element is written exactly once. HC expansion and mixing-weight initialization share a launch.
- Supported modes: CPU Triton interpreter tested; Ascend910_9391 offline compilation passed. Real A3 execution and other devices remain unvalidated. Production integration uses eager DSpark only.

## Parameters
|Parameter|Role|Meaning|Type/layout|
|---|---|---|---|
|slots|input|Linear physical cache slots|contiguous int32/int64 [N]|
|block_size|attribute|Positive cache block width|integer|
|coordinates|output|Physical block and offset|fresh int32 [N,2]|
|hidden|input|Embedding after optional sequence sharding|contiguous FP16/BF16/FP32 [N,H], H>0|
|hc_mult|attribute|Hyper-connection multiplicity|integer 1..16|
|expanded|output|Copied HC states|fresh [N,HC,H], input dtype|
|pre_mix|output|One-hot initial mixing weights|fresh FP32 [N,HC]|

## Constraints
Unsupported layouts return None before launching or mutating any tensor; the caller keeps the original implementation.
Empty inputs are supported. Inputs are read-only; output buffers are per-call, never reused across active slots.
The A5 packed KV writer remains before coordinate conversion and is unchanged.
No sampling, request ordering, communication fence, KV addressing semantics or asynchronous buffer lifetime is relaxed.
The model enables this path only with additional_config.ascend_host_submit.fused_draft_prepare=true AND speculative_config.enforce_eager=true. Default is false.
Graph execution deliberately retains the old path. No graph-speedup claim is made.

## Origin and Differences
New kernels replace the slot clamp/divide/remainder/stack/cast/mask chain and HC repeat/zero/first-column-fill chain in DeepseekV41DSparkModel.
No floating-point reduction or approximate arithmetic is introduced.
This is a draft-model optimization, not inherently exclusive to sawtooth PP. A fair future native comparison may enable the same flag.

## Specialization
Runtime token counts use do_not_specialize; hidden width, HC multiplier, block size and tile size are constexpr.
Dtypes and pointer alignment classes can still create variants. Production shapes H=5120, HC=4, block=128 were compiled offline for int32/int64 and FP16/BF16/FP32.
No new warmup registry is added; normal startup profiling/warmup may encounter the kernels. Actual runtime compilation coverage is unverified.
Offline compilation is not proof of matching every runtime alignment variant.

## Tests
CPU interpreter cases include empty/non-tile-aligned shapes, negatives and integer limits, BF16 bit patterns, independent outputs, unsupported-layout fallback, SP model integration and A5 packed-writer bypass.
See test_draft_prepare.py and test_draft_extra.py in the experiment root.
Real-device tests are prepared under tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_draft_prepare_npu.py but have NOT run.
Accuracy: exact equality for indices and copied tensor bits. Performance: not measured on NPU.
