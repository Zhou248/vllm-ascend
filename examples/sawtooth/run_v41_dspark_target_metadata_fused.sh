#!/usr/bin/env bash
# DeepSeek-V4.1-Flash W4A8 | sawtooth PP | DP1 TP1 PCP8 PP2 | DSpark synthetic: 7 drafts, 4 tokens advanced per full round.
# Use the matching codex/dsv41-dspark-host-submit-20261210 branches in WORKSPACE/vllm and WORKSPACE/vllm-ascend. NPU validation pending.
# Run inside lpp_new_zy. This script does not stop existing services.
set -eo pipefail
WORKSPACE=/mnt/share/z00909726/deepseek-sawtooth-v034
source /usr/local/Ascend/cann-9.2.0/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export PYTHONPATH="$WORKSPACE/vllm:$WORKSPACE/vllm-ascend:$ASCEND_HOME_PATH/python/site-packages:$ASCEND_HOME_PATH/opp/built-in/op_impl/ai_core/tbe"
export ASCEND_CUSTOM_OPP_PATH="$WORKSPACE/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$WORKSPACE/vllm-ascend/vllm_ascend:$WORKSPACE/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export FLA_NPU_DISABLE_PTH=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HCCL_SOCKET_IFNAME='=data0.172' GLOO_SOCKET_IFNAME=data0.172
export HCCL_HOST_SOCKET_PORT_RANGE=auto HCCL_NPU_SOCKET_PORT_RANGE=auto
unset HCCL_IF_IP HCCL_IF_BASE_PORT VLLM_SAWTOOTH_TRACE_DIR VLLM_SAWTOOTH_SCHEDULE_TRACE_DIR
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export VLLM_VERSION=0.34.0 VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_FASTOKENS=1
export VLLM_SERVER_DEV_MODE=1 TZ=Asia/Shanghai
export TORCH_HCCL_BLOCKING_WAIT=0 OMP_PROC_BIND=false OMP_NUM_THREADS=1
# Reserve pinned staging memory per worker before loading either Engram table.
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,pinned_reserve_segment_size_mb:256
export HCCL_BUFFSIZE=2048 HCCL_BUFFSIZE_EP=2048 TASK_QUEUE_ENABLE=1 HCCL_OP_EXPANSION_MODE=AI_CPU
export XDG_CACHE_HOME="$WORKSPACE/runtime/v41-sawtooth-target-metadata/cache"
# Recompile the virtual-stage graphs at startup; cached NPU kernels can have a stale input signature.
export VLLM_DISABLE_COMPILE_CACHE=1
export VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm" TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/torch_extensions" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
mkdir -p "$XDG_CACHE_HOME" "/mnt/share/z00909726/deepseek-sawtooth-v034/runs/20261210-dspark-target-metadata-fusion/profiling/user"
cd "$WORKSPACE"

exec "$WORKSPACE/.venv/bin/python" -P -m vllm.entrypoints.cli.main serve /mnt/share/weight/DeepSeek-V4.1-Flash-w4a8 \
    --max-model-len 262144 \
    --max-num-batched-tokens 16384 \
    --served-model-name dsv41 \
    --gpu-memory-utilization 0.85 \
    --api-server-count 1 \
    --max-num-seqs 64 \
    --data-parallel-size 1 \
    --pipeline-parallel-size 2 \
    --tensor-parallel-size 1 \
    --prefill-context-parallel-size 8 \
    --decode-context-parallel-size 1 \
    --no-enable-prefix-caching \
    --no-scheduler-reserve-full-isl \
    --async-scheduling \
    --enable-expert-parallel \
    --tokenizer-mode deepseek_v41 \
    --tool-call-parser deepseek_v41 \
    --enable-auto-tool-choice \
    --reasoning-parser deepseek_v41 \
    --model-loader-extra-config '{"enable_multithread_load": true, "num_threads": 128}' \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
    --limit-mm-per-prompt '{"image":0}' \
    --trust-remote-code \
    --quantization ascend \
    --host 127.0.0.1 \
    --port 14752 \
    --block-size 128 \
    --attention_config.indexer_kv_dtype int8 \
    --speculative-config '{"method": "dspark", "num_speculative_tokens": 7, "enforce_eager": true, "enable_adaptive_verification": false, "rejection_sample_method": "synthetic", "synthetic_acceptance_length": 4}' \
    --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 64]}' \
    --profiler-config '{"profiler": "torch", "torch_profiler_dir": "/mnt/share/z00909726/deepseek-sawtooth-v034/runs/20261210-dspark-target-metadata-fusion/profiling/user", "torch_profiler_with_stack": true, "torch_profiler_record_shapes": false, "ignore_frontend": true}' \
    --additional-config '{
    "ascend_compilation_config": {
        "enable_npugraph_ex": true,
        "enable_static_kernel": false,
        "enable_super_kernel": false
    },
    "enable_fused_mc2": 1,
    "enable_prefill_mc2": false,
    "enable_force_eplb": false,
    "enable_cpu_binding": true,
    "enable_engram_local_vmm": true,
    "multistream_overlap_shared_expert": false,
    "pp_transport": {
        "pack_samples": true
    },
    "ascend_host_submit": {
        "ced_compact_piecewise": false,
        "batch_seq_lens": true,
        "direct_shared_add": true,
        "batch_positions": true,
        "sas_stream_fastpath": true,
        "packed_inputs": true,
        "fused_input_prepare": true,
        "fused_draft_prepare": true,
        "fused_target_metadata": true,
        "fused_pcp_block_tables": true,
        "fused_rope_gather": true
    },
    "sawtooth_pipeline": {
        "enabled": true,
        "virtual_size": 2,
        "layer_boundaries": [
            0,
            10,
            20,
            30,
            40
        ],
        "max_live_batches": 3,
        "enable_single_decode_pad_split": false,
        "enable_native_decode_stagger": true,
        "enable_spec_decode_two_cohorts": false,
        "enable_native_spec_async": true,
        "enable_pd_cpu_prepare": true,
        "enable_round_slot_scheduling": true,
        "enable_sas_metadata_reuse": true,
        "enable_decode_sas_metadata_reuse": true,
        "enable_prefill_pair_balance": true,
        "enable_spec_decode_submit_ahead": true,
        "enable_early_admission": true,
        "enable_prefill_chunk_overlap": true,
        "enable_spec_decode_pd_overlap": true
    }
}'
