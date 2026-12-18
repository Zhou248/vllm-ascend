#!/usr/bin/env bash
# A5, PP2 PCP4, DSpark 3, 16K prefill, 10/10/12/8. Use the matching codex/sawtooth-pp-a5 repositories.
# Set MODEL_PATH to the DeepSeek-V4.1-Flash checkpoint and VLLM_HOST_IP to the local HCCL address.
set -eo pipefail
test -n "$MODEL_PATH" && test -n "$VLLM_HOST_IP" || exit 2
export VLLM_HOST_IP HCCL_IF_IP="$VLLM_HOST_IP" VLLM_RPC_TIMEOUT=7200000
export VLLM_PP_LAYER_PARTITION=20,20

export VLLM_ASCEND_ENABLE_FLASHCOMM1=0
export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_CONNECT_TIMEOUT=600
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=4096
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=7500
export HCCL_EXEC_TIMEOUT=1800
export HCCL_OP_EXPANSION_MODE=AI_CPU
export OMP_PROC_BIND=false
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export OMP_NUM_THREADS=1
export TORCH_HCCL_BLOCKING_WAIT=0 TASK_QUEUE_ENABLE=1
export VLLM_USE_FASTOKENS=1 VLLM_DISABLE_COMPILE_CACHE=1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

exec vllm serve "$MODEL_PATH" \
    --served-model-name deepseek-v41 \
    --host 127.0.0.1 \
    --port 18002 \
    --api-server-count 1 \
    --distributed-executor-backend mp \
    --tensor-parallel-size 1 \
    --pipeline-parallel-size 2 \
    --data-parallel-size 1 \
    --prefill-context-parallel-size 4 \
    --enable-expert-parallel \
    --enable-ep-weight-filter \
    --max-model-len 1048576 \
    --max-num-batched-tokens 16384 \
    --max-num-seqs 384 \
    --block-size 128 \
    --gpu-memory-utilization 0.9 \
    --enable-prefix-caching \
    --enable-chunked-prefill \
    --no-scheduler-reserve-full-isl \
    --async-scheduling \
    --limit-mm-per-prompt '{"image":0}' \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
    --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":8}' \
    --safetensors-load-strategy lazy \
    --quantization deepseek_v4_fp8 \
    --tokenizer-mode deepseek_v41 \
    --reasoning-parser deepseek_v41 \
    --tool-call-parser deepseek_v41 \
    --enable-auto-tool-choice \
    --trust-remote-code \
    --seed 1024 \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,3,4,6,8,10,12,14,16,18,20,22,24,26,28,30,32,34,36,38,40,42,44,46,48,50,52,54,56,58,60,62,64,68,72,76,80,84,88,92,96,104,112,120,128,144,160,176,184,188,192,196,200,208,224,240,256],"max_decode_cudagraph_capture_tokens":1024}' \
    --speculative-config '{"method":"dspark","num_speculative_tokens":3,"enforce_eager":false}' \
    --profiler-config '{"profiler":"torch","torch_profiler_dir":"./profiling/sawtooth_dspark3_16k","torch_profiler_with_stack":false,"torch_profiler_with_memory":false,"ignore_frontend":true}' \
    --additional-config '{"enable_cpu_binding":true,"multistream_engram_overlap":true,"multistream_overlap_shared_expert":true,"enable_fused_mc2":0,"multistream_dsv4_dsa_overlap":true,"combine_quant_mode":4,"sawtooth_pipeline":{"enabled":true,"virtual_size":2,"max_live_batches":3,"enable_prefill_chunk_overlap":true,"enable_sas_metadata_reuse":true,"enable_prefill_pair_balance":true,"enable_decode_sas_metadata_reuse":true,"enable_round_slot_scheduling":true,"enable_native_decode_stagger":true,"enable_pd_cpu_prepare":true,"enable_spec_decode_submit_ahead":true,"enable_native_spec_async":true,"enable_spec_decode_pd_overlap":true,"layer_boundaries":[0,10,20,32,40]},"pp_transport":{"pack_samples":true},"ascend_host_submit":{"batch_seq_lens":true,"direct_shared_add":true,"batch_positions":true,"sas_stream_fastpath":true,"packed_inputs":true,"fused_input_prepare":true,"fused_draft_prepare":true,"fused_target_metadata":true,"fused_pcp_block_tables":true,"fused_rope_gather":true}}'
