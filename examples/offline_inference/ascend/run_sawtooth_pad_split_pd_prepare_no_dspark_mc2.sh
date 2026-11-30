#!/usr/bin/env bash
# DP1 / TP1 / PCP8 / PP2 / DCP1 / W8A8 / 不开 DSpark.
# Isolated 2026-11-28 candidate: pad_split with PD preparation optimizations.
# Includes mixed P/D budgets, pure-D pair protection, tail balance and request caps.
# Retains Sawtooth dependency/KV safety and three physical round slots.
set -euo pipefail
# Isolated experimental host preparation; each switch accepts 0/1.
export VLLM_ASCEND_SAWTOOTH_BATCH_POSITIONS="${VLLM_ASCEND_SAWTOOTH_BATCH_POSITIONS:-1}"
export VLLM_ASCEND_SAWTOOTH_SAS_STREAM_FASTPATH="${VLLM_ASCEND_SAWTOOTH_SAS_STREAM_FASTPATH:-1}"
for flag in VLLM_ASCEND_SAWTOOTH_BATCH_POSITIONS VLLM_ASCEND_SAWTOOTH_SAS_STREAM_FASTPATH; do
    case "${!flag}" in 0|1) ;; *) echo "$flag must be 0 or 1" >&2; exit 2 ;; esac
done
echo "[host-prepare] batch_positions=$VLLM_ASCEND_SAWTOOTH_BATCH_POSITIONS sas_stream_fastpath=$VLLM_ASCEND_SAWTOOTH_SAS_STREAM_FASTPATH"


# ===== 运行环境：HangqiDuan 完整调度策略 + 隔离 host 准备优化 =====
export ROOT="${ROOT:-/mnt/share/z00909726/lpp_new}"
SOURCE_ROOT="/mnt/share/z00909726/pp-ablation-20261123/pd-decode-policy-20261128/sources"
ASCEND_SOURCE="$SOURCE_ROOT/vllm-ascend"
echo "[source] $SOURCE_ROOT"
export MODEL_PATH=/mnt/share/weight/DeepSeek-V4-Flash-0731-w8a8
export PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
export CANN_ENV="${CANN_ENV:-/usr/local/Ascend/cann-9.2.0/set_env.sh}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export MBT="${MBT:-10240}"
export HOST="${HOST:-127.0.0.1}"
export PORT="${PORT:-14756}"
export MEMORY_UTILIZATION="${MEMORY_UTILIZATION:-0.9}"

export DP_SIZE=1
export PCP_SIZE=8
export PP_SIZE=2

# ===== 保留 HangqiDuan 组合：固定开启；新增 host 开关在脚本顶部 =====
export MAX_LIVE_BATCHES=3
export ENABLE_SINGLE_DECODE_PAD_SPLIT="${ENABLE_SINGLE_DECODE_PAD_SPLIT:-true}"
case "$ENABLE_SINGLE_DECODE_PAD_SPLIT" in true|false) ;; *) exit 2 ;; esac
export ENABLE_NATIVE_DECODE_STAGGER="${ENABLE_NATIVE_DECODE_STAGGER:-false}"
export ENABLE_PD_CPU_PREPARE="${ENABLE_PD_CPU_PREPARE:-true}"
export VLLM_ASCEND_SAWTOOTH_PACKED_INPUTS="${VLLM_ASCEND_SAWTOOTH_PACKED_INPUTS:-1}"
for flag in ENABLE_NATIVE_DECODE_STAGGER ENABLE_PD_CPU_PREPARE; do
    case "${!flag}" in true|false) ;; *) echo "$flag must be true or false" >&2; exit 2 ;; esac
done
case "$VLLM_ASCEND_SAWTOOTH_PACKED_INPUTS" in 0|1) ;; *) exit 2 ;; esac
export ENABLE_ROUND_SLOT_SCHEDULING=true
export ENABLE_EARLY_ADMISSION=true
export ENABLE_PREFILL_CHUNK_OVERLAP=true
# Upstream disables pair balancing under speculative decoding; do not bypass its guard.
export ENABLE_PREFILL_PAIR_BALANCE=true
export ENABLE_SAS_METADATA_REUSE=true
export ENABLE_DECODE_SAS_METADATA_REUSE=true
export MC2="${MC2:-1}"
export VLLM_ASCEND_FUSED_PCP_BLOCK_TABLES=1
export VLLM_ASCEND_PACKED_PP_SAMPLES=1
# 示例中的 PACKED_STAGE_CARRY / DECODE_QLI_METADATA_REUSE 不在本轮验证范围，保持关闭。
export VLLM_ASCEND_FUSED_ROPE_GATHER=1
# DSpark 下 packed samples、decode SAS、fused RoPE 保留不支持场景回退，开启不等于实际执行。

# Target branch + DSpark/PCP8 only. Old tiers/deferred-output/host-fastpath patches are not included.
unset VLLM_DECODE_BALANCE VLLM_SAWTOOTH_FULL_DECODE_BATCH VLLM_DEFER_OUTPUT_CONFIRM VLLM_SAWTOOTH_RESPONSE_POLL VLLM_PROMPT_HASH_REUSE VLLM_ASCEND_UVA_PREFIX_COALESCE VLLM_ASCEND_METADATA_HOST_FASTPATH VLLM_ASCEND_PP_QUERY_GRAPH_SIZES
export VLLM_ASCEND_PACKED_STAGE_CARRY=0
export VLLM_ASCEND_DECODE_QLI_METADATA_REUSE=0

export SCHEDULER_RESERVE_FULL_ISL="${SCHEDULER_RESERVE_FULL_ISL:-false}"
case "$SCHEDULER_RESERVE_FULL_ISL" in
    true) RESERVE_ISL_FLAG=--scheduler-reserve-full-isl ;;
    false) RESERVE_ISL_FLAG=--no-scheduler-reserve-full-isl ;;
    *) echo "SCHEDULER_RESERVE_FULL_ISL must be true or false" >&2; exit 2 ;;
esac
KV_BLOCK_ARGS=()
if [[ -n "${NUM_GPU_BLOCKS_OVERRIDE:-}" ]]; then
    [[ "$NUM_GPU_BLOCKS_OVERRIDE" =~ ^[1-9][0-9]*$ ]] || { echo "NUM_GPU_BLOCKS_OVERRIDE must be a positive integer" >&2; exit 2; }
    KV_BLOCK_ARGS=(--num-gpu-blocks-override "$NUM_GPU_BLOCKS_OVERRIDE")
fi
DP_LOCAL_ARGS=()
if (( DP_SIZE > 1 )); then
    DP_LOCAL_ARGS=(--data-parallel-size-local "$DP_SIZE")
fi

ADDITIONAL_CONFIG="{
        \"ascend_compilation_config\": {
            \"enable_npugraph_ex\": true,
            \"enable_static_kernel\": false, \"enable_super_kernel\": false
        },
        \"enable_fused_mc2\": $MC2,
        \"enable_prefill_mc2\": false,
        \"enable_force_eplb\": false,
        \"enable_cpu_binding\": true,
        \"multistream_overlap_shared_expert\": false,
        \"sawtooth_pipeline\": {
            \"enabled\": true,
            \"virtual_size\": 2,
            \"enable_single_decode_pad_split\": $ENABLE_SINGLE_DECODE_PAD_SPLIT,
            \"enable_native_decode_stagger\": $ENABLE_NATIVE_DECODE_STAGGER,
            \"enable_pd_cpu_prepare\": $ENABLE_PD_CPU_PREPARE,
            \"max_live_batches\": $MAX_LIVE_BATCHES,
            \"enable_round_slot_scheduling\": $ENABLE_ROUND_SLOT_SCHEDULING,
            \"enable_sas_metadata_reuse\": $ENABLE_SAS_METADATA_REUSE,
            \"enable_decode_sas_metadata_reuse\": $ENABLE_DECODE_SAS_METADATA_REUSE,
            \"enable_prefill_pair_balance\": $ENABLE_PREFILL_PAIR_BALANCE,
            \"enable_early_admission\": $ENABLE_EARLY_ADMISSION,
            \"enable_prefill_chunk_overlap\": $ENABLE_PREFILL_CHUNK_OVERLAP
        }
    }"

# CPU 配置检查，供 CHECK_CONFIG_ONLY=1 使用。
"$PYTHON_BIN" -S - "$SOURCE_ROOT/vllm/vllm/distributed/sawtooth.py" "$ADDITIONAL_CONFIG" "$DP_SIZE" "$PCP_SIZE" "$PP_SIZE" <<'PY_CHECK'
import json
import runpy
import sys
from types import SimpleNamespace

module = runpy.run_path(sys.argv[1])
config = SimpleNamespace(
    additional_config=json.loads(sys.argv[2]),
    use_v2_model_runner=True,
    speculative_config=None,
    parallel_config=SimpleNamespace(
        data_parallel_size=int(sys.argv[3]),
        prefill_context_parallel_size=int(sys.argv[4]),
        pipeline_parallel_size=int(sys.argv[5]),
        tensor_parallel_size=1, decode_context_parallel_size=1, enable_dbo=False,
    ),
    scheduler_config=SimpleNamespace(async_scheduling=True),
    model_config=SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["DeepseekV4ForCausalLM"]),
        runner_type="generate", model_impl="auto",
    ),
)
try:
    module["validate_sawtooth_capabilities"](config)
except ValueError as exc:
    raise SystemExit(f"[BLOCKED: source capability] {exc}")
sawtooth = config.additional_config["sawtooth_pipeline"]
print(
    "[OK] HangqiDuan v0.32 + PCP8 capability check",
    "round_slot_scheduling=", sawtooth["enable_round_slot_scheduling"],
    "max_live_batches=", sawtooth["max_live_batches"],
    "prefill_pair_balance=", sawtooth["enable_prefill_pair_balance"],
    "early_admission=", sawtooth["enable_early_admission"],
    "prefill_chunk_overlap=", sawtooth["enable_prefill_chunk_overlap"],
    "sas_reuse=", sawtooth["enable_sas_metadata_reuse"],
    "decode_sas_reuse=", sawtooth["enable_decode_sas_metadata_reuse"],
)
PY_CHECK
echo "[decode-policy] pad_split=$ENABLE_SINGLE_DECODE_PAD_SPLIT native_stagger=$ENABLE_NATIVE_DECODE_STAGGER cpu_prepare=$ENABLE_PD_CPU_PREPARE packed_inputs=$VLLM_ASCEND_SAWTOOTH_PACKED_INPUTS"
if [[ "${CHECK_CONFIG_ONLY:-0}" == 1 ]]; then
    exit 0
fi

# ===== 以下为启动配置 =====
cd "$ROOT"
RUN_ROOT="/mnt/share/z00909726/pp-ablation-20261123/pd-decode-policy-20261128/pad_split/runtime"
set +u
source "$CANN_ENV"
source /usr/local/Ascend/nnal/atb/set_env.sh
set -u
PROFILE_DIR="/mnt/share/z00909726/pp-ablation-20261123/pd-decode-policy-20261128/pad_split/profiling"
export TZ=Asia/Shanghai
export VLLM_VERSION=0.32.0 # Target v0.32 API lane; exact Git SHAs are recorded separately.
unset VLLM_SAWTOOTH_TRACE_DIR VLLM_SAWTOOTH_SCHEDULE_TRACE_DIR VLLM_SAWTOOTH_TRACE_MAX_EVENTS
unset VLLM_CONFIRM_LOG VLLM_LAYERED_ASYNC_COMPUTE VLLM_LAYERED_DECODE_RESERVE_TOKENS VLLM_LAYERED_PREFILL_TRACE
unset VLLM_DECODE_GROUP_MODE VLLM_DECODE_PIN VLLM_DECODE_SPLIT_FILE HCCL_IF_IP HCCL_IF_BASE_PORT

export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_SERVER_DEV_MODE=1
export VLLM_USE_FASTOKENS="${VLLM_USE_FASTOKENS:-1}"
export TORCH_HCCL_BLOCKING_WAIT=0
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export HCCL_BUFFSIZE_EP=1024
export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE="AIV"
export HCCL_SOCKET_IFNAME='=data0.172'
export GLOO_SOCKET_IFNAME=data0.172
export HCCL_HOST_SOCKET_PORT_RANGE=auto
export HCCL_NPU_SOCKET_PORT_RANGE=auto
export PREFIX_CACHE_RETENTION_INTERVAL="${PREFIX_CACHE_RETENTION_INTERVAL:-4096}"
unset VLLM_PREFIX_CACHE_RETENTION_INTERVAL
export FLA_NPU_DISABLE_PTH=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
# Prefer this build's operator package and shared libraries before Python starts.
export ASCEND_CUSTOM_OPP_PATH="$ASCEND_SOURCE/vllm_ascend/_cann_ops_custom/vendors/custom_transformer${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$ASCEND_SOURCE/vllm_ascend:$ASCEND_SOURCE/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# Explicit source roots prevent stale image editable finders.
export PYTHONPATH="$SOURCE_ROOT/vllm:$ASCEND_SOURCE:${ASCEND_HOME_PATH}/python/site-packages:${ASCEND_HOME_PATH}/opp/built-in/op_impl/ai_core/tbe"
unset FUSED_GATHER_AUDIT_DIR PACKED_PP_AUDIT_DIR STAGE_CARRY_AUDIT_DIR QLI_METADATA_AUDIT_DIR ROPE_GATHER_AUDIT_DIR VLLM_ASCEND_PCP_GATHER_PARTITIONS
mkdir -p "$RUN_ROOT" "$PROFILE_DIR"
export XDG_CACHE_HOME="$RUN_ROOT/cache_exec"
export VLLM_CACHE_ROOT="$RUN_ROOT/cache_exec/vllm"
export TORCH_EXTENSIONS_DIR="$RUN_ROOT/cache_exec/torch_extensions"
export TRITON_CACHE_DIR="$RUN_ROOT/cache_exec/triton_rope_model"

# PCP8 使用自动 KV sizing；不沿用 PCP4 示例的 56000 blocks。
# 调用 /start_profile 开始采集，沿用 140 纯 decode 对照的 MBT / 显存比例 / MC2。
# v0.32示例参数可用 MBT=16384 MEMORY_UTILIZATION=0.9 MC2=2 单独对照。
exec "$PYTHON_BIN" -P -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
    --max-model-len 1048576 \
    --max-num-batched-tokens "$MBT" \
    "${KV_BLOCK_ARGS[@]}" \
    --served-model-name dsv4 \
    --gpu-memory-utilization "$MEMORY_UTILIZATION" \
    --api-server-count 1 \
    --max-num-seqs 64 \
    --data-parallel-size "$DP_SIZE" \
    "${DP_LOCAL_ARGS[@]}" \
    --pipeline-parallel-size "$PP_SIZE" \
    --tensor-parallel-size 1 \
    --prefill-context-parallel-size "$PCP_SIZE" \
    --decode-context-parallel-size 1 \
    --enable-prefix-caching \
    --prefix-cache-retention-interval "$PREFIX_CACHE_RETENTION_INTERVAL" \
    "$RESERVE_ISL_FLAG" \
    --async-scheduling \
    --enable-expert-parallel \
    --tokenizer-mode deepseek_v4 \
    --tool-call-parser deepseek_v4 \
    --enable-auto-tool-choice \
    --reasoning-parser deepseek_v4 \
    --model-loader-extra-config='{"enable_multithread_load": true, "num_threads": 128}' \
    --quantization ascend \
    --host "$HOST" \
    --port "$PORT" \
    --block-size 32 \
    --attention_config.indexer_kv_dtype int8 \
    --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1,2,4,8,16,32,64]}' \
    --profiler-config "{\"profiler\": \"torch\", \"torch_profiler_dir\": \"$PROFILE_DIR\", \"torch_profiler_with_stack\": true, \"torch_profiler_record_shapes\": false, \"ignore_frontend\": true}" \
    --additional-config "$ADDITIONAL_CONFIG" "$@"
