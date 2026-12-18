#!/bin/bash
# Reusable Ascend 310P3 (4x Atlas 300I Pro, TP=4) serving launcher for
# Qwen3.8-27B on vllm-ascend:v0.34.0rc1-310p + DFlash2 + SHMv7 + Prefix Cache.
#
# Usage:
#   bash run_qwen38_27b_v034_310p.sh
#   PORT=8004 CONTAINER_NAME=qwen38-27b-v034 bash run_qwen38_27b_v034_310p.sh
#   ENFORCE_EAGER=1 bash run_qwen38_27b_v034_310p.sh
#   OVERRIDE_GENERATION_CONFIG='{"temperature":0.6,"top_p":0.95,"top_k":20}' bash run_qwen38_27b_v034_310p.sh
#   QWEN38_STEP_TIMER=1 QWEN38_STEP_TIMER_SYNC=1 bash run_qwen38_27b_v034_310p.sh
set -euo pipefail

while [ $# -gt 0 ]; do
  case "$1" in
    --override-generation-config)
      if [ $# -lt 2 ]; then
        echo "ERROR: --override-generation-config requires a JSON argument" >&2
        exit 1
      fi
      OVERRIDE_GENERATION_CONFIG="$2"
      shift 2
      ;;
    --override-generation-config=*)
      OVERRIDE_GENERATION_CONFIG="${1#*=}"
      shift
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

PORT="${PORT:-8004}"
CONTAINER_NAME="${CONTAINER_NAME:-qwen38-27b-v034}"
MODEL_DIR="${MODEL_DIR:-/home/models/Qwen3.8-27B-w8a8-gdn-310p}"
DFLASH2_MODEL_DIR="${DFLASH2_MODEL_DIR:-/home/models/Qwen3.8-27B-DFlash2}"
WORK_DIR="${WORK_DIR:-/home/models/qwen38_v2_work}"
PATCH_DIR="${PATCH_DIR:-${WORK_DIR}/patches}"
CSRC_DIR="${CSRC_DIR:-${WORK_DIR}/csrc}"
SHM_DIR="${SHM_DIR:-/home/models/shm_hccl}"
if [ -z "${SHM_LIB:-}" ]; then
  if [ -f "${SHM_DIR}/libshm_hccl_v7.so" ]; then
    SHM_LIB="${SHM_DIR}/libshm_hccl_v7.so"
  elif [ -f "${SHM_DIR}/libshm_hccl_v6.so" ]; then
    SHM_LIB="${SHM_DIR}/libshm_hccl_v6.so"
  elif [ -f "${SHM_DIR}/libshm_hccl_v5.so" ]; then
    SHM_LIB="${SHM_DIR}/libshm_hccl_v5.so"
  else
    SHM_LIB="${SHM_DIR}/libshm_hccl_v4.so"
  fi
fi
IMAGE="${IMAGE:-quay.io/ascend/vllm-ascend:v0.34.0rc1-310p}"

# Track 1 core runtime & prefix cache toggles
QWEN38_310P_PATCHES="${QWEN38_310P_PATCHES:-1}"
QWEN38_310P_STRICT_OPS="${QWEN38_310P_STRICT_OPS:-0}"
QWEN38_310P_STRICT_STARTUP="${QWEN38_310P_STRICT_STARTUP:-1}"
QWEN38_RUNTIME_27B_310P="${QWEN38_RUNTIME_27B_310P:-1}"
QWEN38_PREFIX_CACHE_310P="${QWEN38_PREFIX_CACHE_310P:-1}"
QWEN38_PREFIX_COW_DIRECT="${QWEN38_PREFIX_COW_DIRECT:-0}"
QWEN38_KV_MEMSET_ASYNC="${QWEN38_KV_MEMSET_ASYNC:-1}"
QWEN38_FIX_CPU_BINDING="${QWEN38_FIX_CPU_BINDING:-1}"
QWEN38_SKIP_NUMA_MIGRATE="${QWEN38_SKIP_NUMA_MIGRATE:-1}"
QWEN38_HONOR_KV_MEMORY="${QWEN38_HONOR_KV_MEMORY:-1}"
QWEN38_INT8_EMBED="${QWEN38_INT8_EMBED:-1}"
QWEN38_GEMMA_RMS_PRECOMPUTE="${QWEN38_GEMMA_RMS_PRECOMPUTE:-1}"
QWEN38_GDN_FAST_HELPERS="${QWEN38_GDN_FAST_HELPERS:-1}"
QWEN38_SHARDED_SAMPLING="${QWEN38_SHARDED_SAMPLING:-1}"
QWEN38_VEC_SEQ_LENS="${QWEN38_VEC_SEQ_LENS:-1}"
QWEN38_SLICED_POS="${QWEN38_SLICED_POS:-1}"
QWEN38_ASYNC_DFLASH2="${QWEN38_ASYNC_DFLASH2:-1}"
QWEN38_STEP_TIMER="${QWEN38_STEP_TIMER:-0}"
QWEN38_STEP_TIMER_SYNC="${QWEN38_STEP_TIMER_SYNC:-0}"

# DFlash2 toggles
ENABLE_DFLASH2="${ENABLE_DFLASH2:-1}"
DFLASH2_PROB_DRAFT="${DFLASH2_PROB_DRAFT:-1}"
DFLASH2_ACLGRAPH="${DFLASH2_ACLGRAPH:-1}"
DFLASH2_GRAPH_SYNC="${DFLASH2_GRAPH_SYNC:-1}"
NUM_SPEC="${NUM_SPEC:-7}"

# Track 2 / Track 3 / Track 4 plugin toggles (auto-activated when modules exist)
QWEN38_GDN_ASCENDC="${QWEN38_GDN_ASCENDC:-1}"
QWEN38_DENSE_ATTN_ASCENDC="${QWEN38_DENSE_ATTN_ASCENDC:-1}"
QWEN38_MROPE_BULK_STAGE="${QWEN38_MROPE_BULK_STAGE:-0}"
QWEN38_QUANT_NZ="${QWEN38_QUANT_NZ:-auto}"
QWEN38_DFLASH2_OPT="${QWEN38_DFLASH2_OPT:-1}"
QWEN38_DFLASH2_CTX_VIEWS="${QWEN38_DFLASH2_CTX_VIEWS:-0}"
QWEN38_DFLASH2_CTX_GRAPH="${QWEN38_DFLASH2_CTX_GRAPH:-0}"
QWEN38_DFLASH2_PREFIX_HISTORY="${QWEN38_DFLASH2_PREFIX_HISTORY:-0}"
QWEN38_DFLASH2_PREFIX_CHAIN="${QWEN38_DFLASH2_PREFIX_CHAIN:-0}"
QWEN38_DFLASH2_FLAT_RING="${QWEN38_DFLASH2_FLAT_RING:-0}"
QWEN38_DFLASH2_ID_CAST="${QWEN38_DFLASH2_ID_CAST:-0}"
QWEN38_SPLIT_KV="${QWEN38_SPLIT_KV:-0}"
QWEN38_SPLIT_KV_LIB="${QWEN38_SPLIT_KV_LIB:-${CSRC_DIR}/libv4_split.so}"
QWEN38_V5_MM="${QWEN38_V5_MM:-0}"
QWEN38_V5_MM_LIB="${QWEN38_V5_MM_LIB:-${CSRC_DIR}/libv5_mm.so}"
QWEN38_DFLASH2_ASCENDC="${QWEN38_DFLASH2_ASCENDC:-1}"
QWEN38_DFLASH2_W8A8_MODE="${QWEN38_DFLASH2_W8A8_MODE:-fp16}"
QWEN38_SAMPLING_27B="${QWEN38_SAMPLING_27B:-1}"
QWEN38_NPU_TOP_K_TOP_P="${QWEN38_NPU_TOP_K_TOP_P:-1}"

# SHM-HCCL v7 tuning (KunLun 2280 has PCIe P2P disabled)
# Note: when qwen38_v2/patches/shm_hccl_27b_config.py is installed, it applies
# Track 3 verified 27B defaults via setdefault unless overridden below.
SHM_HCCL_ASYNC_EAGER="${SHM_HCCL_ASYNC_EAGER:-0}"
SHM_HCCL_PART_REDUCE="${SHM_HCCL_PART_REDUCE:-}"
SHM_HCCL_FP16_REDUCE="${SHM_HCCL_FP16_REDUCE:-0}"
SHM_HCCL_PINNED_D2H="${SHM_HCCL_PINNED_D2H:-1}"
SHM_HCCL_LARGE_OVERLAP="${SHM_HCCL_LARGE_OVERLAP:-1}"
SHM_HCCL_PART_MIN="${SHM_HCCL_PART_MIN:-65536}"
SHM_HCCL_OMP_MIN_ELEMS="${SHM_HCCL_OMP_MIN_ELEMS:-}"
SHM_HCCL_OMP_MAX_ELEMS="${SHM_HCCL_OMP_MAX_ELEMS:-}"
SHM_HCCL_OMP_THREADS="${SHM_HCCL_OMP_THREADS:-}"
SHM_HCCL_STATS="${SHM_HCCL_STATS:-0}"

# Serving & memory budgets
MAX_MODEL_LEN="${MAX_MODEL_LEN:-204800}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.88}"
KV_CACHE_MEMORY="${KV_CACHE_MEMORY:-4294967296}"
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-1}"
ASYNC_SCHEDULING="${ASYNC_SCHEDULING:-1}"
QWEN38_ISOLATE_LONG_PREFILL="${QWEN38_ISOLATE_LONG_PREFILL:-0}"
if [[ "${QWEN38_ISOLATE_LONG_PREFILL}" == 1 && "${ASYNC_SCHEDULING}" != 1 ]]; then
  echo "QWEN38_ISOLATE_LONG_PREFILL requires async scheduling" >&2
  exit 1
fi
LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-0}"
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"
CAPTURE_SIZES="${CAPTURE_SIZES:-[8, 16, 24, 32, 48, 64]}"
if [ -z "${OVERRIDE_GENERATION_CONFIG+x}" ]; then
  OVERRIDE_GENERATION_CONFIG='{"temperature": 1.0}'
fi

if [ -n "${OVERRIDE_GENERATION_CONFIG}" ] && command -v python3 >/dev/null 2>&1; then
  if ! python3 -c 'import json,sys; obj=json.loads(sys.argv[1]); assert isinstance(obj, dict)' "${OVERRIDE_GENERATION_CONFIG}" >/dev/null 2>&1; then
    echo "ERROR: OVERRIDE_GENERATION_CONFIG must be a valid JSON object: ${OVERRIDE_GENERATION_CONFIG}" >&2
    exit 1
  fi
fi

if [[ "${QWEN38_SPLIT_KV}" == 1 ]]; then
  if [[ "${QWEN38_310P_PATCHES}" != 1 || ! -f "${PATCH_DIR}/v4_split_attn.py" ]]; then
    echo "QWEN38_SPLIT_KV requires enabled patches and v4_split_attn.py" >&2
    exit 1
  fi
  if [[ "${QWEN38_ISOLATE_LONG_PREFILL}" != 1 ]]; then
    echo "QWEN38_SPLIT_KV requires QWEN38_ISOLATE_LONG_PREFILL=1" >&2
    exit 1
  fi
  if [[ "${ENABLE_DFLASH2}" != 1 || "${NUM_SPEC}" != 7 || "${ENFORCE_EAGER}" == 1 ]]; then
    echo "QWEN38_SPLIT_KV requires 1+7 speculative decoding with ACLGraph" >&2
    exit 1
  fi
  if [[ "${QWEN38_SPLIT_KV_LIB}" != /* || ! -f "${QWEN38_SPLIT_KV_LIB}" ]]; then
    echo "Missing Split-KV library: ${QWEN38_SPLIT_KV_LIB}" >&2
    exit 1
  fi
fi

if [[ "${QWEN38_DFLASH2_PREFIX_CHAIN}" == 1 && "${QWEN38_DFLASH2_PREFIX_HISTORY}" != 1 ]]; then
  echo "QWEN38_DFLASH2_PREFIX_CHAIN requires QWEN38_DFLASH2_PREFIX_HISTORY=1" >&2
  exit 1
fi

if [[ "${QWEN38_DFLASH2_PREFIX_HISTORY}" == 1 ]]; then
  if [[ "${QWEN38_SPLIT_KV}" != 1 || "${ENABLE_PREFIX_CACHING}" != 1 || "${QWEN38_DFLASH2_OPT}" != 1 || ! -f "${PATCH_DIR}/draft_prefix_27b.py" ]]; then
    echo "QWEN38_DFLASH2_PREFIX_HISTORY requires v4 dual graphs, prefix caching, DFlash2 and draft_prefix_27b.py" >&2
    exit 1
  fi
fi

if [[ "${QWEN38_V5_MM}" == 1 ]]; then
  if [[ "${QWEN38_SPLIT_KV}" != 1 || "${QWEN38_DENSE_ATTN_ASCENDC}" != 1 || ! -f "${PATCH_DIR}/v5_mm.py" ]]; then
    echo "QWEN38_V5_MM requires v4 dual graphs, dense Ascend C patches and v5_mm.py" >&2
    exit 1
  fi
  if [[ "${QWEN38_V5_MM_LIB}" != /* || ! -f "${QWEN38_V5_MM_LIB}" ]]; then
    echo "Missing V5 MM library: ${QWEN38_V5_MM_LIB}" >&2
    exit 1
  fi
fi

if [[ -n "${QWEN38_V6_DOWN_LIB:-}" && ( "${QWEN38_V5_MM}" != 1 || "${QWEN38_V6_DOWN_LIB}" != /* || ! -f "${QWEN38_V6_DOWN_LIB}" ) ]]; then
  echo "QWEN38_V6_DOWN_LIB requires V5 MM and an absolute path to libv6_mm.so" >&2
  exit 1
fi

if [[ -n "${QWEN38_DFLASH2_ASCENDC_LIB:-}" && ( "${QWEN38_DFLASH2_ASCENDC_LIB}" != /* || ! -f "${QWEN38_DFLASH2_ASCENDC_LIB}" ) ]]; then
  echo "Missing DFlash2 sampling library: ${QWEN38_DFLASH2_ASCENDC_LIB}" >&2
  exit 1
fi

if [ ! -d "${MODEL_DIR}" ]; then
  echo "ERROR: MODEL_DIR not found: ${MODEL_DIR}" >&2
  exit 1
fi
if [ ! -d "${PATCH_DIR}" ]; then
  echo "ERROR: PATCH_DIR not found: ${PATCH_DIR}" >&2
  exit 1
fi
if [ ! -f "${SHM_LIB}" ]; then
  echo "ERROR: SHM_LIB not found: ${SHM_LIB}" >&2
  exit 1
fi

echo "Launching ${CONTAINER_NAME} on port=${PORT} image=${IMAGE}"
echo "  MODEL_DIR=${MODEL_DIR}"
echo "  DFLASH2=${ENABLE_DFLASH2} (${DFLASH2_MODEL_DIR})"
echo "  SHM_LIB=${SHM_LIB}"
echo "  PATCH_DIR=${PATCH_DIR} ENFORCE_EAGER=${ENFORCE_EAGER} CAPTURE=${CAPTURE_SIZES}"

mkdir -p /home/models/.vllm_cache
docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
rm -f /dev/shm/vllm_shm_*

SERVE_ARGS=(
  vllm serve "${MODEL_DIR}"
  --served-model-name Qwen/Qwen3.8-27B Qwen3.8-27B
  --host 0.0.0.0
  --port "${PORT}"
  --tensor-parallel-size 4
  --quantization ascend
  --dtype float16
  --mamba-ssm-cache-dtype float16
  --max-model-len "${MAX_MODEL_LEN}"
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}"
  --max-num-seqs "${MAX_NUM_SEQS}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
  --safetensors-load-strategy prefetch
  --enable-prompt-tokens-details
  --enable-auto-tool-choice
  --tool-call-parser qwen3_coder
  --reasoning-parser qwen3
)

if [ -n "${OVERRIDE_GENERATION_CONFIG}" ]; then
  SERVE_ARGS+=(--override-generation-config "${OVERRIDE_GENERATION_CONFIG}")
fi

if [ -n "${KV_CACHE_MEMORY}" ]; then
  SERVE_ARGS+=(--kv-cache-memory-bytes "${KV_CACHE_MEMORY}")
fi

if [ "${ENABLE_PREFIX_CACHING}" = "1" ]; then
  SERVE_ARGS+=(--enable-prefix-caching)
else
  SERVE_ARGS+=(--no-enable-prefix-caching)
fi

if [ "${ASYNC_SCHEDULING}" = "1" ]; then
  SERVE_ARGS+=(--async-scheduling)
fi
if [ "${QWEN38_ISOLATE_LONG_PREFILL}" = "1" ]; then
  SERVE_ARGS+=(--scheduler-cls long_prefill_scheduler.LongPrefillScheduler)
fi

if [ "${LANGUAGE_MODEL_ONLY}" = "1" ]; then
  SERVE_ARGS+=(--language-model-only)
fi

if [ "${ENFORCE_EAGER}" = "1" ]; then
  SERVE_ARGS+=(--enforce-eager)
else
  SERVE_ARGS+=(
    --compilation-config "{\"cudagraph_mode\": \"FULL_DECODE_ONLY\", \"cudagraph_capture_sizes\": ${CAPTURE_SIZES}}"
  )
fi

if [ "${ENABLE_DFLASH2}" = "1" ]; then
  SERVE_ARGS+=(
    --speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": ${NUM_SPEC}}"
  )
else
  DFLASH2_MODEL_DIR=""
fi

EXTRA_ENV=()
[ -n "${QWEN38_V6_DOWN_LIB:-}" ] && EXTRA_ENV+=(-e "QWEN38_V6_DOWN_LIB=${QWEN38_V6_DOWN_LIB}")
[ -n "${SHM_HCCL_Q8_EARLY_TEAM:-}" ] && EXTRA_ENV+=(-e "SHM_HCCL_Q8_EARLY_TEAM=${SHM_HCCL_Q8_EARLY_TEAM}")
[ -n "${QWEN38_DFLASH2_ASCENDC_LIB:-}" ] && EXTRA_ENV+=(-e "QWEN38_DFLASH2_ASCENDC_LIB=${QWEN38_DFLASH2_ASCENDC_LIB}")
[ -n "${SHM_HCCL_PART_REDUCE}" ] && EXTRA_ENV+=(-e "SHM_HCCL_PART_REDUCE=${SHM_HCCL_PART_REDUCE}")
[ -n "${SHM_HCCL_OMP_MIN_ELEMS}" ] && EXTRA_ENV+=(-e "SHM_HCCL_OMP_MIN_ELEMS=${SHM_HCCL_OMP_MIN_ELEMS}")
[ -n "${SHM_HCCL_OMP_MAX_ELEMS}" ] && EXTRA_ENV+=(-e "SHM_HCCL_OMP_MAX_ELEMS=${SHM_HCCL_OMP_MAX_ELEMS}")
[ -n "${SHM_HCCL_OMP_THREADS}" ] && EXTRA_ENV+=(-e "SHM_HCCL_OMP_THREADS=${SHM_HCCL_OMP_THREADS}")

docker run -d --name "${CONTAINER_NAME}" \
  --network host --ipc host --pid host --shm-size 16g --workdir /workspace \
  --device /dev/davinci0 --device /dev/davinci2 \
  --device /dev/davinci4 --device /dev/davinci6 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /home/models:/home/models \
  -v /home/models/.vllm_cache:/root/.cache/vllm \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e "QWEN38_PATCH_DIR=${PATCH_DIR}" \
  -e "QWEN38_CSRC_DIR=${CSRC_DIR}" \
  -e "QWEN38_310P_PATCHES=${QWEN38_310P_PATCHES}" \
  -e "QWEN38_310P_STRICT_OPS=${QWEN38_310P_STRICT_OPS}" \
  -e "QWEN38_310P_STRICT_STARTUP=${QWEN38_310P_STRICT_STARTUP}" \
  -e "QWEN38_RUNTIME_27B_310P=${QWEN38_RUNTIME_27B_310P}" \
  -e "QWEN38_PREFIX_CACHE_310P=${QWEN38_PREFIX_CACHE_310P}" \
  -e "QWEN38_PREFIX_COW_DIRECT=${QWEN38_PREFIX_COW_DIRECT}" \
  -e "QWEN38_KV_MEMSET_ASYNC=${QWEN38_KV_MEMSET_ASYNC}" \
  -e "QWEN38_FIX_CPU_BINDING=${QWEN38_FIX_CPU_BINDING}" \
  -e "QWEN38_SKIP_NUMA_MIGRATE=${QWEN38_SKIP_NUMA_MIGRATE}" \
  -e "QWEN38_HONOR_KV_MEMORY=${QWEN38_HONOR_KV_MEMORY}" \
  -e "QWEN38_INT8_EMBED=${QWEN38_INT8_EMBED}" \
  -e "QWEN38_GEMMA_RMS_PRECOMPUTE=${QWEN38_GEMMA_RMS_PRECOMPUTE}" \
  -e "QWEN38_GDN_FAST_HELPERS=${QWEN38_GDN_FAST_HELPERS}" \
  -e "QWEN38_SHARDED_SAMPLING=${QWEN38_SHARDED_SAMPLING}" \
  -e "QWEN38_VEC_SEQ_LENS=${QWEN38_VEC_SEQ_LENS}" \
  -e "QWEN38_SLICED_POS=${QWEN38_SLICED_POS}" \
  -e "QWEN38_ASYNC_DFLASH2=${QWEN38_ASYNC_DFLASH2}" \
  -e "QWEN38_STEP_TIMER=${QWEN38_STEP_TIMER}" \
  -e "QWEN38_STEP_TIMER_SYNC=${QWEN38_STEP_TIMER_SYNC}" \
  -e "DFLASH2_MODEL_DIR=${DFLASH2_MODEL_DIR}" \
  -e "DFLASH2_PROB_DRAFT=${DFLASH2_PROB_DRAFT}" \
  -e "DFLASH2_ACLGRAPH=${DFLASH2_ACLGRAPH}" \
  -e "DFLASH2_GRAPH_SYNC=${DFLASH2_GRAPH_SYNC}" \
  -e "QWEN38_GDN_ASCENDC=${QWEN38_GDN_ASCENDC}" \
  -e "QWEN38_DENSE_ATTN_ASCENDC=${QWEN38_DENSE_ATTN_ASCENDC}" \
  -e "QWEN38_MROPE_BULK_STAGE=${QWEN38_MROPE_BULK_STAGE}" \
  -e "QWEN38_QUANT_NZ=${QWEN38_QUANT_NZ}" \
  -e "QWEN38_DFLASH2_OPT=${QWEN38_DFLASH2_OPT}" \
  -e "QWEN38_DFLASH2_CTX_VIEWS=${QWEN38_DFLASH2_CTX_VIEWS}" \
  -e "QWEN38_DFLASH2_CTX_GRAPH=${QWEN38_DFLASH2_CTX_GRAPH}" \
  -e "QWEN38_DFLASH2_PREFIX_HISTORY=${QWEN38_DFLASH2_PREFIX_HISTORY}" \
  -e "QWEN38_DFLASH2_PREFIX_CHAIN=${QWEN38_DFLASH2_PREFIX_CHAIN}" \
  -e "QWEN38_DFLASH2_FLAT_RING=${QWEN38_DFLASH2_FLAT_RING}" \
  -e "QWEN38_DFLASH2_ID_CAST=${QWEN38_DFLASH2_ID_CAST}" \
  -e "QWEN38_SPLIT_KV=${QWEN38_SPLIT_KV}" \
  -e "QWEN38_SPLIT_KV_LIB=${QWEN38_SPLIT_KV_LIB}" \
  -e "QWEN38_V5_MM=${QWEN38_V5_MM}" \
  -e "QWEN38_V5_MM_LIB=${QWEN38_V5_MM_LIB}" \
  -e "QWEN38_DFLASH2_ASCENDC=${QWEN38_DFLASH2_ASCENDC}" \
  -e "QWEN38_DFLASH2_W8A8_MODE=${QWEN38_DFLASH2_W8A8_MODE}" \
  -e "QWEN38_SAMPLING_27B=${QWEN38_SAMPLING_27B}" \
  -e "QWEN38_NPU_TOP_K_TOP_P=${QWEN38_NPU_TOP_K_TOP_P}" \
  -e "SHM_HCCL_LIB_PATH=${SHM_LIB}" \
  -e "SHM_HCCL_ASYNC_EAGER=${SHM_HCCL_ASYNC_EAGER}" \
  -e "SHM_HCCL_FP16_REDUCE=${SHM_HCCL_FP16_REDUCE}" \
  -e "SHM_HCCL_PINNED_D2H=${SHM_HCCL_PINNED_D2H}" \
  -e "SHM_HCCL_LARGE_OVERLAP=${SHM_HCCL_LARGE_OVERLAP}" \
  -e "SHM_HCCL_PART_MIN=${SHM_HCCL_PART_MIN}" \
  -e "SHM_HCCL_STATS=${SHM_HCCL_STATS}" \
  ${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"} \
  "${IMAGE}" \
  bash -c 'export PYTHONPATH="${QWEN38_PATCH_DIR}:${PYTHONPATH:-}"; exec "$@"' -- "${SERVE_ARGS[@]}"

docker ps --filter "name=${CONTAINER_NAME}" --format "{{.Names}}|{{.Status}}"
echo "Follow logs with: docker logs -f ${CONTAINER_NAME}"
