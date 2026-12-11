#!/bin/bash
# Ascend 310P3 (4x Atlas 300I Pro, TP=4) serving launcher for Qwen4-35B-A3B-w8a8.
#
# Usage:
#   # Stage 1: Clean E2E bring-up (enforce-eager, no MTP)
#   bash run_qwen4_35b_a3b_310p.sh
#
#   # Stage 2: Enable FULL_DECODE_ONLY ACLGraph (after eager is verified)
#   ENFORCE_EAGER=0 bash run_qwen4_35b_a3b_310p.sh
#
#   # Stage 3: Enable ACLGraph + MTP speculative decoding
#   ENFORCE_EAGER=0 ENABLE_MTP=1 NUM_SPEC=3 bash run_qwen4_35b_a3b_310p.sh
set -euo pipefail

PORT="${PORT:-8004}"
CONTAINER_NAME="${CONTAINER_NAME:-qwen4-35b-a3b-310p}"
MODEL_DIR="${MODEL_DIR:-/home/models/Qwen4-35B-A3B-w8a8}"
PATCH_DIR="${PATCH_DIR:-/home/models/qwen4_work/patches}"
CSRC_DIR="${CSRC_DIR:-/home/models/qwen4_work/csrc}"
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

# Native Ascend C++ kernels & runtime optimization toggles (Sprint v4 ALL-IN)
QWEN4_HC_ASCENDC="${QWEN4_HC_ASCENDC:-1}"
QWEN4_HC_W8A8_FUSE="${QWEN4_HC_W8A8_FUSE:-1}"
QWEN4_HC_W8A8_FUSE_MTP="${QWEN4_HC_W8A8_FUSE_MTP:-0}"
QWEN4_HC_ROWWISE_REUSE="${QWEN4_HC_ROWWISE_REUSE:-1}"
QWEN4_QSA_ASCENDC="${QWEN4_QSA_ASCENDC:-1}"
QWEN4_QSA_META_ASCENDC="${QWEN4_QSA_META_ASCENDC:-1}"
QWEN4_QSA_MERGE_PROJ="${QWEN4_QSA_MERGE_PROJ:-1}"
QWEN4_QSA_IDX_GROUPED_K="${QWEN4_QSA_IDX_GROUPED_K:-1}"
QWEN4_MOE_GDN_ASCENDC="${QWEN4_MOE_GDN_ASCENDC:-1}"
QWEN4_MOE_SHARED_CUBE="${QWEN4_MOE_SHARED_CUBE:-1}"
QWEN4_MOE_SHARED_CUBE_MAX_T="${QWEN4_MOE_SHARED_CUBE_MAX_T:-2}"
QWEN4_MOE_SHARED_OVERLAP="${QWEN4_MOE_SHARED_OVERLAP:-1}"
QWEN4_GDN_MERGE_BA="${QWEN4_GDN_MERGE_BA:-0}"
QWEN4_MTP_DRAFT_ASCENDC="${QWEN4_MTP_DRAFT_ASCENDC:-1}"
QWEN4_PLE_CONV_ASCENDC="${QWEN4_PLE_CONV_ASCENDC:-1}"
QWEN4_PLE_SKIP_UNOWNED="${QWEN4_PLE_SKIP_UNOWNED:-1}"
QWEN4_RUNTIME_OPT_310P="${QWEN4_RUNTIME_OPT_310P:-1}"
QWEN4_ASYNC_MTP="${QWEN4_ASYNC_MTP:-1}"
QWEN4_VEC_SEQ_LENS="${QWEN4_VEC_SEQ_LENS:-1}"
QWEN4_SKIP_NUMA_MIGRATE="${QWEN4_SKIP_NUMA_MIGRATE:-1}"
QWEN4_KV_MEMSET_ASYNC="${QWEN4_KV_MEMSET_ASYNC:-1}"
QWEN4_SHARDED_SAMPLING="${QWEN4_SHARDED_SAMPLING:-1}"
QWEN4_SAMPLING_ASCENDC="${QWEN4_SAMPLING_ASCENDC:-1}"
QWEN4_NPU_TOP_K_TOP_P="${QWEN4_NPU_TOP_K_TOP_P:-1}"
QWEN4_PREFILL_OPT_310P="${QWEN4_PREFILL_OPT_310P:-1}"
QWEN4_PREFILL_QSA_IDX_V2="${QWEN4_PREFILL_QSA_IDX_V2:-1}"
QWEN4_PREFILL_QSA_CUBE4="${QWEN4_PREFILL_QSA_CUBE4:-1}"
QWEN4_PREFILL_GDN_FWD_ASCENDC="${QWEN4_PREFILL_GDN_FWD_ASCENDC:-1}"
QWEN4_PREFIX_CACHE_310P="${QWEN4_PREFIX_CACHE_310P:-1}"
QWEN4_FIX_CPU_BINDING="${QWEN4_FIX_CPU_BINDING:-1}"
QWEN4_ZERO_SYNC_REJECTION="${QWEN4_ZERO_SYNC_REJECTION:-1}"
QWEN4_SHARDED_LOGITS="${QWEN4_SHARDED_LOGITS:-1}"
QWEN4_LM_HEAD_NZ="${QWEN4_LM_HEAD_NZ:-1}"
QWEN4_DRAFT_LM_HEAD_W8A8="${QWEN4_DRAFT_LM_HEAD_W8A8:-1}"
QWEN4_ONLINE_W8A8_TARGETS="${QWEN4_ONLINE_W8A8_TARGETS:-shared_expert,gdn,qsa}"
QWEN4_STEP_TIMER="${QWEN4_STEP_TIMER:-0}"
QWEN4_STEP_TIMER_SYNC="${QWEN4_STEP_TIMER_SYNC:-0}"

# Host-SHM HCCL tuning (KunLun 2280 has PCIe P2P disabled)
SHM_HCCL_ASYNC_EAGER="${SHM_HCCL_ASYNC_EAGER:-0}"
SHM_HCCL_PART_REDUCE="${SHM_HCCL_PART_REDUCE:-1}"
SHM_HCCL_FP16_REDUCE="${SHM_HCCL_FP16_REDUCE:-0}"
SHM_HCCL_PINNED_D2H="${SHM_HCCL_PINNED_D2H:-1}"
SHM_HCCL_PART_MIN="${SHM_HCCL_PART_MIN:-65536}"
SHM_HCCL_STATS="${SHM_HCCL_STATS:-0}"

# Serving & memory budgets (4x 21.5 GB = 86 GB HBM, 246 GiB host RAM for PLE)
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
KV_CACHE_MEMORY="${KV_CACHE_MEMORY:-5376M}"
QUANTIZATION="${QUANTIZATION:-ascend}"
MAMBA_SSM_CACHE_DTYPE="${MAMBA_SSM_CACHE_DTYPE:-float16}"
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-1}"
ENABLE_PROMPT_TOKENS_DETAILS="${ENABLE_PROMPT_TOKENS_DETAILS:-1}"
DEFAULT_TEMPERATURE="${DEFAULT_TEMPERATURE:-}"
OVERRIDE_GENERATION_CONFIG="${OVERRIDE_GENERATION_CONFIG:-}"
if [ -z "${OVERRIDE_GENERATION_CONFIG}" ] && [ -n "${DEFAULT_TEMPERATURE}" ]; then
  OVERRIDE_GENERATION_CONFIG="{\"temperature\": ${DEFAULT_TEMPERATURE}}"
fi
LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-0}"

# Bring-up stage toggles
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"
ENABLE_MTP="${ENABLE_MTP:-0}"
NUM_SPEC="${NUM_SPEC:-3}"
if [ -z "${CAPTURE_SIZES:-}" ]; then
  if [ "${ENABLE_MTP}" = "1" ]; then
    CAPTURE_SIZES="[1, 2, 4, 8, 16, 32]"
  else
    CAPTURE_SIZES="[1, 2, 4, 8, 16]"
  fi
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
echo "  PATCH_DIR=${PATCH_DIR}"
echo "  SHM_LIB=${SHM_LIB}"
echo "  ENFORCE_EAGER=${ENFORCE_EAGER} ENABLE_MTP=${ENABLE_MTP} MAX_MODEL_LEN=${MAX_MODEL_LEN}"

mkdir -p /home/models/.vllm_cache
docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
rm -f /dev/shm/vllm_shm_*

SERVE_ARGS=(
  vllm serve "${MODEL_DIR}"
  --served-model-name Qwen/Qwen4-35B-A3B Qwen4-35B-A3B
  --host 0.0.0.0
  --port "${PORT}"
  --tensor-parallel-size 4
  --dtype float16
  --mamba-ssm-cache-dtype "${MAMBA_SSM_CACHE_DTYPE}"
  --max-model-len "${MAX_MODEL_LEN}"
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}"
  --max-num-seqs "${MAX_NUM_SEQS}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
  --safetensors-load-strategy prefetch
  --trust-remote-code
  --tokenizer-mode qwen4
  --engram-config '{"cpu_offload": true}'
  --enable-auto-tool-choice
  --tool-call-parser qwen4
  --reasoning-parser qwen4
)

if [ -n "${QUANTIZATION}" ] && [ "${QUANTIZATION}" != "none" ]; then
  SERVE_ARGS+=(--quantization "${QUANTIZATION}")
fi

if [ -n "${KV_CACHE_MEMORY}" ]; then
  SERVE_ARGS+=(--kv-cache-memory-bytes "${KV_CACHE_MEMORY}")
fi

if [ "${ENABLE_PREFIX_CACHING}" = "1" ]; then
  SERVE_ARGS+=(--enable-prefix-caching)
else
  SERVE_ARGS+=(--no-enable-prefix-caching)
fi

if [ "${ENABLE_PROMPT_TOKENS_DETAILS}" = "1" ]; then
  SERVE_ARGS+=(--enable-prompt-tokens-details)
fi

if [ -n "${OVERRIDE_GENERATION_CONFIG}" ]; then
  SERVE_ARGS+=(--override-generation-config "${OVERRIDE_GENERATION_CONFIG}")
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

if [ "${ENABLE_MTP}" = "1" ]; then
  SERVE_ARGS+=(
    --speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": ${NUM_SPEC}}"
  )
fi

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
  -e "QWEN4_PATCH_DIR=${PATCH_DIR}" \
  -e "QWEN4_CSRC_DIR=${CSRC_DIR}" \
  -e QWEN4_310P_PATCHES=1 \
  -e QWEN4_310P_STRICT_OPS=1 \
  -e QWEN4_310P_STRICT_STARTUP=1 \
  -e "QWEN4_HC_ASCENDC=${QWEN4_HC_ASCENDC}" \
  -e "QWEN4_HC_W8A8_FUSE=${QWEN4_HC_W8A8_FUSE}" \
  -e "QWEN4_HC_W8A8_FUSE_MTP=${QWEN4_HC_W8A8_FUSE_MTP}" \
  -e "QWEN4_HC_ROWWISE_REUSE=${QWEN4_HC_ROWWISE_REUSE}" \
  -e "QWEN4_QSA_ASCENDC=${QWEN4_QSA_ASCENDC}" \
  -e "QWEN4_QSA_META_ASCENDC=${QWEN4_QSA_META_ASCENDC}" \
  -e "QWEN4_QSA_MERGE_PROJ=${QWEN4_QSA_MERGE_PROJ}" \
  -e "QWEN4_QSA_IDX_GROUPED_K=${QWEN4_QSA_IDX_GROUPED_K}" \
  -e "QWEN4_MOE_GDN_ASCENDC=${QWEN4_MOE_GDN_ASCENDC}" \
  -e "QWEN4_MOE_SHARED_CUBE=${QWEN4_MOE_SHARED_CUBE}" \
  -e "QWEN4_MOE_SHARED_CUBE_MAX_T=${QWEN4_MOE_SHARED_CUBE_MAX_T}" \
  -e "QWEN4_MOE_SHARED_OVERLAP=${QWEN4_MOE_SHARED_OVERLAP}" \
  -e "QWEN4_GDN_MERGE_BA=${QWEN4_GDN_MERGE_BA}" \
  -e "QWEN4_MTP_DRAFT_ASCENDC=${QWEN4_MTP_DRAFT_ASCENDC}" \
  -e "QWEN4_PLE_CONV_ASCENDC=${QWEN4_PLE_CONV_ASCENDC}" \
  -e "QWEN4_PLE_SKIP_UNOWNED=${QWEN4_PLE_SKIP_UNOWNED}" \
  -e "QWEN4_RUNTIME_OPT_310P=${QWEN4_RUNTIME_OPT_310P}" \
  -e "QWEN4_ASYNC_MTP=${QWEN4_ASYNC_MTP}" \
  -e "QWEN4_VEC_SEQ_LENS=${QWEN4_VEC_SEQ_LENS}" \
  -e "QWEN4_SKIP_NUMA_MIGRATE=${QWEN4_SKIP_NUMA_MIGRATE}" \
  -e "QWEN4_KV_MEMSET_ASYNC=${QWEN4_KV_MEMSET_ASYNC}" \
  -e "QWEN4_SHARDED_SAMPLING=${QWEN4_SHARDED_SAMPLING}" \
  -e "QWEN4_SAMPLING_ASCENDC=${QWEN4_SAMPLING_ASCENDC}" \
  -e "QWEN4_NPU_TOP_K_TOP_P=${QWEN4_NPU_TOP_K_TOP_P}" \
  -e "QWEN4_PREFILL_OPT_310P=${QWEN4_PREFILL_OPT_310P}" \
  -e "QWEN4_PREFILL_QSA_IDX_V2=${QWEN4_PREFILL_QSA_IDX_V2}" \
  -e "QWEN4_PREFILL_QSA_CUBE4=${QWEN4_PREFILL_QSA_CUBE4}" \
  -e "QWEN4_PREFILL_GDN_FWD_ASCENDC=${QWEN4_PREFILL_GDN_FWD_ASCENDC}" \
  -e "QWEN4_PREFIX_CACHE_310P=${QWEN4_PREFIX_CACHE_310P}" \
  -e "QWEN4_FIX_CPU_BINDING=${QWEN4_FIX_CPU_BINDING}" \
  -e "QWEN4_ZERO_SYNC_REJECTION=${QWEN4_ZERO_SYNC_REJECTION}" \
  -e "QWEN4_SHARDED_LOGITS=${QWEN4_SHARDED_LOGITS}" \
  -e "QWEN4_LM_HEAD_NZ=${QWEN4_LM_HEAD_NZ}" \
  -e "QWEN4_DRAFT_LM_HEAD_W8A8=${QWEN4_DRAFT_LM_HEAD_W8A8}" \
  -e "QWEN4_ONLINE_W8A8_TARGETS=${QWEN4_ONLINE_W8A8_TARGETS}" \
  -e "QWEN4_STEP_TIMER=${QWEN4_STEP_TIMER}" \
  -e "QWEN4_STEP_TIMER_SYNC=${QWEN4_STEP_TIMER_SYNC}" \
  -e "SHM_HCCL_LIB_PATH=${SHM_LIB}" \
  -e "SHM_HCCL_ASYNC_EAGER=${SHM_HCCL_ASYNC_EAGER}" \
  -e "SHM_HCCL_PART_REDUCE=${SHM_HCCL_PART_REDUCE}" \
  -e "SHM_HCCL_FP16_REDUCE=${SHM_HCCL_FP16_REDUCE}" \
  -e "SHM_HCCL_PINNED_D2H=${SHM_HCCL_PINNED_D2H}" \
  -e "SHM_HCCL_PART_MIN=${SHM_HCCL_PART_MIN}" \
  -e "SHM_HCCL_STATS=${SHM_HCCL_STATS}" \
  "${IMAGE}" \
  bash -c 'export PYTHONPATH="${QWEN4_PATCH_DIR}:${PYTHONPATH:-}"; exec "$@"' -- "${SERVE_ARGS[@]}"

docker ps --filter "name=${CONTAINER_NAME}" --format "{{.Names}}|{{.Status}}"
echo "Follow logs with: docker logs -f ${CONTAINER_NAME}"
