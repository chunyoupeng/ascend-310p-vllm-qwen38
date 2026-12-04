#!/bin/bash
# Ascend 310P3 (4x Atlas 300I Pro, TP=4) Stage 3 (ACLGraph + MTP) serving launcher
# specifically for ljsan1 (192.168.1.13) on isolated PORT=8005.
#
# Safety invariants for ljsan1:
#   - Default PORT=8005 (NEVER binds 8000 or 8080; leaves vllm-router/frpc/systemd intact)
#   - Default CONTAINER_NAME=qwen4-mtp-ljsan1
#   - Default KV_CACHE_MEMORY="" (gpu-memory-utilization=0.85 leaves ~5.35 GiB free/card
#     for MTP weights + draft graphs while still providing ~75K KV tokens)
#
# Usage:
#   # Fast 15-second 4-layer dummy MTP preflight (verifies graph capture + MTP wiring):
#   DUMMY_PREFLIGHT=1 ENABLE_MTP=1 NUM_SPEC=1 bash run_qwen4_mtp_ljsan1.sh
#
#   # Live Stage 3 ACLGraph + MTP=1 on PORT=8005:
#   ENABLE_MTP=1 NUM_SPEC=1 bash run_qwen4_mtp_ljsan1.sh
#
#   # Live Stage 3 ACLGraph + MTP=3 on PORT=8005:
#   ENABLE_MTP=1 NUM_SPEC=3 bash run_qwen4_mtp_ljsan1.sh
set -euo pipefail

PORT="${PORT:-8005}"
CONTAINER_NAME="${CONTAINER_NAME:-qwen4-mtp-ljsan1}"
MODEL_DIR="${MODEL_DIR:-/home/models/Qwen4-35B-A3B-w8a8}"
PATCH_DIR="${PATCH_DIR:-/home/models/qwen4_work/patches}"
SHM_DIR="${SHM_DIR:-/home/models/shm_hccl}"
SHM_LIB="${SHM_LIB:-${SHM_DIR}/libshm_hccl_v4.so}"
IMAGE="${IMAGE:-quay.io/ascend/vllm-ascend:v0.34.0rc1-310p}"

if [ "${PORT}" = "8000" ] || [ "${PORT}" = "8080" ]; then
  echo "ERROR: Refusing to bind reserved port ${PORT} on ljsan1 (use PORT=8005)." >&2
  exit 1
fi

# Host-SHM HCCL tuning (KunLun 2280 has PCIe P2P disabled)
SHM_HCCL_ASYNC_EAGER="${SHM_HCCL_ASYNC_EAGER:-0}"
SHM_HCCL_PART_REDUCE="${SHM_HCCL_PART_REDUCE:-1}"
SHM_HCCL_FP16_REDUCE="${SHM_HCCL_FP16_REDUCE:-0}"

# Serving & memory budgets (4x 21.5 GB = 86 GB HBM, 242 GiB host RAM for PLE)
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.85}"
KV_CACHE_MEMORY="${KV_CACHE_MEMORY:-}"
QUANTIZATION="${QUANTIZATION:-ascend}"
MAMBA_SSM_CACHE_DTYPE="${MAMBA_SSM_CACHE_DTYPE:-float16}"
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-0}"
LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-0}"

# Stage 3 toggles
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"
ENABLE_MTP="${ENABLE_MTP:-1}"
NUM_SPEC="${NUM_SPEC:-2}"
CAPTURE_SIZES="${CAPTURE_SIZES:-[1, 2, 4, 8, 16, 32]}"
DUMMY_PREFLIGHT="${DUMMY_PREFLIGHT:-0}"
QWEN4_MTP_310P_PATCH="${QWEN4_MTP_310P_PATCH:-1}"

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
echo "  ENFORCE_EAGER=${ENFORCE_EAGER} ENABLE_MTP=${ENABLE_MTP} NUM_SPEC=${NUM_SPEC} DUMMY_PREFLIGHT=${DUMMY_PREFLIGHT}"
echo "  KV_CACHE_MEMORY=${KV_CACHE_MEMORY} MAX_NUM_SEQS=${MAX_NUM_SEQS} CAPTURE_SIZES=${CAPTURE_SIZES}"

mkdir -p /home/models/.vllm_cache_qwen4_mtp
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
  --enable-auto-tool-choice
  --tool-call-parser qwen4
  --reasoning-parser qwen4
)

if [ "${DUMMY_PREFLIGHT}" = "1" ]; then
  SERVE_ARGS+=(
    --load-format dummy
    --hf-overrides '{"text_config": {"num_hidden_layers": 4, "ple_layer_ids": []}}'
  )
else
  SERVE_ARGS+=(--engram-config '{"cpu_offload": true}')
  if [ -n "${QUANTIZATION}" ] && [ "${QUANTIZATION}" != "none" ]; then
    SERVE_ARGS+=(--quantization "${QUANTIZATION}")
  fi
fi

if [ -n "${KV_CACHE_MEMORY}" ] && [ "${DUMMY_PREFLIGHT}" != "1" ]; then
  SERVE_ARGS+=(--kv-cache-memory "${KV_CACHE_MEMORY}")
fi

if [ "${ENABLE_PREFIX_CACHING}" = "1" ]; then
  SERVE_ARGS+=(--enable-prefix-caching)
else
  SERVE_ARGS+=(--no-enable-prefix-caching)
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
  -v /home/models/.vllm_cache_qwen4_mtp:/root/.cache/vllm \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e "QWEN4_PATCH_DIR=${PATCH_DIR}" \
  -e QWEN4_310P_PATCHES=1 \
  -e QWEN4_310P_STRICT_OPS=1 \
  -e QWEN4_310P_STRICT_STARTUP=1 \
  -e "QWEN4_MTP_310P_PATCH=${QWEN4_MTP_310P_PATCH}" \
  -e "SHM_HCCL_LIB_PATH=${SHM_LIB}" \
  -e "SHM_HCCL_ASYNC_EAGER=${SHM_HCCL_ASYNC_EAGER}" \
  -e "SHM_HCCL_PART_REDUCE=${SHM_HCCL_PART_REDUCE}" \
  -e "SHM_HCCL_FP16_REDUCE=${SHM_HCCL_FP16_REDUCE}" \
  "${IMAGE}" \
  bash -c '
    mkdir -p /tmp/qwen4_mtp_overlay
    cat > /tmp/qwen4_mtp_overlay/sitecustomize.py << '\''PYEOF'\''
import os, sys
pdir = os.environ.get("QWEN4_PATCH_DIR", "/home/models/qwen4_work/patches")
if pdir and pdir not in sys.path:
    sys.path.insert(0, pdir)
if os.environ.get("QWEN4_310P_PATCHES", "0") == "1":
    import register_qwen4_310p
    register_qwen4_310p.install_all(
        strict_ops=os.environ.get("QWEN4_310P_STRICT_OPS", "0") == "1",
        eager=False,
    )
if os.environ.get("QWEN4_MTP_310P_PATCH", "1") == "1":
    import mtp_qwen4_310p
    mtp_qwen4_310p.install_mtp_qwen4_310p_patches(eager=False)
PYEOF
    export PYTHONPATH="/tmp/qwen4_mtp_overlay:${QWEN4_PATCH_DIR}:${PYTHONPATH:-}"
    exec "$@"
  ' -- "${SERVE_ARGS[@]}"

docker ps --filter "name=${CONTAINER_NAME}" --format "{{.Names}}|{{.Status}}"
echo "Follow logs with: docker logs -f ${CONTAINER_NAME}"
