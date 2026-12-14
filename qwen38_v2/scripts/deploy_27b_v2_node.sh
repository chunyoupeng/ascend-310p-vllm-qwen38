#!/bin/bash
# Reusable single-node deployer for Qwen3.8-27B 310P3 Sprint v2 (v0.34 + 3 Ascend C++ libs + SHMv7).
#
# Usage:
#   bash qwen38_v2/scripts/deploy_27b_v2_node.sh ljsan2 [--port 8000] [--no-start] [--clear-cache]
#   DFLASH2_W8A8_MODE=mlp bash qwen38_v2/scripts/deploy_27b_v2_node.sh ljsan3 --port 8004
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: $0 <ssh_host> [--port 8000] [--container NAME] [--no-start] [--clear-cache]" >&2
  exit 1
fi

HOST="$1"
shift

PORT="${PORT:-8000}"
CONTAINER_NAME="${CONTAINER_NAME:-}"
NO_START=0
CLEAR_CACHE=0
DFLASH2_W8A8_MODE="${DFLASH2_W8A8_MODE:-fp16}"
IMAGE="${IMAGE:-quay.io/ascend/vllm-ascend:v0.34.0rc1-310p}"

EXPERIMENT_ENV=""
for flag in QWEN38_PREFIX_COW_DIRECT QWEN38_DFLASH2_CTX_VIEWS QWEN38_MROPE_BULK_STAGE \
            QWEN38_ISOLATE_LONG_PREFILL QWEN38_DFLASH2_CTX_GRAPH QWEN38_DFLASH2_FLAT_RING QWEN38_DFLASH2_ID_CAST \
            QWEN38_SPLIT_KV QWEN38_V5_MM QWEN38_DFLASH2_PREFIX_HISTORY QWEN38_DFLASH2_PREFIX_CHAIN; do
  case "${!flag:-0}" in
    0|1) EXPERIMENT_ENV+=" ${flag}=${!flag:-0}" ;;
    *) echo "${flag} must be 0 or 1" >&2; exit 1 ;;
  esac
done

while [ $# -gt 0 ]; do
  case "$1" in
    --port) PORT="$2"; shift 2 ;;
    --container) CONTAINER_NAME="$2"; shift 2 ;;
    --no-start) NO_START=1; shift ;;
    --clear-cache) CLEAR_CACHE=1; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

if [ -z "${CONTAINER_NAME}" ]; then
  if [ "${PORT}" = "8000" ]; then
    CONTAINER_NAME="qwen38-27b-v2"
  else
    CONTAINER_NAME="qwen38-27b-v2-${PORT}"
  fi
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
REMOTE_WORK="/home/models/qwen38_v2_work"

echo "=== [1/4] Syncing qwen38_v2 & shm_hccl_v7.cpp -> ${HOST}:${REMOTE_WORK} ==="
COPYFILE_DISABLE=1 tar -C "${REPO_ROOT}/qwen38_v2" \
  --exclude='__pycache__' --exclude='*.pyc' --exclude='*.so' \
  -czf - . | ssh "${HOST}" "mkdir -p ${REMOTE_WORK} /home/models/shm_hccl && tar -C ${REMOTE_WORK} -xzf -"
scp -q "${REPO_ROOT}/shm_hccl/shm_hccl_v7.cpp" "${HOST}:/home/models/shm_hccl/shm_hccl_v7.cpp"

echo "=== [2/4] Compiling all 4 native 310P3 .so libraries on ${HOST} ==="
CACHE_CMD=""
if [ "${CLEAR_CACHE}" = "1" ]; then
  CACHE_CMD="rm -rf /home/models/.vllm_cache/torch_compile_cache && "
fi
ssh "${HOST}" "docker run --rm -v /home/models:/home/models ${IMAGE} bash -c '${CACHE_CMD}QWEN38_SPLIT_KV=${QWEN38_SPLIT_KV:-0} QWEN38_V5_MM=${QWEN38_V5_MM:-0} bash ${REMOTE_WORK}/csrc/build_all_27b_310p.sh'"

if [ "${NO_START}" = "1" ]; then
  echo "=== [3/4] --no-start set; build complete on ${HOST} ==="
  exit 0
fi

echo "=== [3/4] Launching ${CONTAINER_NAME} on ${HOST}:${PORT} (DFlash2 mode=${DFLASH2_W8A8_MODE}) ==="
ssh "${HOST}" "PORT=${PORT} CONTAINER_NAME=${CONTAINER_NAME} QWEN38_DFLASH2_W8A8_MODE=${DFLASH2_W8A8_MODE}${EXPERIMENT_ENV} bash ${REMOTE_WORK}/scripts/run_qwen38_27b_v034_310p.sh"

echo "=== [4/4] Waiting for ${HOST}:${PORT}/health ==="
ssh "${HOST}" "for i in \$(seq 1 180); do
  if ! docker ps --format '{{.Names}}' | grep -qx '${CONTAINER_NAME}'; then
    echo 'ERROR: container ${CONTAINER_NAME} exited early!' >&2
    docker logs --tail 60 '${CONTAINER_NAME}' 2>&1
    exit 1
  fi
  if curl -sf http://127.0.0.1:${PORT}/health >/dev/null 2>&1; then
    echo 'READY: ${HOST}:${PORT} healthy after '\$((i*3))'s'
    exit 0
  fi
  sleep 3
done
echo 'ERROR: timed out waiting for ${HOST}:${PORT}/health' >&2
exit 1"
