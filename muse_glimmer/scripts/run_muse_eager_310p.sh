#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Non-destructive, localhost-only Phase 1/2 baseline. Refuses a duplicate name.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
NAME=${NAME:-muse-glimmer-eager}
MODEL=${MODEL:-/home/models/Muse-Glimmer-1.5-30B}
CACHE=${CACHE:-/tmp/muse-glimmer-cache/$NAME}
SHM=${SHM_HCCL_LIB_PATH:-$ROOT/muse_glimmer/csrc/build/libcomm_muse.so}
if [[ ! -f "$SHM" && -z ${SHM_HCCL_LIB_PATH:-} ]]; then
    SHM=/home/models/q38-v12-prod/lab/libcomm_v12.so
fi
[[ -f $SHM && -f $MODEL/config.json && -f $ROOT/qwen38_v2/patches/runtime_27b_310p.py ]] || {
    echo 'Missing SHM library, model or v12 transport hooks' >&2; exit 1;
}
for arg in "$@"; do
    case "$arg" in
        --host|--host=*|--port|--port=*|--uds|--uds=*)
            echo 'Endpoint overrides are disabled on the loopback launcher' >&2; exit 1 ;;
    esac
done
ARGS=()
DEFAULT_PLUGINS=muse_shm_310p
if [[ -f "$MODEL/quant_model_description.json" ]]; then
    MM_IMAGE_LIMIT=${MM_IMAGE_LIMIT:-1}
    case $MM_IMAGE_LIMIT in
        1|2) ;;
        *) echo 'MM_IMAGE_LIMIT must be 1 or 2' >&2; exit 1 ;;
    esac
    MM_LIMITS=$(printf '{"image":%d,"video":{"count":1,"num_frames":8}}' "$MM_IMAGE_LIMIT")
    ARGS+=(--quantization ascend --limit-mm-per-prompt "$MM_LIMITS")
    DEFAULT_PLUGINS+=,muse_glimmer.mm.vit_310p
else
    ARGS+=(--language-model-only)
fi
PLUGINS=${MUSE_GLIMMER_PLUGINS:-$DEFAULT_PLUGINS}
case ${ENFORCE_EAGER:-1} in
    1) ARGS+=(--enforce-eager); MAX_NUM_SEQS=${MAX_NUM_SEQS:-2} ;;
    0)
        if [[ ,$PLUGINS, != *,muse_glimmer.csrc.plugin,* || ! -f $ROOT/muse_glimmer/csrc/build/libmuse_attention.so ]]; then
            echo 'ACLGraph requires muse_glimmer.csrc.plugin and libmuse_attention.so' >&2; exit 1
        fi
        MAX_NUM_SEQS=${MAX_NUM_SEQS:-4}
        # Keep ACLGraph capture, but avoid Dynamo tracing the 310P op wrappers.
        ARGS+=(--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,3,4]}') ;;
    *) echo 'ENFORCE_EAGER must be 0 or 1' >&2; exit 1 ;;
esac
mkdir -p "$CACHE"
docker run -d --name "$NAME" --network host --shm-size=4g \
  --device /dev/davinci0 --device /dev/davinci2 --device /dev/davinci4 --device /dev/davinci6 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  -v "$MODEL:/models/muse:ro" -v "$ROOT:/opt/muse:ro" -v "$SHM:/opt/libcomm_muse.so:ro" \
  -v "$CACHE:/root/.cache" -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 \
  -e MUSE_GLIMMER_310P_PATCHES=1 -e "MUSE_GLIMMER_PLUGINS=$PLUGINS" \
  -e "MUSE_VECTOR_POLICY=${MUSE_VECTOR_POLICY:-decode}" \
  -e "SHM_HCCL_OMP_MIN_ELEMS=${SHM_HCCL_OMP_MIN_ELEMS:-16384}" \
  -e "SHM_HCCL_OMP_MAX_ELEMS=${SHM_HCCL_OMP_MAX_ELEMS:-65536}" \
  -e SHM_HCCL_LIB_PATH=/opt/libcomm_muse.so -e SHM_HCCL_ASYNC_EAGER=0 -e SHM_HCCL_FP16_REDUCE=0 \
  -e SHM_HCCL_PINNED_D2H=1 -e SHM_HCCL_LARGE_OVERLAP=1 -e SHM_HCCL_V8_PIPE=1 \
  -e SHM_HCCL_V8_MIN_ROWS=512 -e SHM_HCCL_V8_TILES=16 -e SHM_HCCL_V8_SLOTS=1 \
  -e SHM_HCCL_V8_LANE_GATHER=1 -e SHM_HCCL_V11_LOCAL=1 \
  -e OMP_DYNAMIC=FALSE -e OMP_THREAD_LIMIT=10 -e OMP_NUM_THREADS=1 \
  -e TASK_QUEUE_ENABLE=1 -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-310p \
  bash -c 'export PYTHONPATH="/opt/muse/muse_glimmer/patches:/opt/muse:${PYTHONPATH:-}"; exec "$@"' -- \
  vllm serve /models/muse --served-model-name Muse-Glimmer-1.5-30B \
  --host 127.0.0.1 --port 18004 --tensor-parallel-size 4 --dtype float16 \
  --max-model-len "${MAX_LEN:-8192}" --max-num-batched-tokens "${BATCH_TOKENS:-1024}" \
  --max-num-seqs "$MAX_NUM_SEQS" --gpu-memory-utilization "${GPU_MEM:-0.88}" \
  --block-size 128 --no-async-scheduling --no-enable-prefix-caching \
  --override-generation-config '{"temperature":0.6,"top_p":0.95,"top_k":20}' \
  --enable-prompt-tokens-details --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer \
  "${ARGS[@]}" "$@"
