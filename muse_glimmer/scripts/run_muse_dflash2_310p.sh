#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Localhost-only, non-destructive TP4 experiment. Never stops an existing container.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
WIDTH=${MUSE_DFLASH2_BLOCK_SIZE:-16}
case "$WIDTH" in 8|16) ;; *) echo 'Width must be 8 or 16' >&2; exit 1 ;; esac
NAME=${NAME:-muse-dflash-$WIDTH}
MODEL=${MODEL:-/home/models/Muse-Glimmer-1.5-30B-w8a8-310p}
ASSISTANT=${ASSISTANT:-/home/models/Muse-Glimmer-1.5-30B-assistant-w8a8-310p}
CACHE=${CACHE:-/tmp/muse-glimmer-cache/$NAME}
PREFIX=${PREFIX:-0}
CACHE_FLAG=--no-enable-prefix-caching
if [[ $PREFIX == 1 ]]; then CACHE_FLAG=--enable-prefix-caching; fi
PLUGINS=muse_shm_310p,muse_glimmer.csrc.plugin,dflash2
if [[ ${MUSE_DFLASH2_G4:-0} == 1 ]]; then
    [[ -s $ROOT/muse_glimmer/csrc/build/libmuse_vector.so ]] || { echo 'Build vector first' >&2; exit 1; }
    PLUGINS+=,muse_glimmer.csrc.numa_plugin,muse_glimmer.csrc.vector_plugin
fi
if [[ ${MUSE_DFLASH2_MM:-0} == 1 ]]; then
    [[ -s $ROOT/muse_glimmer/csrc/build/libmuse_mm.so ]] || { echo 'Build ND-capable MM first' >&2; exit 1; }
    PLUGINS+=,muse_glimmer.csrc.mm_plugin
fi
KV_ARGS=(--block-size 128)
if [[ -n ${MUSE_KV_BYTES:-} ]]; then
    [[ $MUSE_KV_BYTES =~ ^[1-9][0-9]*$ && -s $ROOT/muse_glimmer/patches/muse_kv_310p.py ]] || {
        echo 'Need a positive MUSE_KV_BYTES and the physical KV budget plugin' >&2; exit 1;
    }
    PLUGINS+=,muse_kv_310p
    KV_ARGS+=(--kv-cache-memory-bytes "$MUSE_KV_BYTES")
fi
SHM=$ROOT/muse_glimmer/csrc/build/libcomm_muse.so
for file in "$MODEL/quant_model_description.json" "$ASSISTANT/model.safetensors" "$SHM" \
    "$ROOT/muse_glimmer/csrc/build/libmuse_attention.so" "$ROOT/muse_glimmer/csrc/libdflash2_muse_ascendc_310p.so"; do
    [[ -s $file ]] || { echo "Missing $file" >&2; exit 1; }
done
GRAPH=$(printf '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[%d,%d,%d]}' "$WIDTH" "$((WIDTH*2))" "$((WIDTH*4))")
SPEC=$(printf '{"method":"dflash","model":"/models/dflash","num_speculative_tokens":%d,"draft_tensor_parallel_size":4}' "$((WIDTH-1))")
mkdir -p "$CACHE"
docker run -d --name "$NAME" --network host --shm-size=4g \
  --device /dev/davinci0 --device /dev/davinci2 --device /dev/davinci4 --device /dev/davinci6 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  -v "$MODEL:/models/muse:ro" -v "$ROOT:/opt/muse:ro" -v "$SHM:/opt/libcomm_muse.so:ro" \
  -v "$ASSISTANT:/models/dflash:ro" -e DFLASH2_MODEL_DIR=/models/dflash \
  -e MUSE_DFLASH2_BLOCK_SIZE="$WIDTH" -e DFLASH2_PROB_DRAFT=1 -e DFLASH2_ACLGRAPH=1 \
  -e QWEN38_DFLASH2_ID_CAST=1 -e QWEN38_DFLASH2_CTX_VIEWS=1 \
  -e QWEN38_DFLASH2_FLAT_RING=1 -e QWEN38_DFLASH2_CTX_GRAPH=1 \
  -e MUSE_DFLASH2_PREFIX_HISTORY="$PREFIX" -e MUSE_PREFIX_CACHE_310P="$PREFIX" \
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
  --max-model-len "${MAX_LEN:-32768}" --max-num-batched-tokens "${BATCH_TOKENS:-4096}" \
  --max-num-seqs 4 --gpu-memory-utilization "${GPU_MEM:-0.88}" \
  --enable-prompt-tokens-details --compilation-config "$GRAPH" --no-async-scheduling "$CACHE_FLAG" \
  --override-generation-config '{"temperature":0.6,"top_p":0.95,"top_k":20}' \
  --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer \
  --language-model-only --quantization ascend --speculative-config "$SPEC" "${KV_ARGS[@]}"
