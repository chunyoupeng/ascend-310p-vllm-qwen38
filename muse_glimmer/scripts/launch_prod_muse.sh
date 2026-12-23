#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Production TP=4 Ascend 310P3 launcher for Muse-Glimmer-1.5-30B ALL-IN
# (W8A8 + 50L ViT-G/14 vit_310p + 2.8B W8A8 DFlash-2 1+7 + G4 pre-SHM NUMA/SWA/decode Vector + ND MM + Prefix Cache).
set -euo pipefail

ROOT=${ROOT:-/home/models/muse-glimmer-prod}
NAME=${NAME:-muse-glimmer-30b-prod}
HOST=${HOST:-0.0.0.0}
PORT=${PORT:-8000}
MODEL=${MODEL:-/home/models/Muse-Glimmer-1.5-30B-w8a8-310p}
ASSISTANT=${ASSISTANT:-/home/models/Muse-Glimmer-1.5-30B-assistant-w8a8-310p}
CACHE=${CACHE:-/home/models/muse-glimmer-cache/$NAME}

WIDTH=${MUSE_DFLASH2_BLOCK_SIZE:-8}
PREFIX=${PREFIX:-1}
ENABLE_VISION=${ENABLE_VISION:-1}
MAX_LEN=${MAX_LEN:-131072}
MUSE_KV_BYTES=${MUSE_KV_BYTES:-4150000000}
BATCH_TOKENS=${BATCH_TOKENS:-4096}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-4}
GPU_MEM=${GPU_MEM:-0.92}
MM_IMAGE_LIMIT=${MM_IMAGE_LIMIT:-}
MM_VIDEO_LIMIT=${MM_VIDEO_LIMIT:-0}

CACHE_FLAG=--no-enable-prefix-caching
if [[ "$PREFIX" == "1" ]]; then
  CACHE_FLAG=--enable-prefix-caching
fi

PLUGINS="muse_shm_310p,muse_glimmer.csrc.numa_plugin,muse_glimmer.csrc.plugin,muse_glimmer.csrc.vector_plugin,muse_glimmer.csrc.mm_plugin,dflash2"
VISION_ARGS=()
if [[ "$ENABLE_VISION" == "1" ]]; then
  PLUGINS+=",muse_glimmer.mm.vit_310p"
  if [[ "$MM_VIDEO_LIMIT" == "0" ]]; then
    if [[ -n "$MM_IMAGE_LIMIT" ]]; then
      VISION_ARGS+=(--limit-mm-per-prompt "{\"image\":${MM_IMAGE_LIMIT},\"video\":0}")
    else
      VISION_ARGS+=(--limit-mm-per-prompt '{"video":0}')
    fi
  else
    if [[ -n "$MM_IMAGE_LIMIT" ]]; then
      VISION_ARGS+=(--limit-mm-per-prompt "{\"image\":${MM_IMAGE_LIMIT},\"video\":{\"count\":${MM_VIDEO_LIMIT},\"num_frames\":8}}")
    else
      VISION_ARGS+=(--limit-mm-per-prompt "{\"video\":{\"count\":${MM_VIDEO_LIMIT},\"num_frames\":8}}")
    fi
  fi
else
  VISION_ARGS+=(--language-model-only)
fi

PREFILL_MODE=${MUSE_PREFILL_MODE:-off}
case "$PREFILL_MODE" in
  off) ;;
  post|pipeline|three|stagger)
    # Only promote the tested single-host TP4 profile. Wave and profiling stay local.
    if [[ "${MUSE_VECTOR_POLICY:-norm}" != norm ]]; then
      echo "Prefill pipeline requires MUSE_VECTOR_POLICY=norm" >&2
      exit 1
    fi
    if [[ "$HOST" != 127.0.0.1 || "$PORT" != 18004 ]] &&
       [[ "$PREFILL_MODE" != stagger || "$BATCH_TOKENS" != 4096 || "$MAX_NUM_SEQS" != 4 ||
          "$MAX_LEN" != 172032 || "$MUSE_KV_BYTES" != 5200000000 || "$WIDTH" != 8 ||
          "$ENABLE_VISION" != 1 || "${MUSE_VIT_TP_MLP:-0}" != 1 || "$MM_VIDEO_LIMIT" != 0 ||
          "$PREFIX" != 1 || "${MUSE_RMS_FAST:-0}" != 1 || "${MUSE_OVERLAP_SWA:-0}" != 1 ||
          "${SHM_HCCL_FUSED_TP4:-0}" != 0 || "${MUSE_PROFILE_4K:-0}" != 0 || -n "${MUSE_WAVE_ROLE:-}" ]]; then
      echo "Outside 127.0.0.1:18004 only the single-host stagger 168K profile is supported" >&2
      exit 1
    fi
    PLUGINS+=",muse_glimmer.csrc.prefill_pipeline"
    ;;
  *) echo "Unknown MUSE_PREFILL_MODE: $PREFILL_MODE" >&2; exit 1 ;;
esac
WAVE_ARGS=()
if [[ -n "${MUSE_WAVE_ROLE:-}" ]]; then
  if [[ ! "$MUSE_WAVE_ROLE" =~ ^[ABC]$ || "$PREFILL_MODE" != stagger || "$PREFIX" != 0 ||
        "$MAX_NUM_SEQS" != 1 || "${RESTART_POLICY:-}" != no || ! -f "${MUSE_WAVE_KEY:-}" ]]; then
    echo "Wave requires an isolated single-slot stagger lab, no prefix reuse, and a private key file" >&2
    exit 1
  fi
  WAVE_ARGS+=(-v "$MUSE_WAVE_KEY:/run/muse-wave-key:ro"
              -e "MUSE_WAVE_ROLE=$MUSE_WAVE_ROLE" -e "MUSE_WAVE_HOSTS=${MUSE_WAVE_HOSTS:?}"
              -e "MUSE_WAVE_LIMITS=${MUSE_WAVE_LIMITS:?}" -e "MUSE_WAVE_PORT=${MUSE_WAVE_PORT:-18164}")
  PLUGINS+=",muse_glimmer.csrc.wave_runtime"
fi
if [[ "${MUSE_RMS_FAST:-0}" == 1 ]]; then
  if [[ "$PREFILL_MODE" == off || ! -s "$ROOT/muse_glimmer/csrc/build/libmuse_rms_fast.so" ]]; then
    echo "MUSE_RMS_FAST requires a prefill pipeline and a built RMS library" >&2
    exit 1
  fi
fi
if [[ "${MUSE_OVERLAP_SWA:-0}" == 1 ]]; then
  if [[ "$PREFILL_MODE" == off || ! -s "$ROOT/muse_glimmer/csrc/build/libmuse_attention_overlap.so" ]]; then
    echo "MUSE_OVERLAP_SWA requires a prefill pipeline and the overlap library" >&2
    exit 1
  fi
fi
if [[ "${MUSE_PROFILE_4K:-0}" == 1 ]]; then
  PLUGINS+=",muse_glimmer.csrc.profile_plugin"
fi

KV_ARGS=(--block-size 128)
if [[ -n "${MUSE_KV_BYTES:-}" ]]; then
  PLUGINS+=",muse_kv_310p"
  KV_ARGS+=(--kv-cache-memory-bytes "$MUSE_KV_BYTES")
fi

SHM=${MUSE_SHM_LIB:-$ROOT/muse_glimmer/csrc/build/libcomm_muse.so}
if [[ "${SHM_HCCL_FUSED_TP4:-0}" == 1 ]] && ! grep -aqF 'SHM_HCCL_FUSED_TP4' "$SHM"; then
  echo "SHM_HCCL_FUSED_TP4 requires a rebuilt Muse communication library" >&2
  exit 1
fi
for file in \
  "$MODEL/quant_model_description.json" \
  "$ASSISTANT/model.safetensors" \
  "$SHM" \
  "$ROOT/muse_glimmer/csrc/build/libmuse_attention.so" \
  "$ROOT/muse_glimmer/csrc/build/libmuse_vector.so" \
  "$ROOT/muse_glimmer/csrc/build/libmuse_mm.so" \
  "$ROOT/muse_glimmer/csrc/libdflash2_muse_ascendc_310p.so"; do
  [[ -s "$file" ]] || { echo "Missing required artifact: $file" >&2; exit 1; }
done

GRAPH=$(printf '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[%d,%d,%d]}' "$WIDTH" "$((WIDTH*2))" "$((WIDTH*4))")
SPEC=$(printf '{"method":"dflash","model":"/models/dflash","num_speculative_tokens":%d,"draft_tensor_parallel_size":4}' "$((WIDTH-1))")

mkdir -p "$CACHE"

# Optional host IRQ check (non-fatal if no root)
if [[ -x "$ROOT/qwen38_v2/scripts/bind_310p_irq.sh" ]]; then
  bash "$ROOT/qwen38_v2/scripts/bind_310p_irq.sh" --check 2>/dev/null || true
fi

docker run -d --name "$NAME" --restart "${RESTART_POLICY:-unless-stopped}" --network host --shm-size=4g \
  --device /dev/davinci0 --device /dev/davinci2 --device /dev/davinci4 --device /dev/davinci6 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  -v "$MODEL:/models/muse:ro" \
  -v "$ROOT:/opt/muse:ro" \
  -v "$SHM:/opt/libcomm_muse.so:ro" \
  -v "$ASSISTANT:/models/dflash:ro" \
  -v "$CACHE:/root/.cache" \
  ${WAVE_ARGS[@]+"${WAVE_ARGS[@]}"} \
  -e DFLASH2_MODEL_DIR=/models/dflash \
  -e MUSE_DFLASH2_BLOCK_SIZE="$WIDTH" \
  -e DFLASH2_PROB_DRAFT=1 \
  -e DFLASH2_ACLGRAPH=1 \
  -e QWEN38_DFLASH2_ID_CAST=1 \
  -e QWEN38_DFLASH2_CTX_VIEWS=1 \
  -e QWEN38_DFLASH2_FLAT_RING=1 \
  -e QWEN38_DFLASH2_CTX_GRAPH=1 \
  -e MUSE_DFLASH2_PREFIX_HISTORY="$PREFIX" \
  -e MUSE_PREFIX_CACHE_310P="$PREFIX" \
  -e MUSE_PREFILL_MODE="$PREFILL_MODE" \
  -e MUSE_RMS_FAST="${MUSE_RMS_FAST:-0}" \
  -e MUSE_OVERLAP_SWA="${MUSE_OVERLAP_SWA:-0}" \
  -e MUSE_VIT_TP_MLP="${MUSE_VIT_TP_MLP:-0}" \
  -e MUSE_VIT_MAX_PATCHES_PER_CHUNK="${MUSE_VIT_MAX_PATCHES_PER_CHUNK:-4096}" \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e HF_HUB_OFFLINE=1 \
  -e MUSE_GLIMMER_310P_PATCHES=1 \
  -e "MUSE_GLIMMER_PLUGINS=$PLUGINS" \
  -e "MUSE_VECTOR_POLICY=${MUSE_VECTOR_POLICY:-norm}" \
  -e "SHM_HCCL_OMP_MIN_ELEMS=${SHM_HCCL_OMP_MIN_ELEMS:-16384}" \
  -e "SHM_HCCL_OMP_MAX_ELEMS=${SHM_HCCL_OMP_MAX_ELEMS:-65536}" \
  -e SHM_HCCL_LIB_PATH=/opt/libcomm_muse.so \
  -e SHM_HCCL_ASYNC_EAGER=0 \
  -e SHM_HCCL_FP16_REDUCE=0 \
  -e SHM_HCCL_PINNED_D2H=1 \
  -e SHM_HCCL_LARGE_OVERLAP=1 \
  -e SHM_HCCL_V8_PIPE=1 \
  -e SHM_HCCL_V8_MIN_ROWS=512 \
  -e SHM_HCCL_V8_TILES=16 \
  -e SHM_HCCL_V8_SLOTS=1 \
  -e SHM_HCCL_V8_LANE_GATHER=1 \
  -e SHM_HCCL_V11_LOCAL=1 \
  -e SHM_HCCL_FUSED_TP4="${SHM_HCCL_FUSED_TP4:-0}" \
  -e SHM_HCCL_V8_THREADS="${SHM_HCCL_V8_THREADS:-}" \
  -e OMP_DYNAMIC=FALSE \
  -e OMP_THREAD_LIMIT=10 \
  -e OMP_NUM_THREADS=1 \
  -e TASK_QUEUE_ENABLE=1 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-310p \
  bash -c 'export PYTHONPATH="/opt/muse/muse_glimmer/patches:/opt/muse:${PYTHONPATH:-}"; exec "$@"' -- \
  vllm serve /models/muse \
  --served-model-name Muse-Glimmer-1.5-30B meta-models/Muse-Glimmer-1.5-30B \
  --host "$HOST" --port "$PORT" \
  --tensor-parallel-size 4 --dtype float16 \
  --max-model-len "$MAX_LEN" --max-num-batched-tokens "$BATCH_TOKENS" \
  --max-num-seqs "$MAX_NUM_SEQS" --gpu-memory-utilization "$GPU_MEM" \
  --enable-prompt-tokens-details \
  --compilation-config "$GRAPH" \
  --no-async-scheduling "$CACHE_FLAG" \
  --override-generation-config '{"temperature":0.6,"top_p":0.95,"top_k":20}' \
  --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer \
  --quantization ascend --speculative-config "$SPEC" \
  "${VISION_ARGS[@]}" "${KV_ARGS[@]}"
