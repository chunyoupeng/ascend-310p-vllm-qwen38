#!/usr/bin/env bash
# Parallel LAN rsync distributor for quantized Muse Glimmer 1.5 30B & DFlash-2 Assistant.
# Runs FROM ljsan4 (or via SSH orchestrator) to ljsan2 (192.168.1.14) and ljsan1 (192.168.1.13).
# NEVER touches ljsan3 (production Qwen3.8-27B)!
set -euo pipefail

MODELS=(
  "Muse-Glimmer-1.5-30B-w8a8-310p"
  "Muse-Glimmer-1.5-30B-assistant-w8a8-310p"
)
# Also sync BF16 assistant by default so DFlash-2 can ablate FP16/MLP/Selective modes
if [[ "${SYNC_BF16_ASSISTANT:-1}" == "1" ]]; then
  MODELS+=("Muse-Glimmer-1.5-30B-assistant")
fi

SRC_ROOT="${SRC_ROOT:-/home/models}"
DST_ROOT="${DST_ROOT:-/home/models}"
SSH_PORT="${SSH_PORT:-9221}"
TARGETS=("${@:-192.168.1.14 192.168.1.13}")
# Split single string argument if default fallback was used
if [[ ${#TARGETS[@]} -eq 1 && "${TARGETS[0]}" == *" "* ]]; then
  read -r -a TARGETS <<< "${TARGETS[0]}"
fi

# Validate every target before starting any background jobs. Use only the two
# designated experiment IPs (no aliases, user@host strings, or SSH options).
if [[ ! "$SSH_PORT" =~ ^[1-9][0-9]{0,4}$ ]] || (( SSH_PORT > 65535 )) ||
   [[ ! "$DST_ROOT" =~ ^/[a-zA-Z0-9/_-]+$ ]]; then
  echo "ERROR: Invalid SSH port or remote model directory" >&2
  exit 1
fi
for host in "${TARGETS[@]}"; do
  case "$host" in
    192.168.1.13|192.168.1.14) ;;
    *) echo "ERROR: Not a designated experiment node: ${host}" >&2; exit 1 ;;
  esac
done
for m in "${MODELS[@]}"; do
  if [[ ! -s "$SRC_ROOT/$m/config.json" ]] || ! compgen -G "$SRC_ROOT/$m/*.safetensors" >/dev/null; then
    echo "ERROR: Source model missing or empty: $SRC_ROOT/$m" >&2
    exit 1
  fi
done

echo "[distribute] Models: ${MODELS[*]}"
echo "[distribute] Targets: ${TARGETS[*]}"

pids=()
for host in "${TARGETS[@]}"; do
  (
    t0=$(date +%s)
    for m in "${MODELS[@]}"; do
      echo "[${host}] Syncing ${m}..."
      rsync -a --info=progress2 --partial \
        -e "ssh -p ${SSH_PORT} -o StrictHostKeyChecking=accept-new -T -c aes128-gcm@openssh.com -o Compression=no" \
        "${SRC_ROOT}/${m}/" "${host}:${DST_ROOT}/${m}/"
    done
    t1=$(date +%s)
    echo "[${host}] ALL_SYNCED in $((t1 - t0))s"
  ) &
  pids+=($!)
done

fail=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    fail=1
  fi
done
if [[ "${fail}" != "0" ]]; then
  echo "[distribute] ERROR: One or more target syncs failed!" >&2
  exit 1
fi

echo "[distribute] Verifying file counts and total bytes across targets..."
for m in "${MODELS[@]}"; do
  src_info=$(find "${SRC_ROOT}/${m}" -type f -printf "%s\n" | awk '{c+=1; s+=$1} END{printf "%d %.0f\n", c, s}')
  echo "  [src]  ${m}: ${src_info} (files bytes)"
  for host in "${TARGETS[@]}"; do
    dst_info=$(ssh -p "${SSH_PORT}" -o StrictHostKeyChecking=accept-new "${host}" \
      "find '${DST_ROOT}/${m}' -type f -printf '%s\n' | awk '{c+=1; s+=\$1} END{printf \"%d %.0f\\n\", c, s}'")
    echo "  [${host}] ${m}: ${dst_info} (files bytes)"
    if [[ "${src_info}" != "${dst_info}" ]]; then
      echo "ERROR: Mismatch for ${m} on ${host}: src=(${src_info}) != dst=(${dst_info})" >&2
      exit 1
    fi
  done
done

echo "[distribute] VERIFIED_OK (file counts and aggregate sizes only)"
