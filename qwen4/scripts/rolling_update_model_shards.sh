#!/usr/bin/env bash
# Reusable safe rolling model-shard updater (e.g. Qwen4 MTP W8A8 weight refreshes).
# Runs from a staging host that holds SRC_DIR locally, transfers shards to target
# nodes into a staging directory first (never corrupting live weights on interrupt),
# backs up original shards once, swaps atomically, restarts the serving container,
# and waits for /health + /v1/models.
set -euo pipefail

SRC_DIR=""
MODEL_DIR="/home/models/Qwen4-35B-A3B-w8a8"
BACKUP_TAG="mtp-bak"
NODES="local"
SSH_USER="hw"
SSH_PORT="9221"
CONTAINER="qwen4-35b-a3b-310p"
SERVE_PORT="8000"
HEALTH_TIMEOUT="480"
PARALLEL_NODES="0"
DRY_RUN="0"

usage() {
  cat <<'EOF'
Usage: rolling_update_model_shards.sh --src-dir DIR [options]

Options:
  --src-dir DIR          Directory containing replacement shard files (required)
  --model-dir DIR        Target model directory on each node (default: /home/models/Qwen4-35B-A3B-w8a8)
  --backup-tag TAG       Backup suffix -> <model-dir>.<TAG> (default: mtp-bak)
  --nodes LIST           Comma-separated node hosts or 'local' (default: local)
  --ssh-user USER        SSH user for remote nodes (default: hw)
  --ssh-port PORT        SSH port for remote nodes (default: 9221)
  --container NAME       Docker container name to restart (default: qwen4-35b-a3b-310p)
  --port PORT            Serving HTTP port for /health check (default: 8000)
  --health-timeout SEC   Max seconds to wait for /health=200 (default: 480)
  --parallel             Update listed nodes in parallel instead of sequentially
  --dry-run              Print actions without modifying any node
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --src-dir) SRC_DIR="$2"; shift 2 ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --backup-tag) BACKUP_TAG="$2"; shift 2 ;;
    --nodes) NODES="$2"; shift 2 ;;
    --ssh-user) SSH_USER="$2"; shift 2 ;;
    --ssh-port) SSH_PORT="$2"; shift 2 ;;
    --container) CONTAINER="$2"; shift 2 ;;
    --port) SERVE_PORT="$2"; shift 2 ;;
    --health-timeout) HEALTH_TIMEOUT="$2"; shift 2 ;;
    --parallel) PARALLEL_NODES="1"; shift ;;
    --dry-run) DRY_RUN="1"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -z "${SRC_DIR}" || ! -d "${SRC_DIR}" ]]; then
  echo "ERROR: --src-dir must point to an existing directory (got '${SRC_DIR}')" >&2
  exit 2
fi

mapfile -t SHARDS < <(find "${SRC_DIR}" -maxdepth 1 -type f -name '*.safetensors' -printf '%f\n' | sort)
if [[ ${#SHARDS[@]} -eq 0 ]]; then
  echo "ERROR: no .safetensors files found in ${SRC_DIR}" >&2
  exit 2
fi

TOTAL_BYTES=0
declare -A EXPECTED_SIZES
for f in "${SHARDS[@]}"; do
  sz=$(stat -c '%s' "${SRC_DIR}/${f}")
  if [[ "${sz}" -le 0 ]]; then
    echo "ERROR: empty shard ${SRC_DIR}/${f}" >&2
    exit 2
  fi
  EXPECTED_SIZES["$f"]="${sz}"
  TOTAL_BYTES=$((TOTAL_BYTES + sz))
done
NEED_KB=$(( (TOTAL_BYTES * 5 / 2) / 1024 ))

echo "[plan] src=${SRC_DIR} shards=(${SHARDS[*]}) total=$((TOTAL_BYTES / 1024 / 1024)) MiB"
echo "[plan] model_dir=${MODEL_DIR} backup=${MODEL_DIR}.${BACKUP_TAG} container=${CONTAINER} nodes=${NODES} parallel=${PARALLEL_NODES}"

update_one_node() {
  local node="$1"
  local tag="[${node}]"
  local stage_dir="${MODEL_DIR}.staging-${BACKUP_TAG}"
  local backup_dir="${MODEL_DIR}.${BACKUP_TAG}"

  run_on_node() {
    if [[ "${node}" == "local" ]]; then
      bash --norc --noprofile -euo pipefail -c "$1"
    else
      ssh -o ConnectTimeout=10 -o BatchMode=yes -p "${SSH_PORT}" "${SSH_USER}@${node}" "bash --norc --noprofile -euo pipefail -c $(printf '%q' "$1")"
    fi
  }

  echo "${tag} Checking disk space and model_dir..."
  local avail_kb
  avail_kb=$(run_on_node "test -d '${MODEL_DIR}' && df -Pk '${MODEL_DIR}' | awk 'NR==2{print \$4}'")
  if [[ "${avail_kb}" -lt "${NEED_KB}" ]]; then
    echo "${tag} ERROR: insufficient space (${avail_kb} KiB < required ${NEED_KB} KiB)" >&2
    return 1
  fi
  echo "${tag} Disk OK ($((avail_kb / 1024 / 1024)) GiB free)."

  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "${tag} [dry-run] Would stage ${#SHARDS[@]} shards -> ${stage_dir}, backup -> ${backup_dir}, swap, restart ${CONTAINER}, wait /health."
    return 0
  fi

  echo "${tag} Staging ${#SHARDS[@]} shards to ${stage_dir}..."
  run_on_node "mkdir -p '${stage_dir}'"
  if [[ "${node}" == "local" ]]; then
    for f in "${SHARDS[@]}"; do
      cp -f "${SRC_DIR}/${f}" "${stage_dir}/${f}"
    done
  else
    local src_paths=()
    for f in "${SHARDS[@]}"; do
      src_paths+=("${SRC_DIR}/${f}")
    done
    scp -o ConnectTimeout=10 -o BatchMode=yes -P "${SSH_PORT}" "${src_paths[@]}" "${SSH_USER}@${node}:${stage_dir}/"
  fi

  echo "${tag} Verifying staged shard sizes..."
  for f in "${SHARDS[@]}"; do
    local got_sz
    got_sz=$(run_on_node "stat -c '%s' '${stage_dir}/${f}'")
    if [[ "${got_sz}" != "${EXPECTED_SIZES[$f]}" ]]; then
      echo "${tag} ERROR: size mismatch for ${f}: got ${got_sz}, expected ${EXPECTED_SIZES[$f]}" >&2
      return 1
    fi
  done

  echo "${tag} Backing up original shards (if not already backed up) and swapping..."
  local shard_list=""
  for f in "${SHARDS[@]}"; do
    shard_list+=" $(printf '%q' "$f")"
  done
  run_on_node "
    mkdir -p '${backup_dir}'
    for f in ${shard_list}; do
      if [[ -f '${MODEL_DIR}/'\"\$f\" && ! -f '${backup_dir}/'\"\$f\" ]]; then
        mv '${MODEL_DIR}/'\"\$f\" '${backup_dir}/'\"\$f\"
      fi
      mv -f '${stage_dir}/'\"\$f\" '${MODEL_DIR}/'\"\$f\"
    done
    rmdir '${stage_dir}' 2>/dev/null || true
  "

  echo "${tag} Restarting container ${CONTAINER}..."
  run_on_node "docker restart '${CONTAINER}' >/dev/null"

  echo "${tag} Waiting up to ${HEALTH_TIMEOUT}s for http://127.0.0.1:${SERVE_PORT}/health ..."
  local elapsed=0
  while (( elapsed < HEALTH_TIMEOUT )); do
    if run_on_node "curl -sf --max-time 3 'http://127.0.0.1:${SERVE_PORT}/health' >/dev/null"; then
      echo "${tag} HEALTHY after ${elapsed}s!"
      run_on_node "curl -sf --max-time 3 'http://127.0.0.1:${SERVE_PORT}/v1/models' | head -c 200; echo ''"
      return 0
    fi
    sleep 5
    elapsed=$((elapsed + 5))
    if (( elapsed % 30 == 0 )); then
      echo "${tag} Still waiting (${elapsed}s)..."
    fi
  done

  echo "${tag} ERROR: timed out waiting for /health after ${HEALTH_TIMEOUT}s" >&2
  run_on_node "docker logs --tail 30 '${CONTAINER}' 2>&1 || true"
  return 1
}

IFS=',' read -r -a NODE_ARR <<< "${NODES}"
if [[ "${PARALLEL_NODES}" == "1" ]]; then
  pids=()
  for n in "${NODE_ARR[@]}"; do
    update_one_node "$n" &
    pids+=("$!")
  done
  rc=0
  for p in "${pids[@]}"; do
    if ! wait "$p"; then
      rc=1
    fi
  done
  exit "${rc}"
else
  for n in "${NODE_ARR[@]}"; do
    update_one_node "$n"
  done
fi
