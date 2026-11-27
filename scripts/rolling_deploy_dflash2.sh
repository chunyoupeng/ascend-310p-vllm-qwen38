#!/usr/bin/env bash
# Zero-downtime rolling deployer for Qwen3.8-27B + DFlash2 + SHMv4 across Ascend 310P cluster nodes.
#
# Usage:
#   bash scripts/rolling_deploy_dflash2.sh [--donor ljsan2] [--donor-ip 192.168.1.14] [--router-host ljsan1] [--skip-smoke] <node1> [node2 ...]
#
# Example:
#   bash scripts/rolling_deploy_dflash2.sh ljsan3 ljsan4 ljsan1
set -euo pipefail

DONOR_HOST="ljsan2"
DONOR_IP="192.168.1.14"
DONOR_PORT="18765"
ROUTER_HOST="ljsan1"
PORT="8000"
SKIP_SMOKE="0"
DFLASH_DIR="/home/models/Qwen3.8-27B-DFlash2"
NODES=()

while [ $# -gt 0 ]; do
  case "$1" in
    --donor) DONOR_HOST="$2"; shift 2 ;;
    --donor-ip) DONOR_IP="$2"; shift 2 ;;
    --donor-port) DONOR_PORT="$2"; shift 2 ;;
    --router-host) ROUTER_HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --skip-smoke) SKIP_SMOKE="1"; shift ;;
    -h|--help)
      echo "Usage: $0 [--donor ljsan2] [--donor-ip 192.168.1.14] [--router-host ljsan1] [--port 8000] [--skip-smoke] <node1> [node2 ...]"
      exit 0
      ;;
    *) NODES+=("$1"); shift ;;
  esac
done

if [ "${#NODES[@]}" -eq 0 ]; then
  echo "ERROR: Specify at least one target SSH host (e.g., ljsan3 ljsan4 ljsan1)." >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEPLOY_NODE="${SCRIPT_DIR}/deploy_dflash2_node.sh"
HTTP_SSH_PID=""

cleanup_http() {
  if [ -n "${HTTP_SSH_PID}" ]; then
    kill "${HTTP_SSH_PID}" 2>/dev/null || true
    HTTP_SSH_PID=""
  fi
  ssh -o ConnectTimeout=5 "${DONOR_HOST}" "pkill -f '[h]ttp.server ${DONOR_PORT}' 2>/dev/null || true" >/dev/null 2>&1 || true
}
trap cleanup_http EXIT

echo "=== [STAGE 1/3] LAN weight sync (${DFLASH_DIR}) from ${DONOR_HOST} (${DONOR_IP}) ==="
MANIFEST="$(ssh "${DONOR_HOST}" "cd '${DFLASH_DIR}' && sha256sum config.json README.md model.safetensors")"
echo "Donor manifest:"
echo "${MANIFEST}"

NEED_WEIGHTS=()
for h in "${NODES[@]}"; do
  if printf '%s\n' "${MANIFEST}" | ssh "${h}" "cd '${DFLASH_DIR}' 2>/dev/null && sha256sum -c --status" 2>/dev/null; then
    echo "  ${h}: DFlash2 weights already present & verified."
  else
    echo "  ${h}: needs DFlash2 weights sync."
    NEED_WEIGHTS+=("${h}")
  fi
done

if [ "${#NEED_WEIGHTS[@]}" -gt 0 ]; then
  echo "Starting temporary read-only HTTP server on ${DONOR_HOST} (${DONOR_IP}:${DONOR_PORT}) ..."
  ssh "${DONOR_HOST}" "pkill -f '[h]ttp.server ${DONOR_PORT}' 2>/dev/null || true"
  ssh -n "${DONOR_HOST}" "exec python3 -m http.server '${DONOR_PORT}' --bind '${DONOR_IP}' --directory '${DFLASH_DIR}'" >/tmp/dflash2_lan_http_local.log 2>&1 &
  HTTP_SSH_PID="$!"

  READY_HTTP=0
  for _ in $(seq 1 15); do
    if ssh "${DONOR_HOST}" "curl -sf --max-time 2 http://${DONOR_IP}:${DONOR_PORT}/config.json >/dev/null 2>&1"; then
      READY_HTTP=1
      break
    fi
    sleep 1
  done
  if [ "${READY_HTTP}" -ne 1 ]; then
    echo "ERROR: Temporary HTTP server on ${DONOR_HOST} (${DONOR_IP}:${DONOR_PORT}) did not become ready." >&2
    cat /tmp/dflash2_lan_http_local.log >&2 || true
    exit 1
  fi

  PIDS=()
  for h in "${NEED_WEIGHTS[@]}"; do
    (
      echo "  [${h}] Downloading DFlash2 weights over LAN from http://${DONOR_IP}:${DONOR_PORT}/ ..."
      ssh "${h}" "
        set -euo pipefail
        mkdir -p '${DFLASH_DIR}'
        for f in config.json README.md model.safetensors; do
          curl -fsSL --retry 2 -o '${DFLASH_DIR}/'\"\${f}.tmp\" \"http://${DONOR_IP}:${DONOR_PORT}/\${f}\"
          mv '${DFLASH_DIR}/'\"\${f}.tmp\" '${DFLASH_DIR}/'\"\${f}\"
        done
      "
      printf '%s\n' "${MANIFEST}" | ssh "${h}" "cd '${DFLASH_DIR}' && sha256sum -c -"
      echo "  [${h}] Weight sync & SHA256 verified."
    ) &
    PIDS+=("$!")
  done

  FAIL=0
  for p in "${PIDS[@]}"; do
    wait "${p}" || FAIL=1
  done
  cleanup_http
  if [ "${FAIL}" -ne 0 ]; then
    echo "ERROR: Weight sync failed on one or more nodes." >&2
    exit 1
  fi
fi

echo "=== [STAGE 2/3] Pre-syncing patches & building libshm_hccl_v4.so (--no-launch) ==="
PIDS=()
for h in "${NODES[@]}"; do
  (
    echo "  [${h}] Syncing patches & compiling SHMv4 ..."
    bash "${DEPLOY_NODE}" "${h}" --port "${PORT}" --no-launch
  ) &
  PIDS+=("$!")
done
FAIL=0
for p in "${PIDS[@]}"; do
  wait "${p}" || FAIL=1
done
if [ "${FAIL}" -ne 0 ]; then
  echo "ERROR: Patch sync / SHMv4 compile failed." >&2
  exit 1
fi

echo "=== [STAGE 3/3] Rolling restart one node at a time (${NODES[*]}) ==="
for h in "${NODES[@]}"; do
  echo ""
  echo ">>> Rolling node: ${h} <<<"

  # Wait briefly for in-flight requests on target node to drain (max 45s) while ensuring >=2 other healthy nodes
  for attempt in $(seq 1 15); do
    STATUS_JSON="$(ssh "${ROUTER_HOST}" 'curl -sf http://127.0.0.1:8080/router/status')"
    CHECK_OUT="$(python3 -c '
import json, sys
d = json.loads(sys.argv[1])
target = sys.argv[2]
others_healthy = sum(1 for b in d["backends"] if b["name"] != target and b["healthy"])
me = next((b for b in d["backends"] if b["name"] == target), None)
act = me["active_requests"] if me else 0
hn = d["healthy_nodes"]
tn = d["total_nodes"]
print(f"{others_healthy} {act} {hn}/{tn}")
' "${STATUS_JSON}" "${h}")"
    read -r OTHERS_HEALTHY MY_ACTIVE HEALTHY_RATIO <<< "${CHECK_OUT}"
    if [ "${OTHERS_HEALTHY}" -lt 2 ]; then
      echo "ERROR: Only ${OTHERS_HEALTHY} other healthy nodes (cluster ${HEALTHY_RATIO}); aborting rolling deploy before touching ${h}." >&2
      exit 1
    fi
    if [ "${MY_ACTIVE}" -eq 0 ] || [ "${attempt}" -eq 15 ]; then
      echo "  Router check OK (cluster=${HEALTHY_RATIO}, others_healthy=${OTHERS_HEALTHY}, ${h}.active=${MY_ACTIVE})."
      break
    fi
    echo "  Waiting for ${h} active_requests=${MY_ACTIVE} to drain (${attempt}/15) ..."
    sleep 3
  done

  echo "  Launching DFlash2 container on ${h}:${PORT} ..."
  CONTAINER_NAME="$([ "${PORT}" = "8000" ] && echo qwen38-27b-async || echo qwen38-27b-exp)"
  ssh "${h}" "PORT=${PORT} CONTAINER_NAME=${CONTAINER_NAME} PROF_DECODE=0 bash /home/models/s1_gdn_w8a8_dflash2.sh"

  echo "  Waiting for ${h}:${PORT}/health (single SSH poll loop) ..."
  ssh "${h}" "
    sleep 15
    for i in \$(seq 1 150); do
      if curl -sf http://127.0.0.1:${PORT}/health >/dev/null 2>&1; then
        echo \"  [${h}] READY at iter \${i}.\"
        exit 0
      fi
      st=\$(docker inspect -f '{{.State.Running}}' '${CONTAINER_NAME}' 2>/dev/null || echo false)
      if [ \"\$st\" != 'true' ]; then
        echo \"ERROR: ${h} container exited at iter \${i}:\" >&2
        docker logs --tail 80 '${CONTAINER_NAME}' 2>&1 >&2
        exit 1
      fi
      if docker logs --tail 30 '${CONTAINER_NAME}' 2>&1 | grep -q 'EngineCore failed to start'; then
        echo \"ERROR: ${h} EngineCore failed to start at iter \${i}:\" >&2
        docker logs --tail 80 '${CONTAINER_NAME}' 2>&1 >&2
        exit 1
      fi
      sleep 4
    done
    echo 'ERROR: Timed out waiting for /health.' >&2
    exit 2
  "

  echo "  [${h}] Startup & NPU memory summary:"
  ssh "${h}" "
    docker logs '${CONTAINER_NAME}' 2>&1 | grep -E 'DFlash2-310P|layernorm_310p|Available KV cache|KV cache size|Captured ACLGraphs' | tail -n 16
    npu-smi info | grep -E '310P3|/' | head -n 12
  "

  if [ "${SKIP_SMOKE}" = "0" ]; then
    echo "  [${h}] Running T=1.0 smoke benchmark ..."
    ssh "${h}" "python3 /home/models/bench_suite.py '${PORT}' 'dflash2_roll_${h}' --temps 1.0"
  fi

  echo "  [${h}] Checking sampler path, errors, and co-located services ..."
  ssh "${h}" "
    docker logs '${CONTAINER_NAME}' 2>&1 | grep -E 'sampler_310p_v3|WARNING.*DFlash2|ERROR|Traceback' | tail -n 20 || true
    if systemctl is-enabled --quiet car-counter.service 2>/dev/null; then
      if ! systemctl is-active --quiet car-counter.service; then
        sudo -n systemctl start car-counter.service 2>/dev/null || systemctl start car-counter.service
        sleep 2
      fi
      echo 'car-counter.service status:' \$(systemctl is-active car-counter.service)
    fi
  "

  echo "  Waiting for router (${ROUTER_HOST}) to mark ${h} healthy ..."
  ROUTED_OK=0
  for rtry in $(seq 1 20); do
    STATUS_JSON="$(ssh "${ROUTER_HOST}" 'curl -sf http://127.0.0.1:8080/router/status')"
    IS_OK="$(python3 -c '
import json, sys
d = json.loads(sys.argv[1])
me = next((b for b in d["backends"] if b["name"] == sys.argv[2]), None)
print("YES" if (me and me["healthy"]) else "NO")
' "${STATUS_JSON}" "${h}")"
    if [ "${IS_OK}" = "YES" ]; then
      echo "  Router confirmed ${h} healthy: ${STATUS_JSON}"
      ROUTED_OK=1
      break
    fi
    sleep 2
  done
  if [ "${ROUTED_OK}" -ne 1 ]; then
    echo "ERROR: Router did not mark ${h} healthy within timeout." >&2
    exit 1
  fi
done

echo ""
echo "=== ALL NODES ROLLED OUT SUCCESSFULLY ==="
ssh "${ROUTER_HOST}" 'curl -sf http://127.0.0.1:8080/router/status'
echo ""
