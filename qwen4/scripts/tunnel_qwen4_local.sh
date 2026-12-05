#!/usr/bin/env bash
# Reusable auto-reconnecting local SSH tunnel to a Qwen4-35B-A3B 310P3 server.
#
# Usage:
#   bash qwen4/scripts/tunnel_qwen4_local.sh                # foreground (default 18004 -> ljsan4:8004)
#   bash qwen4/scripts/tunnel_qwen4_local.sh --install-agent # install & start macOS LaunchAgent
#   bash qwen4/scripts/tunnel_qwen4_local.sh --remove-agent  # unload & remove LaunchAgent
set -euo pipefail

LOCAL_PORT="${LOCAL_PORT:-18004}"
REMOTE_HOST="${REMOTE_HOST:-ljsan4}"
REMOTE_PORT="${REMOTE_PORT:-8004}"
AGENT_LABEL="com.pengchunyou.qwen4-tunnel"
PLIST_PATH="${HOME}/Library/LaunchAgents/${AGENT_LABEL}.plist"
SCRIPT_ABS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"

case "${1:-}" in
  --install-agent)
    mkdir -p "${HOME}/Library/LaunchAgents"
    cat > "${PLIST_PATH}" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>${AGENT_LABEL}</string>
  <key>ProgramArguments</key>
  <array>
    <string>/usr/bin/ssh</string>
    <string>-N</string>
    <string>-T</string>
    <string>-o</string>
    <string>ExitOnForwardFailure=yes</string>
    <string>-o</string>
    <string>ServerAliveInterval=20</string>
    <string>-o</string>
    <string>ServerAliveCountMax=3</string>
    <string>-L</string>
    <string>127.0.0.1:${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT}</string>
    <string>${REMOTE_HOST}</string>
  </array>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <true/>
  <key>ThrottleInterval</key>
  <integer>5</integer>
  <key>StandardOutPath</key>
  <string>/tmp/qwen4-tunnel.out.log</string>
  <key>StandardErrorPath</key>
  <string>/tmp/qwen4-tunnel.err.log</string>
</dict>
</plist>
EOF
    launchctl bootout "gui/$(id -u)/${AGENT_LABEL}" >/dev/null 2>&1 || true
    launchctl bootstrap "gui/$(id -u)" "${PLIST_PATH}"
    echo "Installed & started LaunchAgent ${AGENT_LABEL}: 127.0.0.1:${LOCAL_PORT} -> ${REMOTE_HOST}:${REMOTE_PORT}"
    exit 0
    ;;
  --remove-agent)
    launchctl bootout "gui/$(id -u)/${AGENT_LABEL}" >/dev/null 2>&1 || true
    rm -f "${PLIST_PATH}"
    echo "Removed LaunchAgent ${AGENT_LABEL}"
    exit 0
    ;;
esac

exec /usr/bin/ssh -N -T \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=20 \
  -o ServerAliveCountMax=3 \
  -L "127.0.0.1:${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT}" \
  "${REMOTE_HOST}"
