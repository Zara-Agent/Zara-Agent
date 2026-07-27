#!/bin/bash
# start-all-pi.sh — Pi-native launcher for the Zara stack.
# Replaces scripts/start-all.sh (Termux) for the Raspberry Pi.
#
# Differences from the phone launcher:
#   - HOME=/opt/zara-data  (so ~/files, ~/.agent_env, ~/.new_secrets.env resolve)
#   - uses the venv python  ($HOME/files/.venv/bin/python) not system python3
#   - does NOT start ollama        (systemd manages ollama on :11434)
#   - does NOT start cloudflared   (systemd manages the zara tunnel)
#   - main_v2 runs with a PATH that excludes /usr/local/bin so its
#     _start_tunnel() cannot pkill the systemd cloudflared; the systemd
#     tunnel already fronts example.com->:8090 and example.com->:8080
#   - does NOT run the Termux wakelock watchdog
#
# Each process gets its own tmux session + log. Idempotent: kills stale
# sessions first.

set -u
export HOME=/opt/zara-data
FILES="$HOME/files"
PY="$FILES/.venv/bin/python"
LOG="$HOME"

# --- env ---
set -a
source "$HOME/.agent_env"
source "$HOME/.new_secrets.env" 2>/dev/null || true
set +a

cd "$FILES" || { echo "!! $FILES not found"; exit 1; }

# --- ensure the cloud brain models are pulled (idempotent; cloud tags are tiny) ---
for m in "${OLLAMA_MODEL:-gemma4:31b-cloud}" "${CODING_MODEL:-kimi-k2.5:cloud}" "${REASONING_MODEL:-kimi-k2.5:cloud}"; do
  if ! ollama list 2>/dev/null | grep -q "$m"; then
    echo "pulling model $m ..."; ollama pull "$m" >/dev/null 2>&1 || echo "WARN: pull $m failed"
  fi
done

# PATH that excludes /usr/local/bin (where cloudflared lives) for main_v2 only,
# so _start_tunnel() no-ops and the systemd tunnel keeps ownership.
NO_TUNNEL_PATH="/usr/bin:/bin:/usr/sbin:/sbin:$FILES/.venv/bin"

start_session () {  # name  cwd  py  script  env-extra...
  local name="$1" cwd="$2" py="$3" script="$4"; shift 4
  tmux kill-session -t "$name" 2>/dev/null || true
  tmux new-session -d -s "$name" \
    "cd '$cwd' && $py -u '$script' > '$LOG/${name}.log' 2>&1" \
    \; setw -t "$name" remain-on-exit on
  echo "  started $name -> $LOG/${name}.log (remain-on-exit on)"
}

echo "=== Zara stack (Pi) launching ==="

# 1. PWA dashboard / web-push  (example.com -> :8090)
start_session zara_server "$FILES" "$PY" "$FILES/zara_server.py"

# 2. TTS voice server (LAN :8078)
start_session tts_server "$FILES" "$PY" "$FILES/tts_server.py"

# 3. MCP server (tunnel /mcp -> :8765); self-skips if no ZARA_MCP_TOKEN
if [ -n "${ZARA_MCP_TOKEN:-}" ]; then
  start_session mcp_server "$FILES" "$PY" "$FILES/mcp_server.py"
else
  echo "  skip mcp_server (no ZARA_MCP_TOKEN)"
fi

# 4. Discord multi-bot (Zara/Rhea/Zoya/Nova/Myra/Sia)
start_session discord_bot "$FILES" "$PY" "$FILES/discord_bot.py"

# 5. Telegram agent (main_v2) — PATH excludes cloudflared so it won't touch the tunnel
tmux kill-session -t main_v2 2>/dev/null || true
tmux new-session -d -s main_v2 \
  "cd '$FILES' && PATH='$NO_TUNNEL_PATH' $PY -u '$FILES/main_v2.py' > '$LOG/main_v2.log' 2>&1"
echo "  started main_v2 (no-tunnel PATH) -> $LOG/main_v2.log"

echo
echo "ALL_LAUNCHED. Check:  tmux ls   |   bash $FILES/scripts/status-all.sh"
echo "Logs: $LOG/{zara_server,tts_server,mcp_server,discord_bot,main_v2}.log"
