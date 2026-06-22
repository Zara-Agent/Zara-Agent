#!/system/bin/sh
# start-all.sh — bring up the WHOLE Zara stack in one shot:
#   ollama + watchdog + bot (which itself starts the cloudflared tunnel
#   and the webhook server) + the PWA dashboard.
#
# Run from anywhere:  bash ~/files/scripts/start-all.sh
#
# restart_v2.sh handles ollama, the watchdog, the bot, the tunnel and the
# webhook. This wrapper also launches the PWA (zara_server.py) alongside
# it. Both go to their own logs so a crash in one doesn't hide the other.

cd "$HOME" || exit 1

# clear any stale watchdog pid so the fresh (wakelock-free) watchdog runs
pkill -f ollama_watchdog 2>/dev/null
rm -f "$HOME/.agent_data/ollama_watchdog.pid"

# bot + ollama + watchdog + tunnel + webhook
nohup bash files/scripts/restart_v2.sh > "$HOME/agent_v2.log" 2>&1 &

# PWA dashboard / web-push server
nohup bash -c 'cd ~/files && set -a && source ~/.agent_env && source ~/.new_secrets.env && set +a && exec python3 -u zara_server.py' > "$HOME/zara_server.log" 2>&1 &

# MCP server (Claude + ChatGPT research connector, tunnel path /mcp -> :8765).
# Self-skips if ZARA_MCP_TOKEN isn't set. Runs in its own tmux session.
bash files/scripts/start_mcp.sh > "$HOME/mcp_start.log" 2>&1 &

# Discord multi-bot adapter (Zara + agents). Self-skips if no DISCORD_TOKEN_*.
bash files/scripts/start_discord.sh > "$HOME/discord_start.log" 2>&1 &
nohup bash -c "cd ~/files && set -a && source ~/.agent_env && source ~/.new_secrets.env 2>/dev/null && set +a && exec python3 -u tts_server.py" > "$HOME/tts_server.log" 2>&1 &

echo "ALL_LAUNCHED — bot+ollama+watchdog+tunnel+webhook via restart_v2, PWA via zara_server, MCP via start_mcp, Discord via start_discord"
echo "check:  bash files/scripts/status-all.sh   (or pgrep -af main_v2 / zara_server)"
