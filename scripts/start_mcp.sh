#!/data/data/com.termux/files/usr/bin/bash
# Launch Zara's MCP server (search/fetch/deep_research over Streamable HTTP).
# Must be bash (source needs it) and must source ~/.agent_env for ZARA_MCP_TOKEN.
# Single-instance via a tmux session so it survives the launching shell.
source "$HOME/.agent_env" 2>/dev/null
cd "$HOME/files" || exit 1

if [ -z "$ZARA_MCP_TOKEN" ]; then
  echo "❌ ZARA_MCP_TOKEN not set in ~/.agent_env — refusing to start."
  exit 1
fi

# Recreate the tmux session cleanly.
tmux kill-session -t zara-mcp 2>/dev/null
tmux new-session -d -s zara-mcp \
  "bash -c 'source ~/.agent_env && cd ~/files && python3 -u mcp_server.py > ~/mcp_server.log 2>&1'"
echo "✅ Zara MCP server started in tmux session 'zara-mcp' (port ${ZARA_MCP_PORT:-8765})"
