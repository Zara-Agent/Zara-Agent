#!/bin/bash
tmux kill-session -t zara-server 2>/dev/null
tmux new-session -d -s zara-server "bash -c 'source ~/.agent_env && python zara_server.py > zara_server_error.log 2>&1'"
echo "✅ Zara PWA Dashboard started in tmux session 'zara-server'"
