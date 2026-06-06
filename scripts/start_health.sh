#!/bin/bash
tmux kill-session -t zara-health 2>/dev/null
tmux new-session -d -s zara-health "bash -c 'source ~/.agent_env && python -u system_checkup.py'"
echo "✅ Zara Health Daemon started in tmux session 'zara-health'"
