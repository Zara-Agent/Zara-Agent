#!/bin/bash
tmux kill-session -t zara-bot 2>/dev/null
tmux new-session -d -s zara-bot "bash -c 'source ~/.agent_env && python main_v2.py'"
