#!/bin/bash
# start_discord.sh — launch the multi-bot Discord adapter (Zara + agents),
# detached, env sourced. One process, all bots. Logs to ~/discord_bot.log.
cd "$HOME/files" || exit 1
pkill -f "[d]iscord_bot.py" 2>/dev/null
sleep 1
setsid nohup bash -c 'cd ~/files && set -a && source ~/.agent_env && source ~/.new_secrets.env 2>/dev/null && set +a && exec python3 -u discord_bot.py' > "$HOME/discord_bot.log" 2>&1 < /dev/null &
echo "✅ discord_bot launched -> ~/discord_bot.log"
