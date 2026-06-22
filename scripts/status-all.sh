#!/system/bin/sh
# status-all.sh — one-glance health of the whole Zara stack.
p() { pid=$(pgrep -f "$2" | grep -v $$ | head -1); [ -n "$pid" ] && echo "$1: UP ($pid)" || echo "$1: DOWN"; }
p "bot     " "python3 -u main_v2"
p "ollama  " "ollama serve"
p "watchdog" "ollama_watchdog"
p "tunnel  " "cloudflared tunnel"
p "pwa     " "zara_server"
echo "telethon connects in log: $(grep -c 'Telethon connected' "$HOME/agent_v2.log" 2>/dev/null)"
