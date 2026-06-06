#!/system/bin/sh
# Step 7 helper: restart v2 bot with rotated env, let the new
# idempotent _start_tunnel() clean up the 13+ leaked cloudflared
# processes by killing all of them and spawning exactly 1.
set -a
source ~/.agent_env
source ~/.new_secrets.env
set +a
cd ~/files
exec python3 -u main_v2.py
