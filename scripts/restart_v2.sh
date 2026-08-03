#!/system/bin/sh
# Step 7 helper: restart v2 bot with rotated env, let the new
# idempotent _start_tunnel() clean up the 13+ leaked cloudflared
# processes by killing all of them and spawning exactly 1.
set -a
source ~/.agent_env
source ~/.new_secrets.env
set +a

# --- ensure the local ollama server is up (the bot's LLM proxy) ---
# ollama does not auto-start on the phone; if it's down every LLM call
# fails with ConnectionRefused. Bring it up synchronously BEFORE the bot
# so the first messages don't error.
if ! curl -s -m 5 http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
    echo "restart_v2: ollama not serving — starting it"
    nohup ollama serve >> ~/ollama.log 2>&1 &
    sleep 6   # let it bind 11434 before the bot's first call
fi
# --- launch the ollama watchdog (idempotent: exits if already running) ---
nohup sh ~/files/scripts/ollama_watchdog.sh >> ~/ollama_watchdog.log 2>&1 &

# --- ensure the sub-agent models are actually PULLED ---
# Silent killer (2026-06-13): the configured CODING_MODEL/REASONING_MODEL
# (kimi-k2.5:cloud) wasn't installed, so every coder/reasoner/recruiter
# run returned empty → "[partial] done 👍" with no real work, and the
# orchestrator (gemma) could delegate but the agents produced nothing.
# Pull any missing model up front so a config/install mismatch can't
# silently brick delegation again. Cloud tags are tiny manifests (~no
# RAM/disk), so this is cheap and idempotent.
ORCH_MODEL="${MODEL:-gemma4:31b-cloud}"
for m in "$ORCH_MODEL" "${CODING_MODEL:-kimi-k2.5:cloud}" "${REASONING_MODEL:-kimi-k2.5:cloud}"; do
    if ! ollama list 2>/dev/null | grep -q "$m"; then
        echo "restart_v2: model '$m' not pulled — pulling it"
        ollama pull "$m" >> ~/ollama.log 2>&1 || echo "restart_v2: WARN pull of '$m' failed"
    fi
done

cd ~/files
if [ -f "$HOME/.no_telegram" ]; then
    echo "restart_v2: ~/.no_telegram set — Telegram bot disabled (infra up)."
    exit 0
fi
# Hand off to the same launcher systemd uses (zara-telegram.service ->
# zara-run.sh). It sources BOTH .agent_env files and runs the venv
# interpreter. This line used to be `exec python3 -u main_v2.py`, which
# ran the SYSTEM python -- telethon is only installed in .venv, so every
# restart through this script died instantly with
# `ModuleNotFoundError: No module named telethon` (15 of them in
# ~/agent_v2.log). Keep the delegation: duplicating the launch command
# here is what let the two drift apart.
exec /usr/local/bin/zara-run.sh main_v2
