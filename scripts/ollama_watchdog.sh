#!/system/bin/sh
# stack watchdog — keep the WHOLE Zara stack alive on the phone.
#
# Originally this only kept ollama up. It now also:
#   - re-holds the Termux wakelock every tick (Android's phantom-process
#     killer reaps Termux's group on deep sleep — the recurring "bot dead
#     in the morning" cause; the lock is re-acquired so a fresh sleep is
#     held off even after a prior reap relaxed it);
#   - relaunches the bot (main_v2) if it has died — restart_v2.sh's
#     SingleInstance uses fcntl, which the OS releases when the process
#     dies, so a dead bot's lock is free and the relaunch just works;
#   - leaves the "tell Owner I recovered" decision to the bot itself,
#     which compares its heartbeat-file age on startup (no flag race with
#     manual restarts);
#   - restarts Termux's sshd (port 8022) if it's gone, so remote deploy/
#     debug survives a deep-sleep reap (sshd doesn't auto-start with the bot).
#
# Runs INDEPENDENT of the bot (its own loop), so it keeps things up even
# if main_v2 crashes. Single-instance via a pidfile so bot restarts don't
# stack watchdogs.

LOCK="$HOME/.agent_data/ollama_watchdog.pid"
mkdir -p "$HOME/.agent_data"

# Already running? (pidfile points at a live process) → bail.
if [ -f "$LOCK" ] && kill -0 "$(cat "$LOCK" 2>/dev/null)" 2>/dev/null; then
    exit 0
fi
echo $$ > "$LOCK"

log() { echo "$(date -Iseconds) $1" >> "$HOME/ollama_watchdog.log"; }

# Wakelock up front, WITH logging. It's held by the process-independent
# Termux:API service (survives a watchdog death) — but ONLY if the termux-api
# pkg + the Termux:API APP are installed AND battery-optimisation is off for
# Termux. The old silent `termux-wake-lock 2>/dev/null` hid the case where it
# never actually held (missing app / killed by battery opt) → deep sleep
# reaped the whole stack anyway (the overnight death). Make it visible.
if command -v termux-wake-lock >/dev/null 2>&1; then
    if termux-wake-lock; then log "wakelock acquired"; else log "wakelock acquire FAILED"; fi
else
    log "termux-wake-lock MISSING — install 'termux-api' pkg + the Termux:API app"
fi

while true; do
    # 0. re-hold the wakelock every tick (re-acquired if it ever lapsed). Logs
    #    on failure so a silently-not-held lock is diagnosable, not invisible.
    termux-wake-lock 2>/dev/null || log "wakelock re-acquire failed"

    # 1. ollama — every LLM call goes through :11434; relaunch if down.
    if ! curl -s -m 5 http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
        log "ollama down — restarting serve"
        nohup ollama serve >> "$HOME/ollama.log" 2>&1 &
        sleep 8   # let it bind 11434 before the next probe
    fi

    # 2. the bot — relaunch if the main_v2 process is gone.
    if [ ! -f "$HOME/.no_telegram" ] && ! pgrep -f "[p]ython3 -u main_v2" >/dev/null 2>&1; then
        log "bot DOWN — relaunching via restart_v2.sh"
        ( cd "$HOME" && nohup bash files/scripts/restart_v2.sh >> "$HOME/agent_v2.log" 2>&1 & )
        sleep 18  # let it boot before re-checking (SingleInstance stops dupes)
    fi

    # 3. sshd — Termux's ssh daemon (port 8022) for remote deploy/debug. It
    #    does NOT auto-start with the bot, so a deep-sleep reap takes it out
    #    and we lose all remote access (the "can't reach the phone" cause).
    #    `pgrep -x sshd` matches ONLY the listening daemon, not the transient
    #    per-connection sshd children, so this won't thrash while connected.
    if ! pgrep -x sshd >/dev/null 2>&1; then
        log "sshd down — starting"
        sshd 2>>"$HOME/ollama_watchdog.log"
    fi

    # 4. Discord multi-bot adapter (Zara + agents). Relaunch if down — but
    #    only when at least one DISCORD_TOKEN_* is configured (start_discord.sh
    #    self-skips otherwise, so this won't spin on an unconfigured setup).
    if grep -q "DISCORD_TOKEN_" "$HOME/.agent_env" 2>/dev/null; then
        if ! pgrep -f "[d]iscord_bot.py" >/dev/null 2>&1; then
            log "discord_bot down — relaunching"
            bash "$HOME/files/scripts/start_discord.sh" >> "$HOME/discord_start.log" 2>&1
            sleep 10
        fi
    fi

    # 5. cloudflared tunnel — serves the PWA + webhooks over the internet. It
    #    did NOT auto-recover after a deep-sleep reap (restart_v2's launcher
    #    self-matched the word 'cloudflared' in its own pgrep and skipped). Use
    #    `pgrep -x cloudflared` (EXACT process name — never matches this script
    #    or an ssh command line) so the check is real. Start only if truly down
    #    (never kills a live one — respects the cloudflared hard rule).
    if ! pgrep -x cloudflared >/dev/null 2>&1; then
        log "cloudflared down — starting tunnel zara"
        ( cd "$HOME" && nohup cloudflared tunnel run zara >> "$HOME/cloudflared_zara.log" 2>&1 & )
        sleep 8
    fi

    sleep 30
done
