#!/bin/bash
# pi_nurse.sh — health check + self-heal for the Zara stack.
# Run by the n8n "Pi Nurse" workflow every 5 minutes (Execute Command node).
# Checks the zara services and disk space; restarts dead services; sends a
# push alert via zara-server ONLY when something needed attention.
# Output: one JSON line (n8n-friendly). Exit 0 always — the workflow
# shouldn't error just because a service did.

SERVICES="zara-server zara-tts zara-mcp zara-telegram zara-discord n8n"
PUSH_URL="http://localhost:8090/api/push/send"
# push endpoint requires X-Secret (same WEBHOOK_SECRET the webhooks use)
WEBHOOK_SECRET=$(grep -m1 '^WEBHOOK_SECRET=' /opt/zara/.agent_env | cut -d= -f2-)
SD_LIMIT=93   # % used on / that triggers an alert
SSD_LIMIT=90  # % used on /mnt

issues=()
fixed=()

for svc in $SERVICES; do
    state=$(systemctl is-active "$svc" 2>/dev/null)
    if [ "$state" != "active" ]; then
        if sudo -n systemctl restart "$svc" 2>/dev/null; then
            sleep 3
            if [ "$(systemctl is-active "$svc")" = "active" ]; then
                fixed+=("$svc was $state — restarted OK")
            else
                issues+=("$svc was $state — restart FAILED")
            fi
        else
            issues+=("$svc is $state — could not restart")
        fi
    fi
done

sd_pct=$(df --output=pcent / | tail -1 | tr -dc '0-9')
ssd_pct=$(df --output=pcent /mnt | tail -1 | tr -dc '0-9')
[ "${sd_pct:-0}" -ge "$SD_LIMIT" ] && issues+=("SD card at ${sd_pct}% — needs cleanup")
[ "${ssd_pct:-0}" -ge "$SSD_LIMIT" ] && issues+=("SSD at ${ssd_pct}%")

# discord real-connectivity: the service can be "active" while every bot is
# disconnected — the process stays alive on its scheduler task, so
# `is-active` alone can't see dead bots (this exact case took Zara offline
# for a day). When truly logged in, each bot holds an outbound gateway
# connection on :443, so count those against the service's own PID. Require
# two consecutive misses before self-healing (flap suppression), one restart
# per outage. The service's own retry loop should recover first; this is the
# backstop for a fully wedged process.
if systemctl is-active --quiet zara-discord; then
    dpid=$(systemctl show -p MainPID --value zara-discord 2>/dev/null)
    gw=0
    if [ -n "$dpid" ] && [ "$dpid" != 0 ]; then
        gw=$(ss -tnpH state established 2>/dev/null | grep "pid=$dpid," | grep -c ':443 ')
    fi
    if [ "${gw:-0}" -ge 1 ]; then
        rm -f /tmp/pi_nurse_discord_down
    else
        if [ -f /tmp/pi_nurse_discord_down ]; then
            if sudo -n systemctl restart zara-discord 2>/dev/null; then
                fixed+=("zara-discord active but 0 bots connected — restarted")
            else
                issues+=("zara-discord active but 0 bots connected — restart FAILED")
            fi
            rm -f /tmp/pi_nurse_discord_down
        else
            touch /tmp/pi_nurse_discord_down
        fi
    fi
fi

# ollama: Zara's brain. n8n can't reach loopback, so this check lives here.
# One alert per outage, cleared on recovery.
oll=$(curl -s -m 8 http://localhost:11434/api/version 2>/dev/null)
if echo "$oll" | grep -q version; then
    rm -f /tmp/pi_nurse_ollama_alerted
else
    if [ ! -f /tmp/pi_nurse_ollama_alerted ]; then
        issues+=("ollama not responding — Zara cannot think")
        touch /tmp/pi_nurse_ollama_alerted
    fi
fi

# external reachability: hits Cloudflare's edge and comes back through the
# tunnel — proves Zara is reachable from the internet, not just the LAN.
# Two consecutive failures before alerting (flap suppression), one alert
# per outage (cleared on recovery).
TUNNEL_URL="https://example.com/"
tun=$(curl -s -o /dev/null -w '%{http_code}' -m 12 "$TUNNEL_URL" 2>/dev/null)
if [ -n "$tun" ] && [ "$tun" -ge 200 ] && [ "$tun" -lt 500 ]; then
    rm -f /tmp/pi_nurse_tunnel_down /tmp/pi_nurse_tunnel_alerted
else
    if [ -f /tmp/pi_nurse_tunnel_down ] && [ ! -f /tmp/pi_nurse_tunnel_alerted ]; then
        issues+=("tunnel $TUNNEL_URL unreachable (HTTP ${tun:-timeout}) — Zara is LAN-only right now")
        touch /tmp/pi_nurse_tunnel_alerted
    fi
    touch /tmp/pi_nurse_tunnel_down
fi

# undervoltage since boot? (bit 16 of get_throttled)
tv=$(vcgencmd get_throttled 2>/dev/null | cut -d= -f2)
if [ -n "$tv" ] && [ $(( tv & 0x10000 )) -ne 0 ]; then
    marker=/tmp/pi_nurse_undervolt_alerted
    if [ ! -f "$marker" ]; then
        issues+=("undervoltage occurred since boot (throttled=$tv)")
        touch "$marker"
    fi
fi

n_issues=$((${#issues[@]} + ${#fixed[@]}))
if [ "$n_issues" -gt 0 ]; then
    body=$(printf '%s; ' "${fixed[@]}" "${issues[@]}")
    curl -s -m 10 -X POST -H 'Content-Type: application/json' \
        -H "X-Secret: $WEBHOOK_SECRET" \
        -d "{\"title\":\"🩺 Pi nurse\",\"body\":$(printf '%s' "$body" | head -c 300 | python3 -c 'import json,sys; print(json.dumps(sys.stdin.read()))'),\"url\":\"/\"}" \
        "$PUSH_URL" >/dev/null 2>&1
fi

printf '{"ok":%s,"fixed":%s,"issues":%s,"sd_pct":%s,"ssd_pct":%s}\n' \
    "$([ "$n_issues" -eq 0 ] && echo true || echo false)" \
    "$(printf '%s\n' "${fixed[@]}" | python3 -c 'import json,sys; print(json.dumps([l for l in sys.stdin.read().splitlines() if l]))')" \
    "$(printf '%s\n' "${issues[@]}" | python3 -c 'import json,sys; print(json.dumps([l for l in sys.stdin.read().splitlines() if l]))')" \
    "${sd_pct:-0}" "${ssd_pct:-0}"
exit 0
