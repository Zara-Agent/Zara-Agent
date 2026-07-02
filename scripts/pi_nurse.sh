#!/bin/bash
# pi_nurse.sh — health check + self-heal for the Zara stack.
# Run by the n8n "Pi Nurse" workflow every 5 minutes (Execute Command node).
# Checks the zara services and disk space; restarts dead services; sends a
# push alert via zara-server ONLY when something needed attention.
# Output: one JSON line (n8n-friendly). Exit 0 always — the workflow
# shouldn't error just because a service did.

SERVICES="zara-server zara-tts zara-mcp zara-telegram zara-discord n8n"
PUSH_URL="http://localhost:8090/api/push/send"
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
        -d "{\"title\":\"🩺 Pi nurse\",\"body\":$(printf '%s' "$body" | head -c 300 | python3 -c 'import json,sys; print(json.dumps(sys.stdin.read()))'),\"url\":\"/\"}" \
        "$PUSH_URL" >/dev/null 2>&1
fi

printf '{"ok":%s,"fixed":%s,"issues":%s,"sd_pct":%s,"ssd_pct":%s}\n' \
    "$([ "$n_issues" -eq 0 ] && echo true || echo false)" \
    "$(printf '%s\n' "${fixed[@]}" | python3 -c 'import json,sys; print(json.dumps([l for l in sys.stdin.read().splitlines() if l]))')" \
    "$(printf '%s\n' "${issues[@]}" | python3 -c 'import json,sys; print(json.dumps([l for l in sys.stdin.read().splitlines() if l]))')" \
    "${sd_pct:-0}" "${ssd_pct:-0}"
exit 0
