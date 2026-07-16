# Health watchdog

The "is anything silently broken?" sweep. Code: `cron/health_check.py`. It
messages Owner **only when something is actually wrong** — no news = good news,
no spam.

## Why it exists

Things fail *quietly*. Memory archiving was dead for an unknown stretch and
nothing told anyone. Worse, on 2026-07-05 the Pi's ollama daemon silently
signed out of ollama.com — every `-cloud` model 401'd for ~11h (broke the
morning briefing and all replies) and nothing alerted, because the old check
hit `/api/tags`, which lists **local** models and returns 200 even when cloud
auth is dead.

## How it runs

No dedicated cron job — it rides the existing `user_reminders` 1-minute tick
(`cron.reminders.tick` calls `health_check.tick`). Two independent time gates
keep the per-minute cost near zero:

- **Daily sweep (~24h gate):** disk margin, memory-backup freshness, recent
  cron failures, and ollama *daemon* reachability.
- **Cloud-auth watchdog (~30m gate):** a REAL `/api/chat` inference against the
  orchestrator model — the one thing the daily sweep was blind to. It exercises
  the actual cloud path and alerts on the **up → down transition** (Telegram +
  Discord, @mention), sends a recovery notice when it comes back, and re-nudges
  every 6h while still down.

Alerts go out through `cron.reminders.telethon_client` (already injected by
`main_v2`).

## Related: cloud auth & local fallback

- Ollama cloud auth is **device-signin only** and drops every ~1–2 days = total
  outage. The watchdog catches it and gives Owner a one-tap re-auth URL.
- When the cloud is down, the gateway degrades to a local model
  (`llama3.2:3b`) — see `gateway.md` (local fallback brain).
- There's also an independent power/brownout watchdog (cron → n8n webhook →
  telemetry bot) for the Pi's undervoltage alerts — separate from this.

## Gotchas

- **The seed gotcha:** don't add a new cron job to `cron.db` for a watchdog —
  ride the existing 1-minute tick with a time gate (that's why this and the
  briefing both piggyback instead of reseeding cron.db).
- `/api/tags` returning 200 does NOT mean cloud models work — it only proves the
  local daemon is up. Test the real cloud path (`/api/chat`) to know.
- No alert ≠ all healthy if the 1-minute tick itself is dead. If everything is
  suspiciously quiet, check that `user_reminders` is still running.
