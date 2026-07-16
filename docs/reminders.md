# Reminders

You tell Zara "remind me to X at Y" and she pings you at that time. Code:
`cron/reminders.py`, with natural-language parsing in `cron/nl_schedule.py`.

## A reminder

Stored as a dict in `~/.agent_data/reminders.json` (plain JSON, human-editable):

```
{id, chat_id, schedule, text, next_fire, created_at, enabled}
```

## Schedule forms (the DSL)

**One-shot** (fires once, then deletes itself):

- `@in 30m` / `@in 2h` / `@in 1d`
- `@at 17:00` — today, or tomorrow if that time already passed
- `@at 2026-06-09T17:00` — a specific ISO datetime

**Recurring** (keeps firing):

- `@every 1m` / `@every 2h` / `@every 1d`
- a 5-field cron string, e.g. `30 9 * * *` (9:30 every day), `0 18 * * 1`
  (6pm every Monday)

## Natural language → DSL (`normalize_schedule`)

The LLM often passes your raw words instead of the DSL, so
`cron/nl_schedule.py::normalize_schedule` converts English + Hinglish time
phrases first. Examples:

| You say | Becomes |
|---|---|
| "30 min baad" / "in 30 minutes" | `@in 30m` |
| "har din 9 baje" / "every day 9am" | `30 9 * * *` (or the given time) |
| "every monday" / "somvar" | `0 9 * * 1` |
| "kal subah 9 baje" / "tomorrow 9am" | `@at <tomorrow>T09:00` |
| "shaam 6 baje" / "6pm" | `@at 18:00` |
| "har 2 ghante" / "every 2 hours" | `@every 2h` |

It understands Hinglish units (min/ghanta/din), weekdays (somvar…ravivar),
and periods (subah/dopahar/shaam/raat → am/pm). Best-effort: anything it can't
read is passed through unchanged for the strict parser to accept or reject.

## How reminders fire

One cron job, `user_reminders` (`@every 1m`), calls `tick()`:

1. Scan the JSON store for any reminder whose `next_fire` has passed.
2. Send its `text` to its chat via Telethon.
3. Reschedule: one-shot forms are deleted; recurring forms compute the next
   `next_fire`.

Why one polling job instead of a cron Job per reminder? The cron `Job` model's
callables take no arguments, so there's nowhere to attach a per-reminder
`(chat_id, text)`. One tick over a small JSON store sidesteps that and keeps the
reminders human-inspectable.

The Telethon client is injected as a module global by `main_v2`
(`reminders.telethon_client = client`) — same pattern `proactive.py` uses.

## Tools (LLM-callable, in `gateway/gateway.py`)

- `schedule_reminder(schedule, text)` — create one.
- `list_reminders()` — show this chat's reminders.
- `snooze_reminder(reminder_id, minutes)` — push it later.
- `cancel_reminder(reminder_id)` — delete it.

## Gotchas

- Two reminder stores exist: the cron one (`~/.agent_data/reminders.json`, this
  file) and a separate Discord one (`discord_reminders.json`). The briefing
  unions both (`briefing.todays_reminders`).
- If a reminder never fires, check `next_fire` in the JSON and that the
  `user_reminders` cron job is running — not the DSL. A bad DSL is rejected at
  creation, not silently.
- `normalize_schedule` is best-effort. If a phrase comes out wrong, prefer the
  explicit DSL (`@at 18:00`) over fighting the parser.
