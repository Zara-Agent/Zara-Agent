# Autonomy, proactive loops & tasks

The background things Zara does on her own — reflecting, occasionally messaging,
dreaming overnight, and holding your to-do list.

## Self-directed autonomy — `core/autonomy.py`

On a schedule (~every 45 min cron tick), Zara reflects on her state + recent
context + her standing **intentions**, and picks an action from her full
toolset: message Owner, run a sub-agent, do maintenance, update goals, or
(usually) stay idle. Every decision is logged. It is **NOT** "consciousness" —
just a bounded agency loop.

The leash (tuned so she *does* things but rarely pings):

- **OFF by default** — only runs when `ZARA_AUTONOMY=1`.
- **Cooldown bounds acting, not reflecting.** The cooldown stamp is written only
  after a tick that actually *acts*, so idle "stay quiet" ticks are free — she
  gets a fresh chance every tick. Once she acts, the leash holds
  `ZARA_AUTONOMY_COOLDOWN_H` hours (default 1.5).
- **Background work is encouraged** (pursue intentions, sub-agents, upkeep,
  research — doesn't bother Owner); **messaging Owner is restrained** (must earn
  the interruption).
- **Waking hours only** (quiet 23:00–08:00).

`read_intentions` / `add_intention` manage her standing goals.

## Proactive loops — `proactive.py`

Several background services:

- **ProactiveMessenger** — randomly messages Owner through the day
  (`PROACTIVE_MIN_HOURS`..`MAX_HOURS`, daytime only). This 1-minute tick is also
  what the morning briefing and health-check piggyback on.
- **DreamingLoop** — the nightly "dreaming" reflection: parses agent logs + chat
  histories and consolidates them into memory/intentions.
- **SensoryAutonomyLoop** — periodic self-check / sensing loop.
- **RoutineSchedulerLoop** — runs scheduled routines.
- **ChannelMonitor** — watches the @PythonHub channel, forwards + AI-summarises
  posts.
- **NightlyJobApplier** — **disabled** (it produced junk and spammed, never
  actually applied). Re-enable only with `ZARA_NIGHTLY_APPLIER=1`. Remember the
  hard rule: **never auto-apply to jobs.**

## Daily tasks — `core/tasks.py`

Owner's running to-do list, dictated to Zara. **Not** time-based (that's
reminders — see `reminders.md`); just the list of things to get done, surfaced
in the morning briefing (`briefing.md`). Stored as JSON at
`~/.agent_data/tasks.json`.

Functions: `add_task` / `add_tasks` / `list_tasks` / `complete_task` /
`clear_done` / `clear_all` / `pending_lines` (the briefing uses the last one).

## Gotchas

- Autonomy is off unless `ZARA_AUTONOMY=1` — if "she never does anything on her
  own", that's why (by design).
- Don't confuse the three "reminders-ish" things: **tasks** (untimed to-dos),
  **reminders** (timed pings), **intentions** (autonomy's standing goals).
- The proactive 1-minute tick is load-bearing — briefing (`morning.maybe_send`)
  and the health watchdog both ride it instead of owning their own cron jobs.
