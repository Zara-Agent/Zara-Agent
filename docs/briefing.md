# Morning briefing

The daily "good morning" message Zara sends with your day's context — weather,
tasks, reminders, overnight results, calendar, jobs, news.

## One body, two surfaces

The briefing content is built **once** in `core/briefing.py` so Telegram and
Discord can't drift apart:

- **Telegram** — `cron/morning.py`, ~08:30 (`ZARA_BRIEFING_TIME`, default
  `08:30`), intro rephrased into Zara's Hinglish voice.
- **Discord** — `discord_bot._morning_briefing`, 08:00, markdown sections.

Surface-specific extras stay in their own modules; everything shareable lives
in `core/briefing.py`.

## What's in it — `compose_briefing()`

Returns `(intro, sections)`. Sections are built in parallel and **empty ones
are dropped**:

- **intro** — reflection (from the overnight dreaming loop) + weather, passed
  through one gemma call (`rephrase_intro`) to sound warm + Hinglish.
- 📝 **Today's tasks** — `core/tasks.pending_lines()`.
- ⏰ **Reminders** — today's due reminders (see `reminders.md`; union of the
  Telegram cron store + the Discord store).
- ✅ **Finished overnight** — sub-agent results delivered while you slept
  (from the memory-layer day log).
- 📆 **Today's calendar** — `calendar_today()`.
- 🐙 **GitHub** — `github_summary()`.
- **Shared sections** — mail + "Headlines worth a look" (news feed).
- 🗞️ **AI/ML news** — 3 bullets with links, via the `ml_intern` sub-agent.

Jobs: `_jobs()` pulls the top-scored listings from the job pipeline (see
`job-pipeline.md`), and `_tailor_top_job()` tailors the resume for the single
best one. So a bad job store = a bad briefing (and a wasted resume tailor) —
the pipeline fix matters here.

Weather: open-meteo, using last-known GPS (`last_known_location.json`, set by
an iPhone shortcut) → else `WEATHER_LAT`/`WEATHER_LON` in `.agent_env` → else
Bengaluru.

## How it fires (Telegram) — no dedicated cron

`cron/morning.py` does **not** own a cron job. It piggybacks on the
`proactive_messenger` job (fires every 1 minute, 08–23h) via `maybe_send()`:

1. If the current time is before `ZARA_BRIEFING_TIME`, do nothing.
2. If today's briefing was already sent, do nothing
   (meta key `last_briefing_day` in ConversationMemory).
3. Otherwise **write the sent-today marker first, then send** — so a briefing
   that errors mid-send can never spam a retry every minute.

The `/morning/iphone` webhook exists but the iPhone shortcut doesn't call it,
so this deterministic path is what actually runs.

## Gotchas

- The intro is a gemma rephrase; the **sections are full detail** (an earlier
  version rephrased everything into a tiny <150-word blob — that regressed the
  Telegram briefing vs Discord; fixed 2026-07-13).
- A section silently missing = its builder returned empty or raised (each is
  wrapped so one failure doesn't kill the briefing). Check the log, not the
  message.
- Changing what's in the briefing? Edit `compose_briefing()` — both surfaces
  pick it up. Don't add content in `morning.py`/`discord_bot` or they'll drift.
