# Zara docs

Subsystem docs for the brain repo. Read `AGENTS.md` (root) for dated working
notes; these files explain how each subsystem works, the bugs that bit, and the
env keys / file pointers.

## User-facing features

- [voice-pipeline.md](voice-pipeline.md) — hearing you (STT / vosk) and talking
  back (TTS / edge-tts), Hinglish + mode-aware voice.
- [media-reactions.md](media-reactions.md) — reacting to photos, videos, and
  stickers; the two-handler overlap.
- [briefing.md](briefing.md) — the daily morning briefing (one body, two
  surfaces).
- [reminders.md](reminders.md) — timed reminders + Hinglish natural-language
  scheduling.
- [job-pipeline.md](job-pipeline.md) — job ingest, dedup, scoring, the briefing
  shortlist.

## The engine

- [gateway.md](gateway.md) — the orchestrator, the turn loop, sessions,
  modes/personas, local fallback.
- [agents.md](agents.md) — the specialist sub-agent team (Rhea/Sia/Zoya/Myra/
  Nova) and self-built skills.
- [memory-layer.md](memory-layer.md) — the day-by-day markdown memory store +
  cross-process lock + PII write gate.
- [autonomy.md](autonomy.md) — self-directed autonomy, proactive/dreaming
  loops, and the daily task list.
- [watchdog.md](watchdog.md) — the silent-failure health sweep + cloud-auth
  watchdog.
