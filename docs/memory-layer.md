# Memory layer

How Zara remembers conversations. Code: `memory_layer/`. This is separate from
the SQLite "banks" (`ConversationMemory`, `HindsightMemory` in the zara_memory
repo) — this layer is the day-by-day turn log.

## Where it lives

Under `cwd()/.memory/` (self-contained, gitignored, safe to `rm -rf` if it
breaks). Override the base dir with **`MEMORY_LAYER_DIR`** — NOT
`AGENT_MEMORY_DIR` (common mistake; that one is ignored here).

## The store — `memory_layer/store.py`

**Source of truth: one markdown file per day**, `.memory/YYYY-MM-DD.md`. Each
turn is a block:

```
## HH:MM:SS — user
> content line 1
> content line 2
```

**Index:** `.memory/index.sqlite` — a `turns` table (line numbers, preview, ts)
plus `turns_fts` (FTS5 if the Python build has it, else a LIKE fallback). The
index is **rebuildable from the markdown** — if they disagree, trust the
markdown, never the index.

## The cross-process lock (fixed 2026-07-15)

An append is a read-modify-write of the **whole day file**. Several processes
share one memory dir — the Telegram bot, the Discord bot, the desktop orb, the
sync tool. Without a lock, the last writer wins and turns get lost.

So writes take a process-wide lock **plus an `flock`** on
`.memory/.append.lock`, so separate processes can't clobber each other. (Reads
are racy on purpose — an in-flight append just means "you see the previous
state until it lands", which is fine, not corruption.) `_append_flock` degrades
to a no-op if flock isn't available (e.g. some network filesystems).

Before this fix, `append_turn` silently lost turns across processes.

## PII write gate — `memory_layer/write_gate.py`

Before a turn is written, the gate scans the **user text** for PII:

1. After the LLM replies, `offer(user_text, assistant_text)` runs. Clean turn →
   written immediately (`store.append_turn`, both user + assistant lines).
   Dirty turn → **held back**, and a single question asks for `/y` or `/n`.
2. On the next user turn, `resolve(user_text)` runs first: `y`/`yes` → redacted
   turn is written; `n`/`no` → discarded; anything else → still held (not
   auto-discarded — you might come back to it).

Zara keeps replying the whole time; only the *write* is deferred.

## Gotchas

- Use `MEMORY_LAYER_DIR`, not `AGENT_MEMORY_DIR`, to move the memory dir.
- "Memory looks empty/stale" → check the markdown day files (`grep -a`), not
  just the index; the index can lag or be mid-rebuild.
- `store.py` is LF on the laptop but CRLF on the Pi — don't let an editor
  "fix" line endings into a noisy diff.
