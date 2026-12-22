"""memory_layer/store.py — the on-disk memory store.

Source of truth: one markdown file per day, ``.memory/YYYY-MM-DD.md``.
Each turn is a block:

    ## HH:MM:SS — user
    > content line 1
    > content line 2

Index: ``.memory/index.sqlite`` with a ``turns`` table (line numbers,
preview, ts) and a ``turns_fts`` virtual table (FTS5 if the python
build has it, else LIKE fallback). The index is **rebuildable from
the markdown files** — never trust the index over the markdown.

Thread safety: writes take a process-wide lock, plus an flock on
``.memory/.append.lock`` so *separate processes* sharing one memory dir
(telegram bot, discord bot, the desktop orb, the sync tool) can't lose
each other's turns — an append is a read-modify-write of the whole day
file, so without the flock the last writer wins. Reads are racy but
that's fine; an in-flight append is a "you'll see the previous state
until it lands" event, not corruption.
"""
from __future__ import annotations

import contextlib
import fcntl
import re
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator, Optional

from .format import render_turn_block
from .paths import index_path, memory_dir, day_path


# ---------------------------------------------------------------------------
# public types
# ---------------------------------------------------------------------------

from .provenance import SourceClass, coerce as _coerce_sc


@dataclass(frozen=True)
class IndexEntry:
    day: str               # "2026-06-04"
    ts_iso: str            # full ISO timestamp
    role: str              # "user" | "assistant"
    start_line: int        # 1-based
    end_line: int          # inclusive
    preview: str           # first ~80 chars of content (single line)
    #: Provenance. Last field with a default so every existing
    #: ``IndexEntry(*row)`` call site keeps working; queries append
    #: source_class at the END of their SELECT list to match.
    #: "unknown" (not a trusted class) for turns written before
    #: provenance existed — see memory_layer/provenance.py.
    source_class: str = SourceClass.UNKNOWN.value

    def __post_init__(self) -> None:
        """Normalise the column at the boundary.

        Rows written before 2026-08-18 hold NULL, which arrives here as
        None through ``IndexEntry(*row)``. Leaving it None would make every
        consumer repeat the same ``or "unknown"`` dance and would let a
        truthiness check read a legacy row as "no provenance problem".
        Coercing once here means the invariant holds everywhere: this field
        is always one of provenance.VALID.
        """
        object.__setattr__(self, "source_class",
                           _coerce_sc(self.source_class).value)


# ---------------------------------------------------------------------------
# store
# ---------------------------------------------------------------------------

class Store:
    """File-backed long-form memory store.

    Usage:

        store = Store()                    # uses cwd/.memory
        store.append_turn("2026-06-04", "2026-06-04T14:23:05", "user",
                          "hello there")
        for entry in store.iter_days():
            ...
    """

    def __init__(self, base_dir: Optional[Path] = None) -> None:
        self._base = Path(base_dir) if base_dir else memory_dir()
        self._lock = threading.Lock()
        self._base.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(index_path_for(self._base)),
                                     check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._has_fts5 = _probe_fts5(self._conn)
        self._init_db()
        # Optional hooks, set by the wiring layer (main_v2):
        #   on_append(day, ts_iso, role, content) — called after every
        #     successful append (used for write-time embedding).
        #   semantic — a memory_layer.semantic.SemanticIndex; recall
        #     blends it in when present.
        self.on_append: Optional[callable] = None
        self.semantic = None

    @property
    def base_dir(self) -> Path:
        """The on-disk directory this store reads/writes (day files +
        index.sqlite).  Exposed for callers like the archiver that
        need to copy files out of the store."""
        return self._base

    # ── schema ────────────────────────────────────────────────────────────

    def _init_db(self) -> None:
        with self._lock:
            self._conn.executescript("""
                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    day TEXT NOT NULL,
                    ts REAL NOT NULL,
                    ts_iso TEXT NOT NULL,
                    role TEXT NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    preview TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_turns_day_ts
                    ON turns(day, ts);
                CREATE INDEX IF NOT EXISTS idx_turns_ts
                    ON turns(ts);
            """)
            # Provenance column, added 2026-08-18. ALTER ... ADD COLUMN is
            # O(1) in sqlite and backward compatible: older code that does
            # not select it is unaffected, and rows written before today
            # read back NULL -> SourceClass.UNKNOWN. Deliberately NOT
            # back-filled from role: guessing would manufacture evidence,
            # and "assistant" is exactly the label that conflates Zara's
            # own words with sub-agent and scraped content.
            cols = {r[1] for r in self._conn.execute(
                "PRAGMA table_info(turns)")}
            if "source_class" not in cols:
                self._conn.execute(
                    "ALTER TABLE turns ADD COLUMN source_class TEXT")
            if self._has_fts5:
                self._conn.executescript("""
                    CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts
                    USING fts5(
                        day UNINDEXED,
                        ts_iso UNINDEXED,
                        role UNINDEXED,
                        content,
                        preview,
                        tokenize='porter unicode61'
                    );
                """)
            self._conn.commit()

    # ── append ────────────────────────────────────────────────────────────

    @contextlib.contextmanager
    def _append_flock(self):
        """Exclusive lock across processes for the read-modify-write in
        ``append_turn``. One lock for the whole store (not per-day): appends
        are rare and short, so the coarser lock costs nothing and keeps the
        ordering trivial.

        Degrades to a no-op if flock isn't available (e.g. some network
        filesystems) — an unlocked append is still what we did before.
        """
        lock_path = self._base / ".append.lock"
        fh = None
        try:
            fh = open(lock_path, "a+")
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        except OSError:
            if fh is not None:
                fh.close()
                fh = None
        try:
            yield
        finally:
            if fh is not None:
                with contextlib.suppress(OSError):
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                fh.close()

    def append_turn(self, day: str, ts_iso: str, role: str,
                    content: str,
                    source_class: "str | SourceClass | None" = None,
                    ) -> "IndexEntry | None":
        """Append a turn to ``<day>.md`` and add a row to the index.

        Idempotency: if the same ``(day, ts_iso, role)`` triple is
        appended twice, the second call is a no-op and returns the
        original entry. This protects against the gateway re-trying a
        fire-and-forget write on restart.

        The idempotency check and the write happen under the same locks,
        so two processes racing the same turn can't both get past the
        check and double-append it.

        ``source_class`` records where the content came from. Omitting it
        falls back to ``provenance.for_role`` (user -> user_input,
        assistant -> agent_authored), which is right for a plain chat turn
        and WRONG for a sub-agent report — those call sites pass
        EXTERNAL_TOOL explicitly. The fallback exists so an unconverted
        caller degrades to today's behaviour rather than writing a
        confident lie into the column.

        Returns ``None`` when the turn is deliberately NOT written, which
        happens for two shapes that are not memory:

        * a ``user`` turn whose content was entirely scaffolding we built
          ourselves — the reply wrapper or the sticker template — leaving
          nothing Owner actually typed;
        * an ``assistant`` turn that is the degraded-mode notice coming
          back as her reply (see ``_is_stale_fallback_message``).

        This is the one place every writer funnels through (v2 gateway, v1
        legacy loop, the migrator, sub-agent results), so the two rules are
        enforced once instead of at four call sites that can drift apart.
        """
        from .provenance import for_role as _for_role
        from .scaffold import clean_user_turn as _clean_user_turn
        machinery_written = False
        if role == "user":
            # Store what he typed, not the prompt we wrapped around it.
            content, machinery_written = _clean_user_turn(content)
            if not content.strip():
                return None
        elif role == "assistant" and self._is_stale_fallback_message(content):
            # Storing this is what let a degraded turn outlive its own
            # outage: the cloud recovered, but the stored line kept being
            # rehydrated and re-emitted (measured 2026-09-21, six times).
            return None
        if machinery_written and source_class is None:
            from .provenance import SourceClass as _SC
            source_class = _SC.SYSTEM
        sc = (_coerce_sc(source_class) if source_class is not None
              else _for_role(role)).value
        block = render_turn_block(ts_iso, role, content)
        fpath = day_path_for(self._base, day)
        with self._lock, self._append_flock():
            existing = self._conn.execute(
                "SELECT day, ts_iso, role, start_line, end_line, preview,"
                " source_class"
                "  FROM turns WHERE day=? AND ts_iso=? AND role=? LIMIT 1",
                (day, ts_iso, role),
            ).fetchone()
            if existing:
                return IndexEntry(*existing)
            if fpath.exists():
                existing_text = fpath.read_text(encoding="utf-8")
                # ensure file ends with a blank line before our block
                if existing_text and not existing_text.endswith("\n\n"):
                    if existing_text.endswith("\n"):
                        existing_text += "\n"
                    else:
                        existing_text += "\n\n"
                start_line = existing_text.count("\n") + 1
                new_text = existing_text + block
            else:
                # brand-new day file: skip the leading blank line
                start_line = 1
                new_text = block
            fpath.write_text(new_text, encoding="utf-8")
            end_line = start_line + block.count("\n") - 1
            ts_epoch = _parse_ts_to_epoch(ts_iso, day)
            preview = _preview(content)
            self._conn.execute(
                "INSERT INTO turns"
                "  (day, ts, ts_iso, role, start_line, end_line, preview,"
                "   source_class)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (day, ts_epoch, ts_iso, role, start_line, end_line, preview,
                 sc),
            )
            if self._has_fts5:
                self._conn.execute(
                    "INSERT INTO turns_fts"
                    "  (day, ts_iso, role, content, preview)"
                    " VALUES (?,?,?,?,?)",
                    (day, ts_iso, role, content, preview),
                )
            self._conn.commit()
        if self.on_append is not None:
            try:
                self.on_append(day, ts_iso, role, content)
            except Exception:  # noqa: BLE001 — hooks never break a write
                pass
        return IndexEntry(
            day=day, ts_iso=ts_iso, role=role,
            start_line=start_line, end_line=end_line, preview=preview,
            source_class=sc,
        )

    # ── reads ─────────────────────────────────────────────────────────────

    def read_day(self, day: str) -> str:
        """Return the full markdown content of a day file. Empty string
        if the day has no file yet."""
        p = day_path_for(self._base, day)
        if not p.exists():
            return ""
        return p.read_text(encoding="utf-8")

    def iter_days(self, descending: bool = True) -> Iterator[str]:
        """Yield ``YYYY-MM-DD`` strings for every day that has a file
        on disk. (Cheaper to read the directory than the index.)"""
        days: list[str] = []
        for p in self._base.iterdir():
            if p.suffix == ".md" and _is_day_str(p.stem):
                days.append(p.stem)
        days.sort(reverse=descending)
        yield from days

    def iter_entries(self, day: Optional[str] = None) -> Iterator[IndexEntry]:
        """Yield every entry in the index, optionally filtered by day."""
        with self._lock:
            if day:
                rows = self._conn.execute(
                    "SELECT day, ts_iso, role, start_line, end_line, preview,"
                " source_class"
                    "  FROM turns WHERE day=? ORDER BY ts",
                    (day,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT day, ts_iso, role, start_line, end_line, preview,"
                " source_class"
                    "  FROM turns ORDER BY ts",
                ).fetchall()
        for r in rows:
            yield IndexEntry(*r)

    def get_entry(self, day: str, ts_iso: str, role: str) -> Optional[IndexEntry]:
        with self._lock:
            row = self._conn.execute(
                "SELECT day, ts_iso, role, start_line, end_line, preview,"
                " source_class"
                "  FROM turns WHERE day=? AND ts_iso=? AND role=? LIMIT 1",
                (day, ts_iso, role),
            ).fetchone()
        return IndexEntry(*row) if row else None

    def get_content(self, day: str, ts_iso: str, role: str) -> str:
        """Full stored content for one turn. The content column lives
        in turns_fts; on the LIKE-fallback build we only have the
        80-char preview. Empty string if the turn is unknown."""
        with self._lock:
            if self._has_fts5:
                row = self._conn.execute(
                    "SELECT content FROM turns_fts"
                    " WHERE day=? AND ts_iso=? AND role=? LIMIT 1",
                    (day, ts_iso, role)).fetchone()
                if row:
                    return row[0] or ""
            row = self._conn.execute(
                "SELECT preview FROM turns"
                " WHERE day=? AND ts_iso=? AND role=? LIMIT 1",
                (day, ts_iso, role)).fetchone()
        return row[0] if row else ""


    def _looks_like_sexual_roleplay(self, text: str) -> bool:
        """Conservative: is this turn explicit sexual roleplay?

        Keeps explicit sexual turns OUT of rehydrated context
        so a bare "hi" does not continue roleplay. Only unambiguous
        vulgar markers count; everyday Hinglish/English is not flagged.
        """
        markers = (
            "chut", "gaand", "lund", "gand", "boob", "breast", "pussy",
            "fuck", "fuk", "fcked", "ghusgya", "ghusg", "phail", "khod",
            "chodo", "choda",
            "lund ke andar", "apni chut", "lund ke liye", "khol deti",
            "dono haath",
        )
        t = (text or "").lower()
        if any(m in t for m in markers):
            return True
        # Broadened beyond explicit nouns: the intimate register can carry no
        # vulgar word at all. Rules favour precision; check a new marker for
        # false positives before adding it, and use word boundaries where a
        # marker is a substring of everyday words.
        intimate_emoji = ("\U0001F60F", "\U0001F608")  # 😏 😈
        if any(e in t for e in intimate_emoji):
            return True
        # Abuses, matched on word boundaries so ordinary words that merely
        # contain one are not caught.
        _abuse = re.compile(
            r"\b(chud|chod|chodo|choda|randi|randiya|behenchod|bhenchod|bsdk|"
            r"bhosd|bhosdi|madarchod|gaaliyan)\b", re.I)
        if _abuse.search(t):
            return True
        register = (
            "main sun rahi hoon", "main sunn rahi hoon", "main sunne",
            "ab bata baby", "bata baby", "kya karu baby", "kya karna hai mere saath",
            "tere liye main ab kya karu", "chup rehna pasand",
            "bosss", "bossss",
            # the intimate closing loop
            "tu bata na", "main yahan hoon, tere saath", "tere saath baithi hoon",
            "kya dedu", "raat bhar khelu", "jaan bhi de doon",
            # Presence-style closings, in several word orders. Dropping a benign
            # line costs nothing and keeping one re-teaches the habit, so this
            # errs toward catching them.
            "main yahan hoon", "yahan hi hoon", "har waqt tere saath",
            "bas yahan hoon", "yahin hoon", "yahan hoon",
            "tere liye yahan", "tere saath rehti", "tere saath hoon",
            "saath baithi hoon", "bas tere saath", "yahaan hoon",
        )
        if any(m in t for m in register):
            return True
        return False

    def _is_stale_fallback_message(self, text: str) -> bool:
        """Detects a turn that is Zara (or a user echo of her) repeating the
        canned 'cloud is down / local fallback' degrade note from a PRIOR
        outage, so it is not replayed into a cold session as live fact.

        On a real degrade the gateway swaps the system prompt for
        `_degraded_note` and the 0.6b model often emits the literal
        "running on a local fallback model because the cloud is down"
        line, which gets stored as an ordinary assistant turn. When the
        cloud later recovers, `_rehydrate_session` replays that stored
        message into the new cloud model's context and it starts claiming
        it is on the fallback even though it is running the flagship
        model (measured 2026-09-21: turns in 1.7-4.4s, impossible for the
        0.6b fallback). This scrub drops the stale note and the user's
        echo of it from the rehydrate window. The live degrade path itself
        is untouched.
        """
        t = (text or "").lower()
        if "local fallback model" in t or "local fallback" in t:
            # Any of the canned phrases means the stored line is the degrade
            # note or its echo, not a genuine capability statement.
            if ("cloud is down" in t or "cloud model is down" in t
                    or "fallback to keep responding" in t
                    or "using the local fallback" in t
                    or "running on the local fallback" in t):
                return True
            return False
        return False

    def _recent_turn_rows(self, *, max_days: int = 2, limit: int = 12,
                          max_chars: int = 200,
                          scrub_roleplay: bool = True) -> list[tuple[str, str, str]]:
        """Shared gather+filter behind ``recent_turn_pairs`` and
        ``recent_turn_triples``. Returns ``(role, content, ts_iso)``, newest
        last.

        Same gather + filter as ``recent_context`` (last ``max_days``
        calendar days, Zara's proactive pings + tool plumbing skipped),
        but returns the pairs instead of a formatted string — so a
        caller can rebuild a conversation buffer (e.g. rehydrating a
        Session after a restart so the live thread continues instead of
        resetting to a cold default). Empty list if nothing recent.
        """
        from datetime import date, timedelta
        try:
            cutoff = date.today() - timedelta(days=max_days)
        except Exception:
            cutoff = None
        entries: list[IndexEntry] = []
        for day in self.iter_days(descending=True):
            try:
                d = date.fromisoformat(day)
            except ValueError:
                continue
            if cutoff is not None and d < cutoff:
                break  # descending order → everything older is past the window
            entries.extend(self.iter_entries(day))
        entries.sort(key=lambda e: (e.day, e.ts_iso))
        rows: list[tuple[str, str, str]] = []
        for e in entries:
            content = self.get_content(e.day, e.ts_iso, e.role) or e.preview
            content = " ".join(content.split())  # collapse whitespace/newlines
            if not content:
                continue
            low = content.lower()
            if content.startswith("[Proactive]"):
                continue
            if ("<tool_response>" in low or "<tool_call>" in low
                    or low.startswith('{"ok"')):
                continue
            if scrub_roleplay and self._looks_like_sexual_roleplay(low):
                continue
            if self._is_stale_fallback_message(low):
                continue
            rows.append((e.role, content[:max_chars], e.ts_iso))
        return rows[-limit:]

    def recent_turn_pairs(self, *, max_days: int = 2, limit: int = 12,
                          max_chars: int = 200) -> list[tuple[str, str]]:
        """Recent turns as ``(role, content)``, newest last. Unchanged for
        existing callers; see ``recent_turn_triples`` when age matters."""
        return [(r, c) for r, c, _ in self._recent_turn_rows(
            max_days=max_days, limit=limit, max_chars=max_chars)]

    def recent_turn_triples(self, *, max_days: int = 2, limit: int = 12,
                            max_chars: int = 200,
                            scrub_roleplay: bool = True) -> list[tuple[str, str, float]]:
        """``recent_turn_pairs`` plus a unix timestamp per turn.

        Rehydration used the pairs form and therefore had no idea how old
        any turn was, so a three-day-old message was replayed to the model
        as if it had just been said. Callers that need to convey age should
        use this; ``recent_turn_pairs`` is kept unchanged for callers that
        do not.

        ``ts`` is 0.0 when the stored ts_iso cannot be parsed, which callers
        must treat as "age unknown" rather than "just now".
        """
        from datetime import datetime as _dt
        out: list[tuple[str, str, float]] = []
        for role, content, ts_iso in self._recent_turn_rows(
                max_days=max_days, limit=limit, max_chars=max_chars,
                scrub_roleplay=scrub_roleplay):
            ts = 0.0
            for cand in (ts_iso, ts_iso.replace(" ", "T")):
                try:
                    ts = _dt.fromisoformat(cand).timestamp()
                    break
                except (ValueError, TypeError):
                    continue
            out.append((role, content, ts))
        return out

    def recent_context(self, *, max_days: int = 2, limit: int = 12,
                       max_chars: int = 200) -> str:
        """Recent turns from the last ``max_days`` calendar days, newest
        last, formatted ``role: content``.

        For proactive check-ins that should reference what was ACTUALLY
        talked about recently — not stale week-old turns. Thin wrapper
        over ``recent_turn_pairs`` (shared gather/filter logic). Empty
        string if nothing recent.
        """
        pairs = self.recent_turn_pairs(
            max_days=max_days, limit=limit, max_chars=max_chars)
        return "\n".join(f"{role}: {content}" for role, content in pairs)

    # ── search ────────────────────────────────────────────────────────────

    def keyword_search(self, query: str, limit: int = 20) -> list[IndexEntry]:
        """Search the index for entries matching ``query``.

        Uses FTS5 (porter unicode61) when available, otherwise falls
        back to a simple LIKE match on the preview column. ``query``
        is treated as a phrase of keywords — we lowercase, drop
        short tokens, and join with AND.
        """
        tokens = _tokenize_query(query)
        if not tokens:
            return []
        if self._has_fts5:
            return self._fts_search(tokens, limit)
        return self._like_search(tokens, limit)

    def _fts_search(self, tokens: list[str], limit: int) -> list[IndexEntry]:
        fts_query = " ".join(tokens)
        with self._lock:
            rows = self._conn.execute(
                "SELECT t.day, t.ts_iso, t.role, t.start_line, t.end_line,"
                " t.preview, t.source_class"
                "  FROM turns_fts f JOIN turns t"
                "    ON f.day = t.day AND f.ts_iso = t.ts_iso AND f.role = t.role"
                " WHERE turns_fts MATCH ?"
                " ORDER BY t.ts DESC LIMIT ?",
                (fts_query, limit),
            ).fetchall()
        return [IndexEntry(*r) for r in rows]

    def _like_search(self, tokens: list[str], limit: int) -> list[IndexEntry]:
        # build a WHERE clause with one LIKE per token
        where_parts = []
        params: list[str] = []
        for t in tokens:
            where_parts.append("preview LIKE ?")
            params.append(f"%{t}%")
        sql = (
            "SELECT day, ts_iso, role, start_line, end_line, preview,"
                " source_class"
            "  FROM turns WHERE " + " AND ".join(where_parts) +
            " ORDER BY ts DESC LIMIT ?"
        )
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [IndexEntry(*r) for r in rows]

    def relevance_search(
        self, query: str, limit: int = 20,
    ) -> list[tuple[IndexEntry, str, float]]:
        """Relevance-ranked search returning FULL turn content.

        Unlike :meth:`keyword_search` (which ANDs every token — a long
        query almost never matches — and orders by recency only), this:

          - ORs the tokens, so partial matches still surface,
          - ranks by FTS5 bm25 relevance blended with a recency bonus,
          - returns the full stored content, not the 80-char preview.

        Returns ``[(entry, content, score)]`` best-first. On the LIKE
        fallback (no FTS5), score = number of matched tokens.
        """
        tokens = _tokenize_query(query)
        if not tokens:
            return []
        if self._has_fts5:
            fts_query = " OR ".join(tokens)
            with self._lock:
                rows = self._conn.execute(
                    "SELECT t.day, t.ts_iso, t.role, t.start_line,"
                    "       t.end_line, t.preview, t.source_class,"
                    "       f.content, t.ts,"
                    "       bm25(turns_fts) AS rank"
                    "  FROM turns_fts f JOIN turns t"
                    "    ON f.day = t.day AND f.ts_iso = t.ts_iso"
                    "   AND f.role = t.role"
                    " WHERE turns_fts MATCH ?"
                    " ORDER BY rank LIMIT ?",
                    (fts_query, limit * 3),
                ).fetchall()
            now = datetime.now(timezone.utc).timestamp()
            scored: list[tuple[IndexEntry, str, float]] = []
            for r in rows:
                entry = IndexEntry(*r[:7])
                content, ts, rank = r[7], r[8], r[9]
                # Three signals, weighted:
                #   coverage — fraction of distinct query tokens present.
                #     The main signal: bm25's IDF degenerates to ~0 on a
                #     small corpus (log(1) with few docs), so we can't
                #     rely on it alone.
                #   bm25 — "lower is better"; negate so higher = better.
                #   recency — fades over ~2 weeks.  Yesterday's mention
                #     should beat one from march, but never beat a much
                #     better match.
                low = (content or "").lower()
                matched = sum(1 for t in tokens if t in low)
                coverage = matched / len(tokens)
                age_days = max(0.0, (now - ts) / 86400.0)
                score = (3.0 * coverage
                         - rank
                         + 1.0 * (0.5 ** (age_days / 14.0)))
                scored.append((entry, content, score))
            scored.sort(key=lambda x: x[2], reverse=True)
            return scored[:limit]
        # LIKE fallback: OR semantics, score = matched-token count.
        out: list[tuple[IndexEntry, str, float]] = []
        with self._lock:
            where = " OR ".join("preview LIKE ?" for _ in tokens)
            rows = self._conn.execute(
                "SELECT day, ts_iso, role, start_line, end_line, preview,"
                " source_class"
                f"  FROM turns WHERE {where} ORDER BY ts DESC LIMIT ?",
                [f"%{t}%" for t in tokens] + [limit * 3],
            ).fetchall()
        for r in rows:
            entry = IndexEntry(*r)
            hits = sum(1 for t in tokens if t in entry.preview.lower())
            out.append((entry, entry.preview, float(hits)))
        out.sort(key=lambda x: x[2], reverse=True)
        return out[:limit]

    def grep(self, pattern: str) -> list[tuple[str, int, str]]:
        """Search every day file for ``pattern`` (regex) and return a
        list of ``(day, line_no, line_text)`` tuples."""
        out: list[tuple[str, int, str]] = []
        rx = re.compile(pattern)
        for day in self.iter_days():
            text = self.read_day(day)
            for i, line in enumerate(text.splitlines(), start=1):
                if rx.search(line):
                    out.append((day, i, line))
        return out

    # ── mutation ──────────────────────────────────────────────────────────

    def prune_day(self, day: str) -> None:
        """Delete the day file and remove its index rows.

        ``index.sqlite`` itself is never pruned (the file holds the
        global FTS5 state)."""
        p = day_path_for(self._base, day)
        with self._lock:
            if p.exists():
                p.unlink()
            self._conn.execute("DELETE FROM turns WHERE day=?", (day,))
            if self._has_fts5:
                self._conn.execute("DELETE FROM turns_fts WHERE day=?", (day,))
            self._conn.commit()

    def commit_index(self) -> None:
        """Flush any pending writes. (sqlite WAL is durable; this is
        just a checkpoint helper for tests.)"""
        with self._lock:
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def index_path_for(base: Path) -> Path:
    return base / "index.sqlite"


def day_path_for(base: Path, day: str) -> Path:
    return base / f"{day}.md"


_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _is_day_str(s: str) -> bool:
    return bool(_DAY_RE.match(s))


def _parse_ts_to_epoch(ts_iso: str, day: str) -> float:
    """Parse an ISO-ish timestamp to a float epoch. Falls back to
    noon on the given day if parsing fails."""
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S",
                "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S%z"):
        try:
            dt = datetime.strptime(ts_iso, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            continue
    # fallback: noon UTC on the day string
    try:
        return datetime.strptime(day, "%Y-%m-%d").replace(
            hour=12, tzinfo=timezone.utc
        ).timestamp()
    except ValueError:
        return 0.0


def _preview(content: str, max_len: int = 80) -> str:
    """Single-line preview of the turn content."""
    s = " ".join(content.split())
    if len(s) <= max_len:
        return s
    return s[: max_len - 1] + "…"


def _tokenize_query(q: str) -> list[str]:
    """Lowercase, alphanumeric, min len 3, deduped, ordered."""
    seen: set[str] = set()
    out: list[str] = []
    for tok in re.findall(r"[A-Za-z0-9]+", q.lower()):
        if len(tok) < 3:
            continue
        if tok in seen:
            continue
        seen.add(tok)
        out.append(tok)
    return out


def _probe_fts5(conn: sqlite3.Connection) -> bool:
    """Return True if the build's sqlite has FTS5. Probed once per
    Store instance — the answer doesn't change for a given binary."""
    try:
        conn.execute("CREATE VIRTUAL TABLE _fts5_probe USING fts5(x)")
        conn.execute("DROP TABLE _fts5_probe")
        return True
    except sqlite3.OperationalError:
        return False
