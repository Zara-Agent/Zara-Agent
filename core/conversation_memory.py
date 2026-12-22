"""
conversation_memory.py — 4-layer SQLite conversation memory:
    messages   — full log, windowed for model context
    facts      — persistent user facts (auto-extracted + manual)
    summaries  — rolling digest when history grows large
    reactions  — emoji reactions on bot messages
"""
import json
import logging
import os
import sqlite3
import threading
from pathlib import Path
from typing import Dict, List

import requests

from core.config import DATA_DIR, MEMORY_DIR, OLLAMA_URL, MODEL

# Row 4 A/B/C facts: dedup-on-write, ranked recall, decay. Reuses the proven
# bootstrap dedup guard + the store.relevance_search score formula.
from memory_layer.bootstrap import _already_present
from memory_layer.store import _tokenize_query as _facts_tokenize


def _facts_ts_to_epoch(ts: str) -> float:
    """Parse a 'YYYY-MM-DD HH:MM:SS' facts.ts to epoch seconds (UTC)."""
    from datetime import datetime, timezone
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S.%f"):
        try:
            dt = datetime.strptime(ts, fmt)
            return dt.replace(tzinfo=timezone.utc).timestamp()
        except (ValueError, TypeError):
            continue
    return 0.0


logger = logging.getLogger(__name__)


class ConversationMemory:
    DB_PATH        = Path(MEMORY_DIR) / "memory.db"
    BACKUP_PATH    = Path(os.environ.get(
        "ZARA_MEMORY_BACKUP", "/home/user/storage/zara_backups/memory_backup.db"))
    FACTS_EVERY    = 8   # extract facts every N user messages
    SUMMARISE_AFTER = 60  # compress when raw messages exceed this
    SUMMARISE_KEEP  = 20  # keep this many recent messages after compress
    CONTEXT_WINDOW  = 20  # messages sent to model per turn

    def __init__(self):
        self._restore_from_backup()
        self._conn = sqlite3.connect(str(self.DB_PATH), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._lock = threading.Lock()
        self._init_db()
        self._backup_db()

    @staticmethod
    def _backup_is_usable(path: Path) -> bool:
        """True only if ``path`` is a non-empty, openable sqlite db that has
        the ``messages`` table. A 0-byte or truncated file is NOT a backup,
        and restoring one over a lost db destroys the history it was meant
        to protect."""
        try:
            if not path.exists() or path.stat().st_size == 0:
                return False
            con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
            try:
                con.execute("SELECT 1 FROM messages LIMIT 1").fetchone()
                return True
            finally:
                con.close()
        except Exception:
            return False

    def _restore_from_backup(self):
        """Restore only when the live db is missing/empty AND the backup is
        actually usable. Previously this restored any backup that merely
        existed — including the 0-byte file the old threaded backup left
        behind (found 2026-08-04), which would have silently replaced a lost
        database with nothing."""
        try:
            self.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
            live_missing = (not self.DB_PATH.exists()
                            or self.DB_PATH.stat().st_size == 0)
            if not live_missing:
                return
            if not self._backup_is_usable(self.BACKUP_PATH):
                logger.error(
                    "live db is missing/empty and the backup at %s is unusable "
                    "(missing, 0 bytes, or not a sqlite db) — NOT restoring; "
                    "starting empty rather than overwriting with junk",
                    self.BACKUP_PATH)
                return
            import shutil
            shutil.copy2(self.BACKUP_PATH, self.DB_PATH)
            logger.info(f"🔄 Database restored losslessly from backup at {self.BACKUP_PATH}")
        except Exception as e:
            logger.error(f"Failed to restore DB from backup: {e}")

    def _backup_db(self):
        """Back up synchronously, atomically, via sqlite's own backup API.

        Three bugs this replaces (all found 2026-08-04, backup was 0 bytes
        while the live db was 100KB):
          1. it ran in a DAEMON thread — the interpreter kills those at exit,
             so a restart mid-copy truncated the destination;
          2. it wrote straight to BACKUP_PATH, so any failure left a
             half-written file where the good backup used to be;
          3. shutil.copy2 on a live WAL database can capture a torn state —
             sqlite's backup API takes a consistent snapshot instead.
        This is a ~100KB local copy; doing it inline costs milliseconds and
        removes the race entirely.
        """
        tmp = self.BACKUP_PATH.with_suffix(".tmp")
        try:
            self.BACKUP_PATH.parent.mkdir(parents=True, exist_ok=True)
            if not (self.DB_PATH.exists() and self.DB_PATH.stat().st_size > 0):
                return
            tmp.unlink(missing_ok=True)
            dest = sqlite3.connect(str(tmp))
            try:
                with self._lock:
                    self._conn.backup(dest)
            finally:
                dest.close()
            if not self._backup_is_usable(tmp):
                logger.warning("backup snapshot failed validation — keeping the previous backup")
                tmp.unlink(missing_ok=True)
                return
            os.replace(tmp, self.BACKUP_PATH)   # atomic; never a partial file
            logger.info(f"💾 Database backup updated at {self.BACKUP_PATH}")
        except Exception as e:
            logger.warning(f"Failed to back up DB: {e}")
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass

    # ── schema ────────────────────────────────────────────────────────────────
    def _init_db(self):
        with self._lock:
            self._conn.executescript("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    media TEXT DEFAULT "",
                    ts TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS idx_msg_chat ON messages(chat_id, id);

                CREATE TABLE IF NOT EXISTS facts (
                    chat_id INTEGER NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    source TEXT DEFAULT "auto",
                    ts TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (chat_id, key)
                );

                CREATE TABLE IF NOT EXISTS summaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    summary TEXT NOT NULL,
                    msg_end INTEGER DEFAULT 0,
                    ts TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS reactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    emoji TEXT NOT NULL,
                    context TEXT DEFAULT "",
                    ts TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS meta (
                    chat_id INTEGER NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    PRIMARY KEY (chat_id, key)
                );
                CREATE TABLE IF NOT EXISTS schedules (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    cron_expression TEXT NOT NULL,
                    message TEXT NOT NULL,
                    last_run TIMESTAMP DEFAULT NULL,
                    ts TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            self._conn.commit()
        self._migrate()

    def _migrate(self):
        migrations = [
            ("messages",  "media",   "TEXT DEFAULT ''"),
            ("facts",     "source",  "TEXT DEFAULT 'auto'"),
            ("summaries", "msg_end", "INTEGER DEFAULT 0"),
        ]
        for table, col, col_def in migrations:
            existing = [
                row[1] for row in
                self._conn.execute(f"PRAGMA table_info({table})").fetchall()
            ]
            if col not in existing:
                self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {col_def}")
                logger.info(f"DB migration: added {table}.{col}")
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS reactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id INTEGER NOT NULL,
                emoji TEXT NOT NULL,
                context TEXT DEFAULT "",
                ts TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS meta (
                chat_id INTEGER NOT NULL,
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                PRIMARY KEY (chat_id, key)
            );
        """)
        self._conn.commit()

    # ── meta helpers ──────────────────────────────────────────────────────────
    def _meta_get(self, chat_id: int, key: str, default: str = "0") -> str:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM meta WHERE chat_id=? AND key=?", (chat_id, key)
            ).fetchone()
            return row[0] if row else default

    def _meta_set(self, chat_id: int, key: str, value: str):
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO meta (chat_id, key, value) VALUES (?,?,?)",
                (chat_id, key, value)
            )
            self._conn.commit()
        self._backup_db()

    def get_last_user_activity(self, chat_id: int) -> float:
        """Wall-clock epoch seconds of the last user-role message, or
        0.0 if this chat has never sent a user message.

        Used by the memory-layer idle cron (Phase 8) to decide when to
        archive + nudge. 0.0 is a safe sentinel — the cron treats it as
        "no activity ever recorded, treat as ancient".
        """
        raw = self._meta_get(chat_id, "last_user_activity", "0")
        try:
            return float(raw)
        except (TypeError, ValueError):
            return 0.0

    def set_last_user_activity(self, chat_id: int, ts: float) -> None:
        """Override the last-activity timestamp. Used by tests and by
        the migration script when back-filling from old data."""
        self._meta_set(chat_id, "last_user_activity", str(float(ts)))

    # ── messages ──────────────────────────────────────────────────────────────
    def add(self, chat_id: int, role: str, content: str, media: str = "", ts: str = None):
        if not ts:
            from datetime import datetime
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock:
            self._conn.execute(
                "INSERT INTO messages (chat_id, role, content, media, ts) VALUES (?,?,?,?,?)",
                (chat_id, role, content, media, ts)
            )
            self._conn.commit()
        self._backup_db()

        if role == "user":
            count = int(self._meta_get(chat_id, "msg_count", "0")) + 1
            self._meta_set(chat_id, "msg_count", str(count))
            # last_user_activity: wall-clock epoch seconds, used by the
            # memory-layer idle cron (Phase 8) to decide when to archive.
            from time import time as _now
            self._meta_set(chat_id, "last_user_activity", str(_now()))
            if count % self.FACTS_EVERY == 0:
                threading.Thread(
                    target=self._bg_extract_facts, args=(chat_id,), daemon=True
                ).start()
            total = self.count(chat_id)
            if total > self.SUMMARISE_AFTER:
                threading.Thread(
                    target=self._bg_summarise, args=(chat_id,), daemon=True
                ).start()

    def get(self, chat_id: int, limit: int = None) -> List[Dict]:
        n = limit or self.CONTEXT_WINDOW
        with self._lock:
            rows = self._conn.execute(
                "SELECT role, content, ts FROM ("
                " SELECT role, content, ts, id FROM messages"
                " WHERE chat_id=? ORDER BY id DESC LIMIT ?"
                ") ORDER BY id ASC",
                (chat_id, n)
            ).fetchall()
        return [{"role": r[0], "content": f"[{r[2]}] {r[1]}"} for r in rows]

    def count(self, chat_id: int) -> int:
        with self._lock:
            return self._conn.execute(
                "SELECT COUNT(*) FROM messages WHERE chat_id=?", (chat_id,)
            ).fetchone()[0]

    def clear(self, chat_id: int):
        with self._lock:
            for table in ("messages", "summaries", "facts", "reactions", "meta"):
                self._conn.execute(f"DELETE FROM {table} WHERE chat_id=?", (chat_id,))
            self._conn.commit()
        self._backup_db()

    def purge_last_messages(self, chat_id: int, count: int) -> int:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM messages WHERE id IN (SELECT id FROM messages WHERE chat_id=? ORDER BY id DESC LIMIT ?)",
                (chat_id, count)
            )
            self._conn.commit()
            self._backup_db()
            return cur.rowcount or 0

    # ── facts ─────────────────────────────────────────────────────────────────
    def upsert_fact(self, chat_id: int, key: str, value: str, source: str = "auto"):
        key   = key.lower().strip()[:60]
        value = value.strip()[:300]
        if not key or not value:
            return
        with self._lock:
            # Row 4 A: dedup by VALUE, not just key. Key is model-chosen
            # free-form, so key drift across the three writers (this tool,
            # _bg_extract_facts every 8 msgs, the dream loop) let the same
            # fact coexist under different keys. If a near-duplicate VALUE
            # already exists under another key, skip the insert and just
            # refresh its ts so it doesn't decay out. Same key still replaces
            # -- a real correction to the same key lands.
            dup_key = None
            rows = self._conn.execute(
                "SELECT key, value FROM facts WHERE chat_id=?", (chat_id,)
            ).fetchall()
            for k, v in rows:
                if k == key:
                    continue
                if _already_present(v, value):
                    dup_key = k
                    break
            if dup_key is not None:
                self._conn.execute(
                    "UPDATE facts SET ts=CURRENT_TIMESTAMP WHERE chat_id=? AND key=?",
                    (chat_id, dup_key))
                self._conn.commit()
                self._backup_db()
                return
            self._conn.execute(
                "INSERT OR REPLACE INTO facts (chat_id, key, value, source) VALUES (?,?,?,?)",
                (chat_id, key, value, source)
            )
            self._conn.commit()
        self._backup_db()

    def delete_fact(self, chat_id: int, key: str):
        with self._lock:
            self._conn.execute(
                "DELETE FROM facts WHERE chat_id=? AND key=?", (chat_id, key.lower().strip())
            )
            self._conn.commit()
        self._backup_db()

    def get_facts(self, chat_id: int) -> Dict[str, str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT key, value FROM facts WHERE chat_id=? ORDER BY ts DESC",
                (chat_id,)
            ).fetchall()
        return {r[0]: r[1] for r in rows}

    def get_facts_ranked(self, chat_id: int, query: str, limit: int = 20) -> list:
        """Row 4 B: relevance-ranked facts. Mirrors store.relevance_search:
        3*coverage + recency(14-day half-life). The facts table has no FTS, so
        coverage is pure-python token matching and there is no bm25 term.
        Facts per chat are few -> ms. A no-match query returns all by recency
        (coverage is 0 for every fact, recency orders them)."""
        import time as _time
        with self._lock:
            rows = self._conn.execute(
                "SELECT key, value, source, ts FROM facts WHERE chat_id=?",
                (chat_id,)
            ).fetchall()
        if not rows:
            return []
        tokens = _facts_tokenize(query or "")
        now = _time.time()
        scored = []
        for key, value, source, ts in rows:
            text = f"{key} {value}".lower()
            coverage = (sum(1 for t in tokens if t in text) / len(tokens)) if tokens else 0.0
            age_days = max(0.0, (now - _facts_ts_to_epoch(ts)) / 86400.0)
            recency = 0.5 ** (age_days / 14.0)
            score = 3.0 * coverage + 1.0 * recency
            scored.append((score, key, value, source, ts))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [{"key": k, "value": v, "source": s, "ts": t}
                for _, k, v, s, t in scored[:limit]]

    def decay_facts(self, *, max_age_days: int = 60) -> dict:
        """Row 4 C: retire stale AUTO-extracted facts. NEVER touches
        source='agent'/'manual' (user-saved facts are precious). Gated by
        ZARA_FACT_DECAY (default "1" on). Idempotent per calendar day via a
        global meta sentinel (chat_id=0). Returns {"pruned": n}."""
        if os.environ.get("ZARA_FACT_DECAY", "1") != "1":
            return {"pruned": 0, "skipped": "disabled"}
        import datetime as _d
        today = _d.date.today().isoformat()
        if self._meta_get(0, "last_fact_decay_date", "") == today:
            return {"pruned": 0, "skipped": "already_run_today"}
        cutoff = _d.datetime.now() - _d.timedelta(days=max_age_days)
        cutoff_s = cutoff.strftime("%Y-%m-%d %H:%M:%S")
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM facts WHERE source='auto' AND ts < ?",
                (cutoff_s,))
            n = cur.rowcount
            self._conn.commit()
        self._meta_set(0, "last_fact_decay_date", today)
        if n:
            self._backup_db()
        return {"pruned": n}

    def _bg_extract_facts(self, chat_id: int):
        try:
            last_id = int(self._meta_get(chat_id, "last_fact_msg_id", "0"))
            with self._lock:
                rows = self._conn.execute(
                    "SELECT role, content, id FROM messages"
                    " WHERE chat_id=? AND id>? ORDER BY id ASC LIMIT 30",
                    (chat_id, last_id)
                ).fetchall()
            if not rows:
                return
            max_id   = rows[-1][2]
            convo    = "\n".join(f"{r[0]}: {r[1][:200]}" for r in rows)
            existing = self.get_facts(chat_id)
            existing_str = json.dumps(existing, ensure_ascii=False)[:400] if existing else "{}"
            prompt = (
                "Extract NEW or UPDATED concrete facts about the user from this conversation. "
                "Only include facts not already in the existing set, or corrections to them. "
                "Categories: name, occupation, projects, skills, goals, location, schedule, "
                "preferences, mood_today, current_task. "
                f"Existing facts: {existing_str}\n"
                "Reply ONLY with a flat JSON object. If nothing new, reply exactly: {}\n\n"
                + convo
            )
            resp = requests.post(
                OLLAMA_URL,
                json={
                    "model": MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "options": {"temperature": 0.05, "num_ctx": 16384},
                },
                timeout=45,
            )
            import re
            raw = resp.json().get("message", {}).get("content", "{}")
            raw = re.sub(r"```[a-z]*\n?|```", "", raw).strip()
            m   = re.search(r"\{.*\}", raw, re.DOTALL)
            if not m:
                return
            new_facts = json.loads(m.group())
            saved = 0
            for k, v in new_facts.items():
                if k and v and str(v).strip():
                    self.upsert_fact(chat_id, str(k), str(v))
                    saved += 1
            self._meta_set(chat_id, "last_fact_msg_id", str(max_id))
            if saved:
                logger.info(f"Facts: saved {saved} new/updated for chat {chat_id}")
        except Exception as e:
            logger.debug(f"Fact extraction error: {e}")

    # ── summaries ─────────────────────────────────────────────────────────────
    def _bg_summarise(self, chat_id: int):
        try:
            total        = self.count(chat_id)
            to_compress  = total - self.SUMMARISE_KEEP
            if to_compress <= 0:
                return
            with self._lock:
                old_rows = self._conn.execute(
                    "SELECT id, role, content FROM messages WHERE chat_id=?"
                    " ORDER BY id ASC LIMIT ?",
                    (chat_id, to_compress)
                ).fetchall()
            if not old_rows:
                return
            prev_summary = self.get_latest_summary(chat_id)
            convo  = "\n".join(f"{r[1]}: {r[2][:300]}" for r in old_rows)
            prompt = (
                "Write a concise memory summary (max 200 words) of this conversation. "
                "Include: key decisions, topics discussed, tasks completed, important context. "
                "Write in third person. "
                + (f"Previous summary to extend: {prev_summary}\n\n" if prev_summary else "")
                + convo
            )
            resp    = requests.post(
                OLLAMA_URL,
                json={
                    "model": MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "options": {"temperature": 0.2, "num_ctx": 16384},
                },
                timeout=120,
            )
            summary = resp.json().get("message", {}).get("content", "").strip()
            if not summary:
                return
            newest_id = old_rows[-1][0]
            with self._lock:
                self._conn.execute(
                    "INSERT INTO summaries (chat_id, summary, msg_end) VALUES (?,?,?)",
                    (chat_id, summary, newest_id)
                )
                self._conn.execute(
                    "DELETE FROM messages WHERE chat_id=? AND id<=?",
                    (chat_id, newest_id)
                )
                self._conn.commit()
            self._backup_db()
            logger.info(f"Summary: compressed {len(old_rows)} messages for chat {chat_id}")
        except Exception as e:
            logger.debug(f"Summarise error: {e}")

    def get_latest_summary(self, chat_id: int) -> str:
        with self._lock:
            row = self._conn.execute(
                "SELECT summary FROM summaries WHERE chat_id=? ORDER BY id DESC LIMIT 1",
                (chat_id,)
            ).fetchone()
        return row[0] if row else ""

    def save_summary(self, chat_id: int, summary: str, msg_end: int = 0):
        with self._lock:
            self._conn.execute(
                "INSERT INTO summaries (chat_id, summary, msg_end) VALUES (?,?,?)",
                (chat_id, summary, msg_end)
            )
            self._conn.commit()
        self._backup_db()

    # ── reactions ─────────────────────────────────────────────────────────────
    def add_reaction(self, chat_id: int, emoji: str, context: str = ""):
        with self._lock:
            self._conn.execute(
                "INSERT INTO reactions (chat_id, emoji, context) VALUES (?,?,?)",
                (chat_id, emoji, context[:300])
            )
            self._conn.commit()
        self._backup_db()

    def get_recent_reactions(self, chat_id: int, limit: int = 5) -> List[Dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT emoji, context, ts FROM reactions"
                " WHERE chat_id=? ORDER BY id DESC LIMIT ?",
                (chat_id, limit)
            ).fetchall()
        return [{"emoji": r[0], "context": r[1], "ts": r[2]} for r in rows]

    # ── prompt context builder ────────────────────────────────────────────────
    def build_system_suffix(self, chat_id: int) -> str:
        parts = []
        facts = self.get_facts(chat_id)
        if facts:
            lines = ", ".join(f"{k}: {v}" for k, v in list(facts.items())[:12])
            parts.append(f"[User facts — {lines}]")
        summary = self.get_latest_summary(chat_id)
        if summary:
            parts.append(f"[Earlier: {summary[:350]}]")
        reactions = self.get_recent_reactions(chat_id, limit=3)
        if reactions:
            rx = " | ".join(r["emoji"] + ' → "' + r["context"][:40] + '"' for r in reactions)
            parts.append(f"[Reactions: {rx}]")
        return "\n".join(parts)

    def get_summary_context(self, chat_id: int) -> str:
        recent = self.get(chat_id, limit=10)
        if not recent:
            return self.get_latest_summary(chat_id)
        return "\n".join(f"{m['role']}: {m['content'][:80]}" for m in recent)

    # ── Routine Scheduler Helpers ─────────────────────────────────────────────
    def add_schedule(self, chat_id: int, cron_expression: str, message: str) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO schedules (chat_id, cron_expression, message) VALUES (?, ?, ?)",
                (chat_id, cron_expression, message)
            )
            self._conn.commit()
            self._backup_db()
            return cur.lastrowid or 0

    def get_schedules(self) -> List[Dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, chat_id, cron_expression, message, last_run, ts FROM schedules ORDER BY id DESC"
            ).fetchall()
        res = []
        for r in rows:
            res.append({
                "id": r[0],
                "chat_id": r[1],
                "cron_expression": r[2],
                "message": r[3],
                "last_run": r[4],
                "ts": r[5]
            })
        return res

    def delete_schedule(self, schedule_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM schedules WHERE id=?", (schedule_id,))
            self._conn.commit()
            self._backup_db()
            return cur.rowcount > 0

    def update_schedule_last_run(self, schedule_id: int):
        with self._lock:
            self._conn.execute(
                "UPDATE schedules SET last_run = CURRENT_TIMESTAMP WHERE id=?",
                (schedule_id,)
            )
            self._conn.commit()
            self._backup_db()
