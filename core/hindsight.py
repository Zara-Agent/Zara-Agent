"""
hindsight.py — Hindsight-inspired long-term memory system.
Three operations:
    retain  — extract and store facts/experiences from conversations
    recall  — retrieve relevant memories via keyword search
    reflect — generate insights from stored memories
Storage: SQLite  |  Extraction: Ollama (fast local model)
"""
import logging
import re
import sqlite3
import threading
from pathlib import Path

import requests

from core.config import DATA_DIR, MEMORY_DIR, OLLAMA_URL, MODEL

logger = logging.getLogger(__name__)


class HindsightMemory:
    DB_PATH       = Path(MEMORY_DIR) / "hindsight.db"
    EXTRACT_MODEL = "qwen2.5:0.5b"
    REFLECT_MODEL = MODEL
    RETAIN_EVERY  = 5
    REFLECT_EVERY = 20

    def __init__(self):
        self._conn = sqlite3.connect(str(self.DB_PATH), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self):
        with self._lock:
            self._conn.executescript("""
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    bank_id TEXT NOT NULL,
                    type TEXT NOT NULL DEFAULT 'experience',
                    content TEXT NOT NULL,
                    context TEXT DEFAULT '',
                    keywords TEXT DEFAULT '',
                    ts TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS idx_mem_bank ON memories(bank_id);

                CREATE TABLE IF NOT EXISTS mental_models (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    bank_id TEXT NOT NULL,
                    model TEXT NOT NULL,
                    ts TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS hindsight_meta (
                    bank_id TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    PRIMARY KEY (bank_id, key)
                );
            """)
            self._conn.commit()

    # ── retain ────────────────────────────────────────────────────────────────
    def retain(self, bank_id: str, content: str, context: str = "", mem_type: str = "experience"):
        keywords = self._extract_keywords(content)
        with self._lock:
            self._conn.execute(
                "INSERT INTO memories (bank_id, type, content, context, keywords) VALUES (?,?,?,?,?)",
                (bank_id, mem_type, content[:1000], context[:200], keywords)
            )
            count = int(self._meta_get(bank_id, "retain_count", "0")) + 1
            self._meta_set(bank_id, "retain_count", str(count))
            self._conn.commit()

        if count % self.REFLECT_EVERY == 0:
            threading.Thread(target=self._bg_reflect, args=(bank_id,), daemon=True).start()

    def retain_from_conversation(self, bank_id: str, user_msg: str, agent_msg: str):
        """Extract and retain key info from a conversation turn (background)."""
        def _bg():
            try:
                prompt = (
                    "Extract the most important facts, preferences, decisions, or experiences "
                    "from this conversation. Be concise. If nothing notable, reply with SKIP.\n\n"
                    f"User: {user_msg[:400]}\nAgent: {agent_msg[:400]}"
                )
                resp = requests.post(
                    OLLAMA_URL,
                    json={
                        "model": self.EXTRACT_MODEL,
                        "messages": [{"role": "user", "content": prompt}],
                        "stream": False,
                        "think": False,
                        "options": {"temperature": 0.2, "num_ctx": 16384},
                    },
                    timeout=20,
                )
                extracted = resp.json().get("message", {}).get("content", "").strip()
                if extracted and extracted.upper() != "SKIP" and len(extracted) > 10:
                    self.retain(bank_id, extracted, context="conversation")
                    logger.debug(f"Hindsight retained: {extracted[:60]}")
            except Exception as e:
                logger.debug(f"Hindsight retain_from_conversation error: {e}")

        threading.Thread(target=_bg, daemon=True).start()

    # ── recall ────────────────────────────────────────────────────────────────
    def recall(self, bank_id: str, query: str, limit: int = 5) -> str:
        STOPWORDS = {
            'the','a','an','is','are','was','were','i','you','he','she','it',
            'we','they','my','your','his','her','our','their','what','how',
            'when','where','why','who','do','did','have','has','had','will',
            'would','could','should','can','may','might','shall'
        }
        query_words = set(re.findall(r'\w+', query.lower())) - STOPWORDS

        with self._lock:
            rows = self._conn.execute(
                "SELECT content, context, keywords, ts FROM memories "
                "WHERE bank_id=? ORDER BY id DESC LIMIT 200",
                (bank_id,)
            ).fetchall()

        if not rows:
            return ""

        scored = []
        for content, context, keywords, ts in rows:
            text  = (content + " " + keywords).lower()
            score = sum(1 for w in query_words if w in text)
            if score > 0:
                scored.append((score, content, ts))

        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[:limit] or [(0, r[0], r[3]) for r in rows[:limit]]
        return "\n".join(f"[{ts[:10]}] {content[:200]}" for _, content, ts in top)

    # ── reflect ───────────────────────────────────────────────────────────────
    def reflect(self, bank_id: str, query: str) -> str:
        with self._lock:
            rows = self._conn.execute(
                "SELECT content FROM memories WHERE bank_id=? ORDER BY id DESC LIMIT 50",
                (bank_id,)
            ).fetchall()
            model_rows = self._conn.execute(
                "SELECT model FROM mental_models WHERE bank_id=? ORDER BY id DESC LIMIT 3",
                (bank_id,)
            ).fetchall()

        if not rows:
            return "No memories stored yet."

        memories_text = "\n".join(f"- {r[0][:150]}" for r in rows)
        models_text   = "\n".join(r[0][:200] for r in model_rows)
        prompt = (
            f"Based on these memories about Owner, answer this question with deep insight:\n"
            f"Question: {query}\n\nMemories:\n{memories_text}\n"
        )
        if models_text:
            prompt += f"\nPrevious mental models:\n{models_text}\n"

        try:
            resp = requests.post(
                OLLAMA_URL,
                json={
                    "model": self.REFLECT_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "options": {"temperature": 0.7, "num_ctx": 16384},
                },
                timeout=120,
            )
            return resp.json().get("message", {}).get("content", "").strip()
        except Exception as e:
            return f"Reflection failed: {e}"

    def _bg_reflect(self, bank_id: str):
        try:
            with self._lock:
                rows = self._conn.execute(
                    "SELECT content FROM memories WHERE bank_id=? ORDER BY id DESC LIMIT 30",
                    (bank_id,)
                ).fetchall()
            if not rows:
                return
            memories_text = "\n".join(f"- {r[0][:100]}" for r in rows)
            prompt = (
                "Based on these memories, write 3 short insights about this person's "
                "patterns, preferences, and behaviors. Be specific and useful for an AI assistant.\n"
                f"Memories:\n{memories_text}"
            )
            resp = requests.post(
                OLLAMA_URL,
                json={
                    "model": self.EXTRACT_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "think": False,
                    "options": {"temperature": 0.5, "num_ctx": 16384},
                },
                timeout=30,
            )
            model_text = resp.json().get("message", {}).get("content", "").strip()
            if model_text:
                with self._lock:
                    self._conn.execute(
                        "INSERT INTO mental_models (bank_id, model) VALUES (?,?)",
                        (bank_id, model_text[:500])
                    )
                    self._conn.commit()
                logger.info(f"Hindsight: new mental model generated for {bank_id}")
        except Exception as e:
            logger.debug(f"Hindsight _bg_reflect error: {e}")

    # ── helpers ───────────────────────────────────────────────────────────────
    def _extract_keywords(self, text: str) -> str:
        stopwords = {
            'that','this','with','from','have','been','will','would',
            'could','should','about','their','there','here','when',
            'what','which','then','than','them','they','were','also'
        }
        words    = re.findall(r'\b[a-zA-Z]{4,}\b', text.lower())
        keywords = [w for w in words if w not in stopwords]
        return " ".join(dict.fromkeys(keywords))[:300]

    def _meta_get(self, bank_id: str, key: str, default: str = "0") -> str:
        row = self._conn.execute(
            "SELECT value FROM hindsight_meta WHERE bank_id=? AND key=?",
            (bank_id, key)
        ).fetchone()
        return row[0] if row else default

    def _meta_set(self, bank_id: str, key: str, value: str):
        self._conn.execute(
            "INSERT OR REPLACE INTO hindsight_meta (bank_id, key, value) VALUES (?,?,?)",
            (bank_id, key, value)
        )
        self._conn.commit()

    def count(self, bank_id: str) -> int:
        with self._lock:
            return self._conn.execute(
                "SELECT COUNT(*) FROM memories WHERE bank_id=?", (bank_id,)
            ).fetchone()[0]

    def get_mental_models(self, bank_id: str) -> str:
        with self._lock:
            rows = self._conn.execute(
                "SELECT model FROM mental_models WHERE bank_id=? ORDER BY id DESC LIMIT 2",
                (bank_id,)
            ).fetchall()
        return "\n".join(r[0] for r in rows)
