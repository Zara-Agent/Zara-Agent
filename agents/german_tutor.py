"""
german_tutor.py — Sends Owner a daily German language tip.
Rotates through 5 categories; persists the rotation index across restarts.
"""
import asyncio
import logging
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import requests

from core.config import ALLOWED_CHAT_IDS, DATA_DIR, GERMAN_TIP_HOUR, OLLAMA_URL, MODEL

logger = logging.getLogger(__name__)

# Filled at startup by main.py
telethon_client = None

GERMAN_TIP_CATEGORIES = [
    "Vocabulary",
    "Grammar",
    "Common Phrase",
    "Fun Fact",
    "False Friends",
]

GERMAN_TIP_PROMPTS = {
    "Vocabulary": (
        "Give Owner a useful German vocabulary word for an A1 beginner. "
        "Format exactly like this:\n"
        "🇩🇪 *Tipp des Tages*\n**Vocabulary**\n"
        "Word/Rule: [German word] ([gender if noun]) — [English meaning]\n"
        "Example: [German sentence] → [English translation]\n"
        "Memory hook: [short, fun trick to remember it]"
    ),
    "Grammar": (
        "Teach Owner one simple German grammar rule suitable for A1 beginners. "
        "Format exactly like this:\n"
        "🇩🇪 *Tipp des Tages*\n**Grammar**\n"
        "Word/Rule: [rule name and one-line explanation]\n"
        "Example: [German sentence] → [English translation]\n"
        "Memory hook: [short, fun trick to remember it]"
    ),
    "Common Phrase": (
        "Give Owner one practical everyday German phrase an A1 beginner should know. "
        "Format exactly like this:\n"
        "🇩🇪 *Tipp des Tages*\n**Common Phrase**\n"
        "Word/Rule: [German phrase] — [English meaning]\n"
        "Example: [context sentence in German] → [English translation]\n"
        "Memory hook: [short, fun trick to remember it]"
    ),
    "Fun Fact": (
        "Share an interesting fun fact about the German language or German-speaking culture "
        "that an A1 beginner would enjoy. "
        "Format exactly like this:\n"
        "🇩🇪 *Tipp des Tages*\n**Fun Fact**\n"
        "Word/Rule: [the fun fact in one sentence]\n"
        "Example: [a related German word or phrase] → [English translation]\n"
        "Memory hook: [why this is memorable]"
    ),
    "False Friends": (
        "Teach Owner one German 'false friend' — a word that looks like English but means "
        "something different. A1 beginner level. "
        "Format exactly like this:\n"
        "🇩🇪 *Tipp des Tages*\n**False Friends**\n"
        "Word/Rule: [German word] looks like '[English word]' but actually means '[real meaning]'\n"
        "Example: [German sentence] → [English translation]\n"
        "Memory hook: [short, fun trick to remember it]"
    ),
}


class GermanTutor:
    _INDEX_FILE = Path(DATA_DIR) / "german_tip_index.txt"

    def __init__(self):
        self._session         = requests.Session()
        self._last_sent_date: Optional[str] = None

    # ── index persistence ─────────────────────────────────────────────────────
    def _get_category_index(self) -> int:
        try:
            return int(self._INDEX_FILE.read_text().strip())
        except Exception:
            return 0

    def _save_category_index(self, idx: int):
        try:
            self._INDEX_FILE.parent.mkdir(parents=True, exist_ok=True)
            self._INDEX_FILE.write_text(str(idx))
        except Exception as e:
            logger.warning(f"GermanTutor: couldn't save index: {e}")

    # ── tip generation ────────────────────────────────────────────────────────
    def _generate_tip(self, category: str) -> str:
        prompt = GERMAN_TIP_PROMPTS[category]
        try:
            resp = self._session.post(
                OLLAMA_URL,
                json={
                    "model": MODEL,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "You are a friendly German language tutor teaching an absolute "
                                "beginner (A1 level). Always reply ONLY with the formatted tip, "
                                "no extra commentary."
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                    "stream": False,
                    "think": False,
                    "options": {"temperature": 0.8, "num_ctx": 16384},
                },
                timeout=60,
            )
            return resp.json().get("message", {}).get("content", "").strip()
        except Exception as e:
            logger.error(f"GermanTutor generate error: {e}")
            return ""

    async def _send_tip(self):
        idx      = self._get_category_index()
        category = GERMAN_TIP_CATEGORIES[idx % len(GERMAN_TIP_CATEGORIES)]
        tip      = await asyncio.get_event_loop().run_in_executor(
            None, self._generate_tip, category
        )
        if not tip:
            return
        for chat_id in ALLOWED_CHAT_IDS:
            try:
                entity = await telethon_client.get_entity(chat_id)
                await telethon_client.send_message(entity, tip, parse_mode="md")
                logger.info(f"GermanTutor: sent '{category}' tip to {chat_id}")
            except Exception as e:
                logger.error(f"GermanTutor send error to {chat_id}: {e}")
        self._save_category_index((idx + 1) % len(GERMAN_TIP_CATEGORIES))
        self._last_sent_date = datetime.now().strftime("%Y-%m-%d")

    # ── single-tick (used by cron) ────────────────────────────────────────────
    async def tick(self):
        """One iteration of the German tutor.  Idempotent: if the
        tip was already sent today, this is a no-op.  Otherwise
        generates and sends the next tip in the rotation.  No sleep —
        caller controls cadence (cron @daily at the tip hour).

        Replaces the old `while True: sleep until target time; send`
        pattern.  Crontab @daily at GERMAN_TIP_HOUR fires this once a
        day, the idempotent guard prevents double-sends.
        """
        today_str = datetime.now().strftime("%Y-%m-%d")
        if self._last_sent_date == today_str:
            return  # already sent today
        await self._send_tip()
        # The 1-hour sleep that prevented double-sends in the old loop
        # is now redundant — the next cron fire is 24h away.  But keep
        # a small sleep as belt-and-braces in case cron fires twice
        # close together.
        await asyncio.sleep(60)

    # ── background loop ───────────────────────────────────────────────────────
    async def run(self):
        logger.info(f"GermanTutor: scheduled daily at {GERMAN_TIP_HOUR:02d}:00")
        # Back-compat: if not driven by cron, do the sleep-until-target
        # dance ourselves.  When start_cron() is wired, this run() is
        # no longer called.
        while True:
            now = datetime.now()
            today_str = now.strftime("%Y-%m-%d")

            if self._last_sent_date == today_str:
                tomorrow = (now + timedelta(days=1)).replace(
                    hour=GERMAN_TIP_HOUR, minute=0, second=0, microsecond=0
                )
                await asyncio.sleep((tomorrow - now).total_seconds())
                continue

            target = now.replace(hour=GERMAN_TIP_HOUR, minute=0, second=0, microsecond=0)
            if now < target:
                await asyncio.sleep((target - now).total_seconds())

            await self._send_tip()
            await asyncio.sleep(3600)   # avoid double-send edge case
