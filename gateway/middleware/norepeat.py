"""Stop recommendation answers from recycling the same handful of titles.

The bug
-------
`.memory/bootstrap/explicit.md` records "anime he enjoys: <7 titles>". That
line is in every prompt, so when Owner asks for a recommendation the model
takes the path of least resistance and recites it back -- recommending him
things he told her he already watches. Meanwhile `anime_recommend` (AniList's
real recommendation graph, always_on) went uncalled for over a day.

Relabelling the memory line helps but is weak on its own: this codebase has
already learned that instructions buried in prompt *data* get sailed past,
and that the last message before generation is what actually gets obeyed
(see AgentLoop._enforce_failure_honesty, same lesson).

The fix
-------
When the current message reads as a recommendation request, append an
explicit directive as the final user message: call the tool, and do not
re-suggest anything already watched or already suggested recently.

"Recently suggested" is read from her own conversation index rather than a
new store, so it stays true even across restarts, and is cached so a chatty
turn does not hammer sqlite.
"""

from __future__ import annotations

import logging
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Optional

from core.group_chat import girl_chat_on

from . import Middleware, TurnContext

logger = logging.getLogger(__name__)

_ASK = re.compile(
    r"\b(recommend|recommendation|suggest|suggestion|kya dekh|kuch batao|"
    r"what should i (watch|read)|anything (good|new) to (watch|read)|"
    r"koi acch?a|naya kuch|something new)\b", re.I)
_TOPIC = re.compile(r"\b(anime|manga|show|series|movie|watch|read|dekh|padh)\b",
                    re.I)

DIRECTIVE = (
    "[instruction for this reply only] He is asking for a recommendation. "
    "Call the anime_recommend / anime_discover / manga_lookup tool and base "
    "your answer on what it returns — do not answer from memory. "
    "Do NOT suggest anything on this list, he has already seen it: {seen}. "
    "If the tool fails, say so plainly instead of naming titles from memory.")


class NoRepeatMiddleware(Middleware):
    name = "norepeat"

    def __init__(self, memory_dir: Optional[str] = None,
                 index_path: Optional[str] = None,
                 cache_ttl: int = 300, lookback_turns: int = 300):
        base = memory_dir or os.environ.get(
            "ZARA_MEMORY_ROOT", "/opt/zara/.memory")
        self.explicit = Path(base) / "bootstrap" / "explicit.md"
        self.index = Path(index_path or (Path(base) / "index.sqlite"))
        self.cache_ttl = cache_ttl
        self.lookback = lookback_turns
        self._cache: tuple[float, list[str]] = (0.0, [])

    # -- sources of "already seen" ------------------------------------
    def _from_memory(self) -> list[str]:
        try:
            text = self.explicit.read_text(encoding="utf-8")
        except Exception:
            return []
        out: list[str] = []
        for line in text.splitlines():
            if "ALREADY WATCHED" in line or "ALREADY READ" in line:
                tail = line.split("):", 1)[-1] if "):" in line else line
                tail = re.sub(r"\(as of [^)]*\)", "", tail)
                out += [t.strip(" .-") for t in tail.split(",") if t.strip()]
        # Drop a trailing parenthetical that is clearly a NOTE rather than
        # part of the title: "(WorldEnd)" is an alt title and stays,
        # "(appreciates caring characters)" is commentary and goes.
        cleaned = []
        for t in out:
            m = re.search(r"\s*\(([^)]{16,})\)\s*$", t)
            if m and " " in m.group(1):
                t = t[:m.start()].strip()
            cleaned.append(t)
        return [t for t in cleaned if 2 < len(t) < 80]

    def _from_recent_replies(self, known: list[str]) -> list[str]:
        """Which of the known titles has she said lately? Cheap substring
        match against her own indexed replies -- no NLP, no new store."""
        if not known or not self.index.exists():
            return []
        try:
            con = sqlite3.connect(f"file:{self.index}?mode=ro", uri=True,
                                  timeout=2.0)
            rows = con.execute(
                "SELECT f.content FROM turns t JOIN turns_fts f "
                "ON f.rowid = t.id WHERE t.role='assistant' "
                "ORDER BY t.ts_iso DESC LIMIT ?", (self.lookback,)).fetchall()
            con.close()
        except Exception as e:
            logger.debug("norepeat: index read failed: %s", e)
            return []
        blob = " ".join((r[0] or "") for r in rows).lower()
        return [t for t in known if t.lower()[:20] in blob]

    def _seen(self) -> list[str]:
        now = time.time()
        ts, cached = self._cache
        if cached and now - ts < self.cache_ttl:
            return cached
        known = self._from_memory()
        seen = list(dict.fromkeys(known + self._from_recent_replies(known)))
        self._cache = (now, seen)
        return seen

    # -- hook ---------------------------------------------------------
    def before_model(self, tc: TurnContext) -> None:
        # Only on the first round: once tools have run, the directive has
        # served its purpose and repeating it just wastes context.
        if tc.rounds != 1 or not tc.messages:
            return
        if girl_chat_on(tc.session):   # the seen list is Zara's memory
            return
        last = tc.messages[-1]
        text = getattr(last, "content", "")
        if not isinstance(text, str) or type(last).__name__ != "UserMessage":
            return
        if not (_ASK.search(text) and _TOPIC.search(text)):
            return
        seen = self._seen()
        if not seen:
            return
        try:
            tc.messages.append(type(last)(
                content=DIRECTIVE.format(seen=", ".join(seen[:20]))))
            tc.meta["norepeat"] = len(seen)
            logger.info("norepeat: recommendation request — steering off %d "
                        "already-seen title(s) (chat=%s)", len(seen), tc.chat_id)
        except Exception as e:
            logger.warning("norepeat: could not inject directive: %s", e)


__all__ = ["NoRepeatMiddleware"]
