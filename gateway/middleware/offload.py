"""Offload oversized tool results to disk instead of letting them eat the
prompt.

The bug this fixes
------------------
Zara's transcript sits at the END of the prompt, so when a turn exceeds
`num_ctx` Ollama drops from the FRONT -- the system prompt and the earliest
history go first, silently. A single big tool result (a long file, a wide
directory listing, a fat API response) could therefore erase her memory of
the conversation without any error anywhere. That is the same silent-failure
shape this codebase keeps producing.

The fix
-------
When a tool result exceeds `threshold_chars`, write the full text to
`<data_dir>/large_tool_results/<name>-<id>.txt` and hand the model a stub
containing a head+tail preview and the path. The model reads the rest with
`read_file(path, offset=..., limit=...)` -- which is why `offset` had to be
added to that skill first; without it the instruction would be unfollowable
and the model would loop on the same head.

The full result is never lost -- it is on disk, and the preview shows both
ends, so "did it work?" is usually answerable from the stub alone.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any, Optional

from . import Middleware, TurnContext

logger = logging.getLogger(__name__)

STUB = """[tool result was {size:,} characters -- too large to inline, so it was saved to disk]

FULL RESULT: {path}

Read more with: read_file(path="{path}", offset=<chars to skip>, limit=<chars to read>)

Preview (head and tail; the middle is omitted):
--- head ---
{head}
--- [{omitted:,} characters omitted] ---
{tail}
--- end ---"""


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(name))[:60] or "tool"


class OffloadMiddleware(Middleware):
    name = "offload"

    def __init__(self, data_dir: Optional[str] = None,
                 threshold_chars: int = 6000,
                 head_chars: int = 1200, tail_chars: int = 600):
        self.threshold = threshold_chars
        self.head = head_chars
        self.tail = tail_chars
        base = data_dir or os.environ.get(
            "AGENT_DATA_DIR", "/opt/zara/.agent_data")
        self.dir = Path(base) / "large_tool_results"

    def after_tool(self, tc: TurnContext, call: Any, content: Any,
                   ok: bool) -> Optional[tuple[Any, bool]]:
        # Only text is worth offloading; a dict/list result is normally
        # small and structured, and rewriting it to a string would change
        # what downstream code sees.
        if not isinstance(content, str) or len(content) <= self.threshold:
            return None
        # A failed call's error text is short and load-bearing -- never
        # hide an error behind a file path.
        if not ok:
            return None

        name = _safe(getattr(call, "name", "tool"))
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            n = 0
            while True:
                path = self.dir / (f"{name}-{tc.rounds}-{n}.txt" if n
                                   else f"{name}-{tc.rounds}.txt")
                if not path.exists():
                    break
                n += 1
            path.write_text(content, encoding="utf-8")
        except Exception as e:
            # Disk full, permissions, whatever -- inlining a big result is
            # far better than losing it. Say so and move on.
            logger.warning("offload: could not write %s result to disk: %s: %s",
                           name, type(e).__name__, e)
            return None

        omitted = len(content) - self.head - self.tail
        stub = STUB.format(
            size=len(content), path=str(path),
            head=content[:self.head], tail=content[-self.tail:],
            omitted=max(omitted, 0))
        logger.info("offload: %s result %d chars -> %s",
                    name, len(content), path)
        tc.meta.setdefault("offloaded", []).append(str(path))
        return stub, ok


__all__ = ["OffloadMiddleware"]
