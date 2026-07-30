"""memory_layer/redact.py — topics that stay in the transcript and never
graduate into permanent memory.

Consolidation's reading window widened a lot on 2026-07-30 (9k chars -> 40k,
200 -> 800 lines/day, and it now reads the *tail* of each day rather than the
head). That is the point of the fix — but it also means things Owner mentioned
in passing months ago are now materially more likely to be distilled into
`bootstrap/` as durable facts about him. He asked for a filter.

Two layers, because they fail differently:

  * line level — matching transcript lines never reach the model, so it cannot
    extract what it never saw. This is the one that actually works.
  * fact level — a backstop for facts the model paraphrased out of surrounding
    context. Weaker (a paraphrase may share no keyword), which is exactly why
    the line filter exists rather than relying on this alone.

Patterns live in `.memory/redact.txt`, one per line, `#` comments ignored.
Plain substrings by default; a line wrapped in `/.../` is a regex. Case
insensitive. A broken regex is skipped with a warning rather than taking the
whole nightly consolidation down with it.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)

_FILENAME = "redact.txt"
_cache: dict[str, tuple[float, list]] = {}

_DEFAULT = """\
# Topics Zara must never write into bootstrap/ (permanent memory).
# One per line. Plain text = substring match. /regex/ = regex. Case-insensitive.
# Lines matching these are dropped before the extractor ever sees them; they
# stay in the day transcripts, they just never become "facts about Owner".
#
# Examples:
#   animepahe
#   /\\b(1337x|nyaa|torrent)\\b/
"""


def _path(memory_dir) -> Path:
    return Path(memory_dir) / _FILENAME


def load_patterns(memory_dir) -> list:
    """Compiled patterns from redact.txt. Creates the file with a commented
    template on first use so it is discoverable."""
    p = _path(memory_dir)
    try:
        mtime = p.stat().st_mtime if p.exists() else 0.0
    except OSError:
        mtime = 0.0
    hit = _cache.get(str(p))
    if hit and hit[0] == mtime:
        return hit[1]

    if not p.exists():
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(_DEFAULT, encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            logger.debug("redact: could not seed %s: %s", p, e)
        _cache[str(p)] = (mtime, [])
        return []

    pats = []
    try:
        for raw in p.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            try:
                if len(line) > 2 and line.startswith("/") and line.endswith("/"):
                    pats.append(re.compile(line[1:-1], re.I))
                else:
                    pats.append(re.compile(re.escape(line), re.I))
            except re.error as e:
                # One bad line must not silently disable every other pattern.
                logger.warning("redact: skipping bad pattern %r (%s)", line, e)
    except Exception as e:  # noqa: BLE001
        logger.warning("redact: could not read %s: %s", p, e)
        return []

    _cache[str(p)] = (mtime, pats)
    if pats:
        logger.info("redact: %d pattern(s) loaded", len(pats))
    return pats


def is_redacted(text: str, patterns) -> bool:
    if not patterns or not text:
        return False
    return any(p.search(text) for p in patterns)


def filter_lines(lines, patterns) -> tuple[list, int]:
    """Drop transcript lines matching any pattern. Returns (kept, dropped)."""
    if not patterns:
        return list(lines), 0
    kept = [ln for ln in lines if not is_redacted(ln, patterns)]
    return kept, len(lines) - len(kept)
