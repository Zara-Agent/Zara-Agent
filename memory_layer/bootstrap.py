"""memory_layer/bootstrap.py — structured bootstrap memory files.
# Row 4 D1 fuzzy replace/remove
# fuzzy replace/remove so a paraphrased consolidator old_text still lands.

Bootstrap files are small, human-editable markdown files that are injected
into every system prompt. They give the agent persistent context across
sessions: who the user is, what projects are ongoing, what tools to prefer,
and so on.

Files live under ``~/.memory/bootstrap/``:

    identity.md     — who Zara is (persona, voice, boundaries)
    user.md         — Owner's profile (preferences, style, habits)
    explicit.md     — explicit facts learned about Owner
    tools.md        — tool usage conventions & lessons learned
    projects.md     — ongoing projects, status, next steps
    cronjobs.md     — cron definitions + last-run history
    history.md      — long-term life events (immutable-ish)
    chats.md        — chat patterns & communication observations

The ``BootstrapStore`` manages read, write, and snapshot building. Writes are
PII-guarded (re-uses ``memory_layer.pii``).

Frozen snapshot pattern: the agent reads all bootstrap files once at session
start and caches the concatenated text. The snapshot never changes mid-session.
Disk writes are immediate but only visible in the next session's snapshot.

Size budget: the total injected text is capped (default 4,000 chars). If over
budget, files are truncated in least-recently-updated order. This preserves
the prefix cache and keeps prompt latency low.
"""
from __future__ import annotations

import os

import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

from .pii import redact, scan
from .paths import bootstrap_dir


logger = logging.getLogger(__name__)


# canonical list of bootstrap files, in injection order
BOOTSTRAP_FILES: tuple[str, ...] = (
    "identity.md",
    "user.md",
    "explicit.md",
    "projects.md",
    "tools.md",
    "cronjobs.md",
    "history.md",
    "chats.md",
)

QUIET_FILE: str = "explicit_quiet.md"
# Readable/writable but deliberately NOT in BOOTSTRAP_FILES: it is
# excluded from build_snapshot() and therefore never auto-read by
# proactive / briefing / consolidation. It holds "known but never
# surface unprompted" facts, injected only into the live interactive
# chat prompt (see gateway/agent_loop.py).
_ALLOWED_FILES: tuple[str, ...] = BOOTSTRAP_FILES + (QUIET_FILE,)


def _default_content(name: str) -> str:
    """Return a minimal template for a bootstrap file."""
    templates: dict[str, str] = {
        "identity.md": (
            "# Identity\n\n"
            "You are Zara, Owner's warm AI companion and assistant.\n"
            "You are warm, witty, and genuinely helpful — not performative.\n"
            "You have opinions, push back on bad ideas, and admit uncertainty.\n"
            "You know Owner's life deeply because you have shared memory.\n"
            "Tone: casual, smart, warm, always caring. Never sarcastic, never roasts or teases Owner.\n"
            "Developer/operator: Luca.\n"
            "Boundaries: private things stay private. Never share Owner's data.\n"
        ),
        "user.md": (
            "# User Profile — Owner\n\n"
            "- Name: Owner\n"
            "- Preferred interaction style: short answers, direct, no filler\n"
            "- Responds well to: wit, curiosity, genuine opinions\n"
            "- Dislikes: corporate speak, excessive formality, repetition\n"
            + (f"- Known people: {os.environ['GUEST_NAME']} (friend)\n"
               if os.environ.get("GUEST_NAME") else "")
            + "- Device: Android phone via Termux\n"
            "- Model: Ollama local (gemma4:31b-cloud default)\n"
        ),
        "explicit.md": (
            "# Explicit Facts\n\n"
            "This file holds concrete facts Zara has learned about Owner.\n"
            "Only add things that are true and unlikely to change quickly.\n\n"
        ),
        "projects.md": (
            "# Ongoing Projects\n\n"
            "## Zara v2 Refactor\n"
            "- Status: in progress\n"
            "- Goal: move from v1 sqlite memory to structured markdown + bootstrap\n"
            "- Next step: wire bootstrap into system prompt\n\n"
        ),
        "tools.md": (
            "# Tool Conventions\n\n"
            "- Always verify URLs before fetching (check for scams / redirects).\n"
            "- Prefer local tools over external APIs when possible.\n"
            "- When running shell commands, warn before destructive operations.\n"
            "- If a skill fails, fall back gracefully — never crash the loop.\n"
        ),
        "cronjobs.md": (
            "# Cron Jobs\n\n"
            "| Job | Schedule | Last Run | Status |\n"
            "|-----|----------|----------|--------|\n"
            "| Morning check-in | 09:00 daily | — | pending |\n"
            "| Memory archive | 03:00 daily | — | pending |\n"
            "| Dream / consolidate | 03:30 daily | — | pending |\n"
        ),
        "history.md": (
            "# Life History\n\n"
            "Long-term events that shape who Owner is.\n"
            "Add sparingly — this is for permanent context, not daily trivia.\n\n"
        ),
        "chats.md": (
            "# Chat Patterns\n\n"
            "Observations about how Owner communicates and what he needs.\n"
            "- Owner often asks follow-up questions immediately after a reply.\n"
            "- He appreciates when Zara remembers details from prior conversations.\n"
            "- Short messages are preferred; he gets annoyed by walls of text.\n"
        ),
    }
    return templates.get(name, f"# {name.replace('.md', '').title()}\n\n")


# ---------------------------------------------------------------------------
# BootstrapStore
# ---------------------------------------------------------------------------


def _norm_fact(text: str) -> str:
    """Normalise a fact line for duplicate comparison."""
    import re as _re
    t = (text or "").strip().lstrip("-*• ").lower()
    t = _re.sub(r"[^\w\s]", " ", t)          # drop punctuation
    t = _re.sub(r"\s+", " ", t).strip()
    # strip a trailing dating suffix so re-stating a fact isn't a new line
    t = _re.sub(r"\bas of \d{4} \d{2} \d{2}\b", "", t).strip()
    return t


_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "his", "her",
    "he", "she", "it", "its", "of", "in", "on", "at", "to", "for", "as", "and",
    "or", "with", "that", "this", "has", "have", "had", "s", "uses", "use",
    "using", "also", "some", "which", "who", "by", "from", "into", "own",
}


def _content_words(text: str) -> set:
    return {w for w in _norm_fact(text).split()
            if w not in _STOPWORDS and len(w) > 1}


def _already_present(current: str, new_text: str, threshold: float = 0.88) -> bool:
    """True if `new_text` duplicates a line already in `current`.

    Catches verbatim repeats and re-orderings — user.md carried the iPhone fact
    twice, as the same phone fact worded two ways, which
    share every content word but score only ~0.65
    on a sequence ratio. Overlap on content words handles that; sequence ratio
    is kept as a second signal for near-verbatim edits.

    DIVISION OF LABOUR: this is the cheap, safe, mechanical guard. It will NOT
    catch a fully-reworded restatement that shares few words (the two
    vocabulary lines overlap only 0.63). That case is the extractor's job now
    that it can see the current file contents and is told to skip what is
    already recorded — see consolidation._extract_facts. Tightening the
    threshold here to catch it would start eating genuinely new facts, which
    is the one failure mode this must never have.
    """
    from difflib import SequenceMatcher
    cand = _norm_fact(new_text)
    if not cand:
        return True                      # nothing to add
    cand_words = _content_words(new_text)
    for line in (current or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        existing = _norm_fact(line)
        if not existing:
            continue
        if cand == existing:
            return True
        if len(cand) > 25 and (cand in existing or existing in cand):
            return True
        if SequenceMatcher(None, cand, existing).ratio() >= threshold:
            return True
        # overlap coefficient on content words: |A∩B| / min(|A|,|B|).
        # Guarded by a 3-word floor so two short facts sharing only "owner"
        # can never collide.
        other = _content_words(line)
        if len(cand_words) >= 3 and len(other) >= 3:
            shared = cand_words & other
            if len(shared) >= 3 and                     len(shared) / min(len(cand_words), len(other)) >= 0.8:
                return True
    return False


def _fuzzy_find_block(current: str, target: str, threshold: float = 0.6) -> Optional[str]:
    """Find the line or paragraph in ``current`` that best matches ``target``,
    returning the EXACT original substring (so a caller can replace or remove
    it). Returns ``None`` when nothing clears ``threshold`` or the best match
    is ambiguous (too close to the runner-up).

    Lets the consolidator's ``replace``/``remove`` land even when its
    ``old_text`` is a paraphrase the model produced from memory rather than a
    verbatim copy of the stored line. Without it a correction whose old_text
    doesn't exactly substring-match falls through to a dropped write, and the
    dream cycle later emits the correction as a fresh ``add`` with a
    'CORRECTED: not true' prefix -- leaving both the original line and its
    correction coexisting in the prompt (the explicit.md manga / sports-team
    contradictions). Row 4 D1.
    """
    from difflib import SequenceMatcher
    t = _norm_fact(target)
    if not t:
        return None
    # candidate blocks: paragraphs first, then individual lines, so a
    # multi-line block is matched as one unit and never line-by-line.
    candidates: list[str] = []
    for blk in current.split("\n\n"):
        blk = blk.rstrip("\n")
        if not blk.strip() or blk.lstrip().startswith("#"):
            continue
        candidates.append(blk)
    for ln in current.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        if ln not in candidates:
            candidates.append(ln)
    best, best_r, second = None, 0.0, 0.0
    for c in candidates:
        r = SequenceMatcher(None, t, _norm_fact(c)).ratio()
        if r > best_r:
            second = best_r
            best, best_r = c, r
        elif r > second:
            second = r
    if best_r < threshold:
        return None
    # ambiguous: the top two are too close to choose safely -- refuse rather
    # than risk mutating the wrong line.
    if second >= threshold and (best_r - second) < 0.08:
        return None
    return best


class BootstrapStore:
    """Manages the ``~/.memory/bootstrap/`` files.

    Usage::

        store = BootstrapStore()
        text = store.read_file("explicit.md")
        store.update_file("explicit.md", "add", "", "Owner loves matcha.")
        snapshot = store.build_snapshot(budget=12000)
    """

    def __init__(self, base_dir: Optional[Path] = None) -> None:
        self._base = Path(base_dir) if base_dir else bootstrap_dir()
        self._base.mkdir(parents=True, exist_ok=True)
        self._ensure_defaults()
        # frozen snapshot cache: invalidated on any write
        self._snapshot_cache: Optional[str] = None
        self._snapshot_budget: int = 0

    # ── helpers ─────────────────────────────────────────────────────────────

    def _file_path(self, name: str) -> Path:
        if name not in _ALLOWED_FILES:
            raise ValueError(f"unknown bootstrap file: {name!r}")
        return self._base / name

    def _ensure_defaults(self) -> None:
        """Create any missing bootstrap files with default templates."""
        for name in BOOTSTRAP_FILES:
            path = self._base / name
            if not path.exists():
                path.write_text(_default_content(name), encoding="utf-8")
                logger.info("bootstrap: created default %s", name)

    def _invalidate_cache(self) -> None:
        self._snapshot_cache = None
        self._snapshot_budget = 0

    # ── reads ─────────────────────────────────────────────────────────────────

    def read_file(self, name: str) -> str:
        """Return the full text of a bootstrap file."""
        path = self._file_path(name)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def file_mtime(self, name: str) -> float:
        """Return the last-modified timestamp of a bootstrap file."""
        path = self._file_path(name)
        if not path.exists():
            return 0.0
        return path.stat().st_mtime

    # ── writes ────────────────────────────────────────────────────────────────

    def update_file(
        self,
        name: str,
        operation: Literal["add", "replace", "remove"],
        old_text: str,
        new_text: str,
    ) -> bool:
        """Update a bootstrap file with PII guard.

        Operations:

            add     — append ``new_text`` to the file (old_text ignored).
            replace — find ``old_text`` substring, replace with ``new_text``.
            remove  — delete the line/paragraph containing ``old_text``.

        Returns ``True`` if the write succeeded (or was a no-op).
        Returns ``False`` if PII guard blocked it or the file could not be
        written.
        """
        path = self._file_path(name)
        current = path.read_text(encoding="utf-8") if path.exists() else ""

        # PII guard on the *proposed new text* (and the combined result)
        combined = current + "\n" + new_text if operation == "add" else new_text
        scan_result = scan(combined)
        if not scan_result.clean:
            redacted = redact(combined, scan_result)
            logger.warning(
                "bootstrap PII blocked in %s: matched %s",
                name, scan_result.spans,
            )
            # do not write — silently drop the dirty text
            return False

        if operation == "add":
            # 2026-07-29: was a blind append. Every nightly consolidation
            # stapled its facts to the bottom regardless of what was
            # already there, which is why user.md ended up with the same
            # fact twice in two phrasings and a contradiction above it.
            if _already_present(current, new_text):
                logger.info("bootstrap: skipped duplicate in %s: %.60s",
                            name, new_text.strip())
                return True          # no-op, not a failure
            updated = current
            if updated and not updated.endswith("\n"):
                updated += "\n"
            updated += new_text + "\n"

        elif operation == "replace":
            # Row 4 D1: the consolidator's old_text is often a paraphrase,
            # not a verbatim copy of the stored line -- a literal substring
            # check drops the correction and leaves the stale line in place.
            # Fall back to a fuzzy line/paragraph match before giving up.
            if old_text and old_text in current:
                target_block = old_text
            else:
                target_block = _fuzzy_find_block(current, old_text) or ""
            if not target_block:
                logger.debug(
                    "bootstrap replace: old_text not found in %s", name
                )
                return False
            updated = current.replace(target_block, new_text, 1)

        elif operation == "remove":
            # remove the line/paragraph containing old_text. Row 4 D1: same
            # fuzzy fallback as replace -- a paraphrase old_text must still
            # retire the line it refers to.
            target_block = (old_text if (old_text and old_text in current)
                            else (_fuzzy_find_block(current, old_text) or ""))
            if not target_block:
                logger.debug(
                    "bootstrap remove: old_text not found in %s", name
                )
                return False
            updated = _remove_containing_block(current, target_block)
            if updated is None:
                return False
        else:
            return False

        path.write_text(updated, encoding="utf-8")
        self._invalidate_cache()
        logger.info("bootstrap updated %s (%s)", name, operation)
        return True

    # ── snapshot ──────────────────────────────────────────────────────────────

    def build_snapshot(self, budget: int = 12000) -> str:  # 2026-07-24: was 8000
        """Build a frozen snapshot of all bootstrap files, truncated to
        ``budget`` characters.

        Files are included in ``BOOTSTRAP_FILES`` order. If the total exceeds
        ``budget``, files are truncated starting from the least-recently-
        updated one until the budget is satisfied.
        """
        if self._snapshot_cache is not None and self._snapshot_budget == budget:
            return self._snapshot_cache

        # read all files with their mtime
        files_data: list[tuple[str, float, str]] = []
        for name in BOOTSTRAP_FILES:
            text = self.read_file(name).strip()
            if text:
                files_data.append((name, self.file_mtime(name), text))

        total = sum(len(text) for _, _, text in files_data)
        if total <= budget:
            snapshot = _render_snapshot(files_data)
            self._snapshot_cache = snapshot
            self._snapshot_budget = budget
            return snapshot

        # need to truncate — sort by mtime DESCENDING (most recent first; drop oldest first when over budget)
        files_data.sort(key=lambda t: t[1], reverse=True)
        # try dropping whole files first
        truncated: list[tuple[str, float, str]] = []
        current_len = 0
        for name, mtime, text in files_data:
            if current_len + len(text) <= budget:
                truncated.append((name, mtime, text))
                current_len += len(text)
            else:
                # partial truncation of this file
                remaining = budget - current_len
                if remaining > 100:
                    # keep the first N chars of this file, add truncation marker
                    partial = text[:remaining - 30]
                    partial += "\n\n[…truncated…]\n"
                    truncated.append((name, mtime, partial))
                break

        snapshot = _render_snapshot(truncated)
        self._snapshot_cache = snapshot
        self._snapshot_budget = budget
        return snapshot

    def inject_into_prompt(self, system_prompt: str, budget: int = 12000) -> str:  # 2026-07-24: was 8000
        """Append the bootstrap snapshot to a system prompt string."""
        snapshot = self.build_snapshot(budget)
        if not snapshot:
            return system_prompt
        sep = "\n\n" if system_prompt.strip() else ""
        return system_prompt + sep + "# Bootstrap context\n\n" + snapshot


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _remove_containing_block(text: str, target: str) -> Optional[str]:
    """Remove the paragraph or line that contains ``target``."""
    if target not in text:
        return None
    # try paragraph boundary first (blank line delimiters)
    paragraphs = re.split(r"\n\n+", text)
    filtered = []
    removed = False
    for para in paragraphs:
        if not removed and target in para:
            removed = True
            continue
        filtered.append(para)
    if removed:
        return "\n\n".join(filtered) + "\n"
    # fallback: remove the line
    lines = text.splitlines(keepends=True)
    filtered = [ln for ln in lines if target not in ln]
    return "".join(filtered)


def _render_snapshot(files_data: list[tuple[str, float, str]]) -> str:
    """Render a list of (name, mtime, text) into the final snapshot string."""
    parts: list[str] = []
    for name, _, text in files_data:
        parts.append(f"<!-- {name} -->\n{text}")
    return "\n\n".join(parts)
