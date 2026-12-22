"""memory_layer/memory_enforce.py — deterministic "remember / forget".

The problem: gemma (Zara's voice model) is a weak tool-caller driving ~76 tools,
so when Owner says "remember X" / "forget Y", she often just *acknowledges it in
chat* and never calls ``save_fact`` / ``update_memory_file``. The fact is lost.

The fix mirrors the existing delegation guard in ``gateway.handle_user_message``:
after the turn runs, if the user's message was a clear memory instruction AND no
memory tool fired, we force the write in code. gemma still speaks in her own
voice; this just makes persistence deterministic instead of model-dependent.

Design notes:
  - **Conservative detection.** Only clear leading instructions trigger it
    ("remember ...", "note that ...", "don't forget ...", "forget ...", plus
    Hinglish "yaad rakh ..."). Ordinary chat containing the word mid-sentence
    ("I remember goa", "forget it, let's move on") must NOT fire.
  - **Corrections fold into remember.** "remember Sam is just a friend"
    appends an authoritative line to bootstrap ``explicit.md`` (always injected +
    recall-searchable), which supersedes stale text in context. No separate
    fuzzy "correct" op in v1 — too noisy.
  - Pure functions + a thin ``apply`` — trivially unit-testable and import-safe.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Optional, Literal

# The memory tools gemma *could* have called. If any fired this turn, she
# handled it herself and the guard stays out of the way.
MEMORY_TOOLS = frozenset({"save_fact", "update_memory_file", "remember_fact"})

# Optional leading filler ("hey zara,", "ok", "yaar") before the instruction.
_FILLER = r"(?:hey|ok|okay|zara|sia|please|pls|yaar|bro|arre)[\s,]+"
_LEAD = rf"^\s*(?:{_FILLER})*"

# forget must be followed by SUBSTANTIVE target text — not a dismissive
# "forget it / that / this / about it / everything".
_FORGET_RE = re.compile(
    _LEAD + r"(?:forget|bhool\s*ja(?:o|na)?)\b[\s:,-]*(?:that\s+|about\s+)?(?P<body>.+)$",
    re.IGNORECASE | re.DOTALL,
)
_REMEMBER_RE = re.compile(
    _LEAD + r"(?:remember|note(?:\s+that)?|yaad\s*rakh(?:na|o)?|don'?t\s+forget)"
    r"\b[\s:,-]*(?:that\s+|to\s+)?(?P<body>.+)$",
    re.IGNORECASE | re.DOTALL,
)

# forget bodies that are actually dismissive chat, not a memory op.
_DISMISSIVE = frozenset({"it", "that", "this", "everything", "all", "him", "her", "them"})

_MAX_BODY = 300


@dataclass
class MemoryIntent:
    op: Literal["remember", "forget"]
    body: str


def detect_memory_intent(text: str) -> Optional[MemoryIntent]:
    """Return a MemoryIntent if *text* is a clear memory instruction, else None."""
    if not text or len(text) > 2000:
        return None
    t = text.strip()

    # "don't forget ..." is a REMEMBER, checked before bare "forget".
    if re.match(_LEAD + r"don'?t\s+forget", t, re.IGNORECASE):
        return _mk("remember", _REMEMBER_RE.match(t))

    m = _FORGET_RE.match(t)
    if m:
        intent = _mk("forget", m)
        # drop dismissive "forget it / forget everything / forget it, let's move on"
        if intent:
            first = re.split(r"[\s,.!]+", intent.body.lower(), 1)[0]
            if first in _DISMISSIVE:
                return None
        return intent

    return _mk("remember", _REMEMBER_RE.match(t))


def _mk(op: str, m) -> Optional[MemoryIntent]:
    if not m:
        return None
    body = " ".join((m.group("body") or "").split()).strip(" .,-")
    if len(body) < 3:
        return None
    return MemoryIntent(op=op, body=body[:_MAX_BODY])


def already_handled(tool_calls) -> bool:
    """True if gemma already called a memory tool this turn (guard stays out)."""
    for tc in tool_calls or []:
        name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", None)
        if name in MEMORY_TOOLS:
            return True
    return False


def apply(intent: MemoryIntent, bootstrap_store,
          classify: Optional[Callable[[str], bool]] = None) -> str:
    """Force the write into bootstrap memory. Returns a short log note.
    Never raises — returns an ``[error] ...`` string on failure.

    ``remember`` writes go to ``explicit.md`` (open — fine to surface
    proactively) unless *classify* returns True, in which case they go to
    ``explicit_quiet.md`` (known but never surfaced unprompted). ``forget``
    is tried against both files."""
    if bootstrap_store is None:
        return "[error] no bootstrap_store"
    try:
        if intent.op == "forget":
            ok = bootstrap_store.update_file("explicit.md", "remove", intent.body, "")
            okq = False
            try:
                okq = bootstrap_store.update_file("explicit_quiet.md", "remove", intent.body, "")
            except Exception:
                okq = False
            return f"forget {'ok' if (ok or okq) else 'no-match'}: {intent.body!r}"
        quiet = False
        if classify is not None:
            try:
                quiet = bool(classify(intent.body))
            except Exception:
                quiet = False
        target = "explicit_quiet.md" if quiet else "explicit.md"
        line = f"- {intent.body}"
        ok = bootstrap_store.update_file(target, "add", "", line)
        tier = "quiet" if quiet else "open"
        return f"remember[{tier}] {'ok' if ok else 'blocked'}: {intent.body!r}"
    except Exception as e:  # pragma: no cover - defensive
        return f"[error] {e}"


def classify_quiet(body: str, ollama_url: str, model: str,
                   timeout: float = 20.0) -> bool:
    """True if a remembered fact should be QUIET (known, never surfaced
    unprompted) rather than OPEN (fine in a proactive check-in). Fails
    safe to False (open) on any error — the write must never be lost."""
    import requests
    sys_p = (
        "You classify one remembered fact about Owner as QUIET or OPEN.\n"
        "QUIET = personal or sensitive: a boundary or preference, feelings, "
        "health, relationships, credentials/handles, or anything he would NOT "
        "want a friend to bring up unprompted (e.g. 'I hate surprise calls', "
        "'don\u2019t mention my ex', 'therapy is on Mondays').\n"
        "OPEN = neutral logistics or context a friend could naturally mention "
        "in a check-in (e.g. 'interview Thursday 3pm', 'building a Pi "
        "assistant', 'trip to Goa next week').\n"
        "Answer with EXACTLY one word: QUIET or OPEN."
    )
    try:
        r = requests.post(
            ollama_url,
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": f'Fact: "{body}"'},
                ],
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": 4},
            },
            timeout=timeout,
        )
        out = (r.json().get("message", {}).get("content", "") or "").strip().upper()
        return "QUIET" in out
    except Exception:
        return False
