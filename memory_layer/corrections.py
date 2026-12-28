"""memory_layer/corrections.py — retract a stored fact when Owner denies it.

The gap this closes: consolidation writes facts into explicit.md, the
bootstrap snapshot injects them into every system prompt as established
truth, and nothing has ever removed one. So a fact Zara invented is
permanent, and Owner correcting her changes nothing: she apologises and then
asserts it again, because she can still see it in her prompt.

The machinery to remove a fact already existed (BootstrapStore.update_file
with operation="remove"); nothing invoked it. A prompt rule would not hold
-- that is the lesson of the delegation guards -- so this runs in code.

Deliberately conservative. It retracts at most ONE fact per turn, requires
a distinctive shared word between the denial and the fact, and always
reports what it did: a memory that silently edits itself is worse than one
that never forgets.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Optional

logger = logging.getLogger(__name__)

# Owner denying something, in English or Hinglish. Kept tight on purpose:
# a false positive deletes a true fact, which is worse than missing a
# correction (he can always repeat himself).
_DENIAL_RX = re.compile(
    r"(?:"
    r"\bi\s+(?:don'?t|do\s+not|never|no\s+longer)\b"
    r"|\bi'?m\s+not\b"
    r"|\bthat'?s\s+(?:wrong|not\s+right|not\s+true|false)\b"
    r"|\bnot\s+true\b"
    r"|\bmai(?:n)?\s+(?:nhi|nahi|nahin)\b"          # "i don't"
    r"|\bnhi\s+(?:khelta|karta|hai)\b"
    r"|\bkabhi\s+nahi\b"
    r"|\bgalat\s+hai\b"
    r")", re.I)

# Words too common to identify which fact is meant.
_STOP = {
    "owner", "zara", "kuch", "bhi", "even", "sundays", "sunday", "monday",
    "that", "this", "there", "their", "about", "with", "from", "have", "has",
    "does", "doesn", "don", "not", "never", "play", "plays", "khelta", "karta",
    "aur", "haan", "nahi", "nhi", "mai", "main", "toh", "hai", "the", "and",
    "you", "your", "yours", "what", "when", "where", "which", "would", "wrong",
    "true", "false", "right", "anything", "nothing", "really", "actually",
}

_MIN_WORD = 4

# A fact line that is ALREADY a retraction. Denying the same thing a third time
# must not match the very line recording that Owner denied it -- that would
# delete his own correction and let the next consolidation re-derive the
# original invented fact. Case-insensitive on purpose: the recorded negative
# reads "not true", not "NOT".
_IS_NEGATIVE_RX = re.compile(
    r"(?:^-\s*CORRECTED\b|\bnot\s+true\b|\bdoes\s+not\b|\bdoesn'?t\b"
    r"|\bdo\s+not\b|\bdon'?t\b|\bnever\b)", re.I)


def _tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{%d,}" % _MIN_WORD, (text or "").lower())
            if w not in _STOP}


def find_contradicted_fact(user_text: str, facts_block: str) -> Optional[str]:
    """The single fact line `user_text` denies, or None.

    Requires (a) an explicit denial and (b) a distinctive word shared with
    exactly the fact being denied. "i don't play that" shares
    a word with that fact and nothing with the others.
    """
    if not user_text or not facts_block:
        return None
    if user_text.lstrip().startswith("[") or user_text.rstrip().endswith("?"):
        return None   # a photo/system prompt or a question is not a correction
    _m = _DENIAL_RX.search(user_text)
    if not _m:
        return None

    # Only words right around the denial count: "i don't want to go, the office
    # is far" must not retract an unrelated fact that merely mentions "office".
    said = _tokens(user_text[max(0, _m.start() - 40): _m.end() + 50])
    if not said:
        return None

    # Strict: an explicit "that's wrong / not true / galat hai" may match on one
    # shared word (near the denial); a plain "i don't ..." needs two.
    _strong = re.search(r"that'?s\s+(?:wrong|not\s+right|not\s+true|false)|\bnot\s+true\b|\bgalat\s+hai\b|\bjhooth\b",
                        user_text[max(0, _m.start() - 40): _m.end() + 50], re.I)
    scored: list[tuple[int, str]] = []
    for line in facts_block.splitlines():
        stripped = line.strip()
        if not stripped.startswith("- "):
            continue
        # Do not re-retract a fact already written as a negative, or the
        # denial "i don't play that" would match the very line added to
        # record it and delete Owner's own correction.
        if _IS_NEGATIVE_RX.search(stripped):
            continue
        _ft = _tokens(stripped)
        overlap = said & _ft
        # one shared word is enough only when it is ALL he talked about ("i don't play that"), not one word among others ("i don't like office politics")
        if overlap and (len(overlap) >= 2 or _strong or said <= _ft):
            scored.append((len(overlap), stripped))

    if not scored:
        return None
    scored.sort(key=lambda t: -t[0])
    # Ambiguity is not a licence to guess: if two facts match equally well,
    # retracting the wrong one destroys something true.
    if len(scored) > 1 and scored[0][0] == scored[1][0]:
        logger.info("memory correction: %d facts match equally, not guessing",
                    len(scored))
        return None
    return scored[0][1]


def apply_correction(user_text: str, bootstrap, *, today: str = "") -> Optional[dict]:
    """Retract the fact Owner just denied. Returns a report dict or None.

    The retracted fact is replaced by an explicit negative rather than just
    deleted, so the next consolidation pass cannot quietly re-derive it from
    the same old conversation that produced it the first time.
    """
    try:
        facts = bootstrap.read_file("explicit.md") or ""
    except Exception:
        logger.warning("memory correction: could not read explicit.md", exc_info=True)
        return None

    fact = find_contradicted_fact(user_text, facts)
    if not fact:
        return None

    when = f" ({today})" if today else ""
    negative = (f"- CORRECTED{when}: not true — {fact.lstrip('- ').rstrip('.')}. "
                f"Owner said so himself; do not assert this again.")
    try:
        ok = bootstrap.update_file("explicit.md", "replace", fact, negative)
    except Exception:
        logger.exception("memory correction: retraction failed")
        return None
    if not ok:
        logger.warning("memory correction: update_file refused the retraction")
        return None

    logger.info("memory correction: retracted a fact (%d chars)", len(fact))
    try:   # deleted-facts list: every retraction is kept so a wrong one can be put back
        import json, time
        from core.config import DATA_DIR
        with open(os.path.join(str(DATA_DIR), "deleted_facts.jsonl"), "a", encoding="utf-8") as _f:
            _f.write(json.dumps({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "fact": fact,
                                 "said": (user_text or "")[:300]}, ensure_ascii=False) + "\n")
    except Exception:
        logger.warning("memory correction: could not write deleted_facts.jsonl", exc_info=True)
    return {"retracted": fact, "replacement": negative}
