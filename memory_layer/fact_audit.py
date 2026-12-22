"""memory_layer/fact_audit.py — check stored facts against the transcripts.

Every fact in explicit.md was written by the old consolidation path, which
handed the extractor anonymous quotes with the speaker headings stripped.
Two of those facts turned out to be invented -- a hobby and a sports team, the latter lifted from Zara's own
figure of speech. Both were caught only because Owner happened to notice.

Now that transcript lines carry speakers, support is checkable: for each
fact, find the lines that could have produced it and see who said them.

This REPORTS. It does not edit. A fact with no support is not proven false
-- the transcripts start 2026-06-06 and Owner may simply have said it
before that, or in person. Deleting on that basis would destroy true facts,
which is the failure this whole effort is trying to avoid.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .consolidation import _label_speakers

# Words too common to tie a fact to a particular line.
_STOP = {
    "owner", "zara", "the", "and", "his", "her", "has", "have", "had", "not",
    "for", "with", "from", "that", "this", "they", "them", "there", "their",
    "was", "were", "are", "you", "your", "about", "into", "over", "after",
    "before", "when", "while", "does", "did", "just", "also", "only", "some",
    "any", "all", "one", "two", "new", "old", "now", "day", "days", "time",
    "like", "likes", "want", "wants", "know", "knows", "use", "uses", "used",
    "get", "gets", "got", "can", "will", "would", "should", "could", "already",
    "corrected", "true", "false", "again", "himself", "said", "call", "back",
}

_MIN_WORD = 4


def _tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{%d,}" % _MIN_WORD, (text or "").lower())
            if w not in _STOP}


def _numbers(text: str) -> set[str]:
    """Digit runs, which are far more distinctive than any word.

    Without these the audit called a weight fact unsupported --
    he had said the weight in another form, but a number with a unit is not an
    alphabetic word, so the fact could never reach the word threshold. A
    false "unsupported" on a true fact is the most dangerous output this
    tool can produce, so a shared number counts double.
    """
    return set(re.findall(r"\d+", text or ""))


def _score(fact: str, body: str) -> int:
    return len(_tokens(fact) & _tokens(body)) + 2 * len(_numbers(fact) & _numbers(body))


@dataclass
class FactSupport:
    fact: str
    owner_lines: list[str] = field(default_factory=list)
    zara_lines: list[str] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        if self.owner_lines:
            return "supported"          # he said something that produced it
        if self.zara_lines:
            return "ZARA-ONLY"          # the figure-of-speech failure mode
        return "unsupported"            # nothing in the transcripts at all


def _transcript_lines(memory_dir: Path) -> list[str]:
    out: list[str] = []
    for p in sorted(memory_dir.glob("*.md")):
        if p.name == "changelog.md":
            continue
        try:
            out.extend(_label_speakers(p.read_text(encoding="utf-8").splitlines()))
        except Exception:
            continue
    return out


def audit(memory_dir, bootstrap, *, min_overlap: int = 2) -> list[FactSupport]:
    """Match every fact in explicit.md against labelled transcript lines.

    ``min_overlap`` is how many distinctive words a line must share with the
    fact to count as its source. Two is deliberately strict: one shared word
    (a figure of speech) is exactly how a metaphor got promoted to a fact, so a single
    hit is reported as weak support rather than support.
    """
    memory_dir = Path(memory_dir)
    lines = _transcript_lines(memory_dir)
    facts = [ln.strip() for ln in (bootstrap.read_file("explicit.md") or "").splitlines()
             if ln.strip().startswith("- ")]

    results: list[FactSupport] = []
    for fact in facts:
        ftok = _tokens(fact)
        if not ftok:
            continue
        fs = FactSupport(fact=fact)
        for line in lines:
            who, _, body = line.partition(": ")
            if _score(fact, body) >= min_overlap:
                (fs.owner_lines if who == "Owner" else fs.zara_lines).append(
                    f"{who}: {body[:120]}")
        results.append(fs)
    return results


def format_report(results: list[FactSupport]) -> str:
    order = {"ZARA-ONLY": 0, "unsupported": 1, "supported": 2}
    results = sorted(results, key=lambda r: order.get(r.verdict, 3))
    out = ["# explicit.md — support audit", ""]
    for r in results:
        out.append(f"[{r.verdict}] {r.fact}")
        for l in r.owner_lines[:2]:
            out.append(f"      ✓ {l}")
        for l in r.zara_lines[:2]:
            out.append(f"      ✗ {l}")
    counts: dict[str, int] = {}
    for r in results:
        counts[r.verdict] = counts.get(r.verdict, 0) + 1
    out += ["", "summary: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))]
    return "\n".join(out)
