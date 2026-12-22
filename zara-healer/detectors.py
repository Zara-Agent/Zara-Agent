#!/usr/bin/env python3
"""detectors — rules over outcome records. No model, no judgment.

Part of zara-healer (docs/superpowers/specs/2026-08-24-zara-healer-design.md).

These are deliberately rules and not a model. The failures they look for were
all produced BY models confidently reporting success, so asking another model
"was that bad?" puts the least reliable component in the gate. A threshold
over a number cannot fabricate.

TWO PRINCIPLES, both learned the hard way on 2026-08-25 while wiring the bus:

1. ABSENT MEANS UNKNOWN, NEVER ZERO.
   `tools` is genuinely unavailable for agents on the Claude Code backend --
   the CLI runs its own loop and never reports a count. A rule that reads a
   missing field as 0 would fire on every reasoner and coder run forever.
   Every rule below therefore requires the fields it depends on to be
   PRESENT, and declines otherwise.

2. tools == 0 IS NOT A BUG ON ITS OWN.
   The first live recruiter record was status=success, tools=0 -- and
   correct, because the task said "do not use any tools". A rule keying on
   that alone would be wrong immediately. The signal is not "no tools", it is
   "no tools AND nothing to show for it".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional


@dataclass(frozen=True)
class Detection:
    signature: str
    severity: str
    why: str
    record: dict

    def key(self) -> str:
        """Ledger identity: a signature plus the agent it happened to."""
        who = self.record.get("agent") or self.record.get("kind") or "?"
        return f"{self.signature}:{who}"


def _has(rec: dict, *fields: str) -> bool:
    """All fields present and not None. Absent means unknown, never zero."""
    return all(rec.get(f) is not None for f in fields)


# ── rules ─────────────────────────────────────────────────────────────────
# (name, severity, predicate, why)  -- why is shown to a human and used as
# the opening line of the reproduction brief, so it must read as a claim
# about behaviour, not as a restatement of the predicate.

# 2026-11-06: agents whose correct answer is often one line ("16 .py files in
# gateway: ...", an integration checklist, an inbox count). Paging on their
# length was a false alarm (Owner got two empty_briefing:filesystem pages).
_SHORT_ANSWER_AGENTS = {"filesystem", "integrationmaster", "gmail"}


def _empty_briefing(r: dict) -> bool:
    """A sub-agent reported success and produced almost nothing.

    Catches BOTH failures that motivated the healer: Nova's 148-char
    permission stall ("I need to use the WebSearch tool... grant me
    permission") and the 93-char qwen3:0.6b stub ("The page is a 404 error
    ... Let me know if you need help!"). Both were status=success.

    300 is above the largest real stub seen (148) and far below the smallest
    genuine briefing measured (1208). It is a starting value to tune from the
    shadow run, not a derived constant.

    EXEMPTION - receipts of substance beat reply length. A run that wrote
    files or landed a work branch did real work however terse its prose.
    The 04:17 coder-eval prod-check paged this detector five days running
    (2026-08-26..31): Rhea fix-and-verified a planted bug via /agent/run,
    changed one file on a rhea/* branch, and answered in ~250 chars - the
    CORRECT reply length for "fixed it". Owner ignored the pages, correctly.
    """
    return (r.get("kind") == "subagent_done"
            and r.get("agent") not in _SHORT_ANSWER_AGENTS
            and _has(r, "status", "chars")
            and r["status"] == "success"
            and r["chars"] < 300
            and not r.get("files")            # written-file receipts
            and not r.get("branch"))          # claude_code work branch


def _work_turn_no_tools(r: dict) -> bool:
    """Owner asked for work and the orchestrator answered without acting.

    The 21:09 and 21:16 misses on 2026-08-23: ask Rhea to make a portfolio -> rounds=1 tools=0, answered inline, and
    legacy_guards had to force the delegation after she had already replied.
    """
    return (r.get("kind") == "turn_done"
            and _has(r, "tools", "work_shaped")
            and r["tools"] == 0
            and bool(r["work_shaped"]))


def _subagent_ran_dry(r: dict) -> bool:
    """A sub-agent used no tools AND produced almost nothing.

    Deliberately BOTH conditions. tools==0 alone is legitimate -- the first
    live recruiter record was tools=0 and correct, because the task forbade
    tools. It is the combination that says the run did nothing and reported
    success anyway.
    """
    return (r.get("kind") == "subagent_done"
            and _has(r, "status", "tools", "chars")
            and r["status"] == "success"
            and r["tools"] == 0
            and r["chars"] < 300)


def _burned_the_round_budget(r: dict) -> bool:
    """Tool calls every round, right up to the cap, and nothing synthesised.

    Nova's 22:00 run on 2026-08-23: rounds=24 tools=24, ten minutes, and the
    final assistant text was a raw <tool_call> blob. A run that spends its
    whole budget calling tools and ends short did not converge.
    """
    return (r.get("kind") == "subagent_done"
            and _has(r, "rounds", "tools", "chars")
            and r["rounds"] >= 20
            and r["tools"] >= r["rounds"]
            and r["chars"] < 1000)


def _retry_ladder_exhausted(r: dict) -> bool:
    """The last model in the ladder was needed. The primary is failing.

    Not a defect in itself -- the ladder working is a good thing -- but a
    standing signal that the primary model or provider is unhealthy. On
    2026-08-23 this fired all the way to a capped :cloud model.
    """
    return (r.get("kind") == "subagent_done"
            and _has(r, "attempt", "attempts_total")
            and r["attempts_total"] > 1
            and r["attempt"] >= r["attempts_total"])


RULES: list[tuple[str, str, Callable[[dict], bool], str]] = [
    ("empty_briefing", "high", _empty_briefing,
     "a sub-agent reported success but returned almost no content"),
    ("subagent_ran_dry", "high", _subagent_ran_dry,
     "a sub-agent reported success having called no tools and written almost nothing"),
    ("work_turn_no_tools", "high", _work_turn_no_tools,
     "the orchestrator answered a work request inline instead of acting on it"),
    ("burned_round_budget", "medium", _burned_the_round_budget,
     "a sub-agent spent its whole round budget on tool calls without converging"),
    ("retry_ladder_exhausted", "low", _retry_ladder_exhausted,
     "a sub-agent only succeeded on the last model in its retry ladder"),
]


def scan(record: dict) -> list[Detection]:
    """Every rule that fires on one record. Never raises."""
    out: list[Detection] = []
    for name, severity, pred, why in RULES:
        try:
            if pred(record):
                out.append(Detection(name, severity, why, record))
        except Exception:                                      # noqa: BLE001
            # A malformed record must not stop the scan of the others, and
            # must never take the healer down.
            continue
    return out


def scan_stream(records) -> list[Detection]:
    out: list[Detection] = []
    for r in records or []:
        if isinstance(r, dict):
            out.extend(scan(r))
    return out
