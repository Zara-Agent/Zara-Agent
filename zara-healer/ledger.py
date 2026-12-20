#!/usr/bin/env python3
"""ledger — what the healer has seen, tried, and broken.

Part of zara-healer (docs/superpowers/specs/2026-08-24-zara-healer-design.md).

Three jobs:

  1. Rate-limit state (applies today, in-flight, self-reverts in 24h) that
     guardrails.can_apply reads. Kept on disk because a healer restart must
     not reset a circuit breaker -- otherwise "restart it and see" quietly
     defeats the safety net.
  2. Recurrence tracking, which drives escalation. A signature that fires
     AGAIN after being fixed means the narrow patch was wrong or too
     specific; that is the trigger for writing a class guard, and it is a
     fact about history, not a judgment.
  3. The daily digest, so a loop that edits live code is never silent about
     it. Not per-tick noise -- one summary, plus an immediate page on
     self-revert, because self-revert means the fix made things worse.

Stored as JSON on /mnt (root is a 6.9G card). Every read is defensive: a
corrupt ledger must degrade to "nothing known", never crash the healer, and
never silently read as "no reverts have happened".
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

logger = logging.getLogger(__name__)

_DEFAULT = "/opt/zara-data/zara_healer_ledger.json"
_DAY = 86400


def _now() -> float:
    return time.time()


class Ledger:
    def __init__(self, path: str | None = None):
        self.path = Path(path or os.environ.get("ZARA_HEALER_LEDGER", _DEFAULT))
        self._state = self._load()

    # ── persistence ──────────────────────────────────────────────────────
    def _load(self) -> dict:
        try:
            if self.path.exists():
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
        except Exception:                                      # noqa: BLE001
            logger.warning("ledger: unreadable, starting empty", exc_info=True)
        return {"signatures": {}, "applies": [], "reverts": [], "in_flight": None}

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._state, indent=2), encoding="utf-8")
            tmp.replace(self.path)                     # atomic
        except Exception:                                      # noqa: BLE001
            logger.warning("ledger: could not save", exc_info=True)

    # ── observation ──────────────────────────────────────────────────────
    def note_detection(self, signature: str) -> dict:
        s = self._state["signatures"].setdefault(
            signature, {"seen": 0, "first": _now(), "fixed_at": None,
                        "escalated": False, "not_reproducible": 0})
        s["seen"] += 1
        s["last"] = _now()
        self.save()
        return s

    def note_not_reproducible(self, signature: str) -> None:
        s = self._state["signatures"].setdefault(
            signature, {"seen": 0, "first": _now(), "fixed_at": None,
                        "escalated": False, "not_reproducible": 0})
        s["not_reproducible"] = int(s.get("not_reproducible", 0)) + 1
        self.save()

    def should_escalate(self, signature: str) -> bool:
        """Has this signature fired again SINCE a fix was applied for it?

        That is the whole escalation rule: a recurrence after a fix means the
        narrow patch missed, so the next attempt writes a class guard (with
        mandatory false-positive tests). Mirrors how _looks_empty actually
        grew in this codebase -- marker by marker, incident by incident.
        """
        s = self._state["signatures"].get(signature) or {}
        fixed = s.get("fixed_at")
        return bool(fixed) and float(s.get("last", 0)) > float(fixed) \
            and not s.get("escalated")

    def mark_escalated(self, signature: str) -> None:
        self._state["signatures"].setdefault(signature, {})["escalated"] = True
        self.save()

    # ── rate-limit state ─────────────────────────────────────────────────
    def _recent(self, key: str, window: float = _DAY) -> list:
        cutoff = _now() - window
        return [e for e in self._state.get(key, [])
                if isinstance(e, dict) and float(e.get("ts", 0)) >= cutoff]

    def in_flight(self):
        return self._state.get("in_flight")

    def start(self, signature: str) -> None:
        self._state["in_flight"] = {"signature": signature, "ts": _now()}
        self.save()

    def finish(self) -> None:
        self._state["in_flight"] = None
        self.save()

    def note_apply(self, signature: str, branch: str, sha: str = "") -> None:
        self._state.setdefault("applies", []).append(
            {"ts": _now(), "signature": signature, "branch": branch, "sha": sha})
        sig = self._state["signatures"].setdefault(signature, {})
        sig["fixed_at"] = _now()
        self.save()

    def note_revert(self, signature: str, why: str) -> None:
        self._state.setdefault("reverts", []).append(
            {"ts": _now(), "signature": signature, "why": why})
        self.save()

    def note_held(self, signature: str, why: str) -> None:
        """Not merged, and not a failed attempt (needs a person, or the gate could not run). Never
        counts towards the breaker; the CI bridge reads it and does not re-queue for 24h."""
        self._state.setdefault("held", []).append(
            {"ts": _now(), "signature": signature, "why": why})
        self.save()

    def applies_today(self) -> int:
        return len(self._recent("applies"))

    def applied_today(self, signature: str) -> bool:
        return any(e.get("signature") == signature for e in self._recent("applies"))

    def tripped(self) -> bool:
        """Two self-reverts in 24h stops the healer.

        A component that keeps producing fixes bad enough to revert must
        stop, not keep trying. Manual reset: clear "reverts" in the ledger.
        """
        return len(self._recent("reverts")) >= 2

    # ── reporting ────────────────────────────────────────────────────────
    def digest(self) -> str:
        """One human-readable summary. A loop that edits live code silently
        is the same shape as the bug that cost four days of Nova."""
        applies = self._recent("applies")
        reverts = self._recent("reverts")
        lines = [f"zara-healer — {len(applies)} applied, {len(reverts)} reverted (24h)"]
        for e in applies:
            lines.append(f"  ✔ {e.get('signature')} → {e.get('branch')}")
        for e in reverts:
            lines.append(f"  ✖ {e.get('signature')} reverted: {e.get('why')}")
        for e in self._recent("held"):
            lines.append(f"  ⏸ {e.get('signature')} held, not merged: {e.get('why')}")
        if self.tripped():
            lines.append("  ⛔ circuit breaker TRIPPED — healer is not applying")
        seen = sorted(self._state.get("signatures", {}).items(),
                      key=lambda kv: -int(kv[1].get("seen", 0)))[:5]
        if seen:
            lines.append("  seen: " + ", ".join(
                f"{k}×{v.get('seen', 0)}" for k, v in seen))
        return "\n".join(lines)
