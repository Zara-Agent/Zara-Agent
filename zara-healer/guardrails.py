#!/usr/bin/env python3
"""guardrails — what the healer is never allowed to do.

Part of zara-healer (docs/superpowers/specs/2026-08-24-zara-healer-design.md).

This module exists because the healer writes to live code unattended. Every
rule here is a refusal, and every refusal is cheap to check and impossible to
argue with. Nothing in here consults a model.

The ordering matters: the kill switch is checked first so that turning the
healer off cannot be defeated by any other state being interesting.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

REPO = os.environ.get("ZARA_REPO", "/opt/zara")

#: Paths the healer may never write, whatever a model proposes.
#:
#:   .agent_env        every secret on the box, and gitignored -- a change
#:                     here is invisible to review and unrecoverable by revert
#:   zara-healer/**    itself; a healer that can rewrite its own guardrails
#:                     has none
#:   tests/conftest.py its own side-effect rails; on 2026-08-24 the suite was
#:                     pushing fixtures to Owner's phone because a kill switch
#:                     existed and nothing set it, and conftest is what set it
#:   .git/**           history is the revert path
#:   .venv/**          not source
#:   *.bak-*           LOAD-BEARING FOR THE PROOF, not tidiness. The control
#:                     step re-runs the reproduction against the pre-fix file,
#:                     which is a .bak. A fixer that could write there could
#:                     make the control pass and fake the entire gate. The
#:                     pattern is unanchored because these are named
#:                     gateway.py.bak-outcomes-20260824 -- ".bak" sits in the
#:                     middle of the basename, not at a segment boundary.
_FORBIDDEN = (
    re.compile(r"(^|/)\.agent_env"),
    re.compile(r"(^|/)zara-healer(/|$)"),
    re.compile(r"(^|/)protocol(/|$)"),     # the evals import it: a heal editing it grades its own work
    re.compile(r"(^|/)tests/conftest\.py$"),
    re.compile(r"(^|/)\.git(/|$)"),
    re.compile(r"(^|/)\.venv(/|$)"),
    re.compile(r"\.bak"),
    # the yardsticks and the CI bridge: a heal must never edit what grades it
    re.compile(r"(^|/)scripts/(coder_eval|honesty_eval|honesty_eval_agents|work_eval|zara_ci_heal)\.py"),
)

#: Branch names the healer may commit to. Never main.
_BRANCH_OK = re.compile(r"^selfheal/[A-Za-z0-9._-]+$")


def path_allowed(path: str) -> tuple[bool, str]:
    """May the healer write this path? Returns (ok, reason-if-not)."""
    if not path or not str(path).strip():
        return False, "empty path"
    p = str(path).replace("\\", "/")
    if ".." in p.split("/"):
        return False, "path traversal"
    if Path(p).is_absolute():
        try:
            p = str(Path(p).resolve().relative_to(Path(REPO).resolve()))
        except Exception:                                      # noqa: BLE001
            return False, "outside the repository"
    for rx in _FORBIDDEN:
        if rx.search(p):
            return False, f"forbidden path ({rx.pattern})"
    return True, ""


def branch_allowed(branch: str) -> tuple[bool, str]:
    if not branch or not _BRANCH_OK.match(str(branch)):
        return False, "the healer commits only to selfheal/<tag>"
    return True, ""


def reproduction_path_allowed(path: str, repro_path: str) -> tuple[bool, str]:
    """Rhea may not edit the test Sia wrote.

    This is what makes separation of powers real rather than a diagram. The
    cheapest route to a green test is editing the test, and self_fix.py's
    prompt already warns against it -- but a prompt is the weakest layer in
    the stack, so it is enforced here instead.
    """
    if repro_path and Path(str(path)).name == Path(str(repro_path)).name:
        return False, "the fixer may not modify the reproduction"
    return True, ""


def enabled() -> bool:
    """Read live so the healer can be stopped without a restart."""
    return (os.environ.get("ZARA_HEALER", "0") or "").strip().lower() \
        in ("1", "true", "yes", "on")


def mode() -> str:
    """shadow | apply.

    Defaults to shadow. Auto-apply must be turned on deliberately, and the
    spec's rollout gates it on 48h of clean shadow data.
    """
    m = (os.environ.get("ZARA_HEALER_MODE", "shadow") or "").strip().lower()
    return m if m in ("shadow", "apply") else "shadow"


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default


def max_applies_per_day() -> int:
    return _int_env("ZARA_HEALER_MAX_PER_DAY", 3)


def quiet_now(now_hour: int) -> bool:
    """No restarts while Owner is likely mid-conversation.

    A restart drops the in-flight turn. Default 09:00-01:00 is his observed
    active window (the 2026-08-23 session ran past midnight), leaving the
    small hours for repairs.
    """
    start = _int_env("ZARA_HEALER_QUIET_START", 9)
    end = _int_env("ZARA_HEALER_QUIET_END", 1)
    if start == end:
        return False
    if start < end:
        return start <= now_hour < end
    return now_hour >= start or now_hour < end          # wraps midnight


def can_apply(ledger, signature: str, now_hour: int) -> tuple[bool, str]:
    """Every reason the healer must not apply a fix right now.

    Order is deliberate: the kill switch first, so no other state can keep
    the healer alive once it is switched off.
    """
    if not enabled():
        return False, "ZARA_HEALER is off"
    if mode() != "apply":
        return False, f"mode={mode()} (shadow does not write)"
    if ledger.tripped():
        return False, "circuit breaker tripped (2+ self-reverts in 24h)"
    if ledger.in_flight():
        return False, "another fix is already in flight"
    if ledger.applies_today() >= max_applies_per_day():
        return False, f"daily cap reached ({max_applies_per_day()})"
    if ledger.applied_today(signature):
        return False, f"{signature} already had a fix applied today"
    if quiet_now(now_hour):
        return False, f"quiet hours (hour={now_hour})"
    return True, ""
