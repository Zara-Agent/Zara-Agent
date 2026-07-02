"""core/self_improve.py — Zara's nightly self-improvement pass.

Owner's rule: he should not have to say "Rhea, fix this in Zara." She
finds her own problems and fixes them. Nightly (from the dreaming tick):

  1. Evidence: recurring ERROR/WARNING patterns in her own log over the
     last 24h, plus rotating TODO/FIXME markers in her codebase.
  2. Pick ONE — the most-repeated error wins; otherwise tonight's TODO.
  3. Dispatch her own coder (Rhea) on it, with guardrails: minimal diff,
     forbidden files, must verify with real runs.
  4. Verified success → git commit + memory + a line in the morning
     briefing ("overnight self-work"). Anything less → the working tree
     is reverted; no half-edits sleep in live code.

Changes activate on the next service restart — Owner (or Zara on his
word) restarts after reading the briefing. Deliberate rail: she may
rewrite herself at night, but new code doesn't take the wheel unread.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import subprocess
import time
from collections import Counter
from datetime import date
from pathlib import Path

logger = logging.getLogger(__name__)

REPO = Path("/opt/zara")
LOG = REPO / ".agent_data" / "agent_v2.log"
SCAN_DIRS = ("core", "gateway", "agents", "memory_layer", "tools", "cron", "utils")
FORBIDDEN = ("core/config.py", ".agent_env", "core/self_improve.py")
MIN_ERROR_COUNT = 3


# ── evidence ────────────────────────────────────────────────────────────

def _normalize(msg: str) -> str:
    """Collapse variable parts so identical failures group together."""
    msg = re.sub(r"\b\d+\b", "N", msg)
    msg = re.sub(r"0x[0-9a-f]+", "HEX", msg)
    msg = re.sub(r"/[\w./-]{10,}", "PATH", msg)
    return msg.strip()[:200]


def recurring_errors(hours: int = 24, top: int = 3) -> list[tuple[str, int, str]]:
    """[(normalized_pattern, count, example_line)] from the live log."""
    if not LOG.exists():
        return []
    cutoff = time.time() - hours * 3600
    counts: Counter[str] = Counter()
    examples: dict[str, str] = {}
    try:
        lines = subprocess.run(
            ["tail", "-n", "8000", str(LOG)],
            capture_output=True, text=True, timeout=20).stdout.splitlines()
    except Exception:
        return []
    for ln in lines:
        m = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)[^-]*- ([\w.]+) - "
                     r"(ERROR|WARNING) - (.*)", ln)
        if not m:
            continue
        try:
            ts = time.mktime(time.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"))
        except ValueError:
            continue
        if ts < cutoff:
            continue
        key = f"{m.group(2)}: {_normalize(m.group(4))}"
        counts[key] += 1
        examples.setdefault(key, ln[:300])
    return [(k, n, examples[k]) for k, n in counts.most_common(top)
            if n >= MIN_ERROR_COUNT]


def todays_todo() -> str | None:
    """One TODO/FIXME, rotating by date so nights cover different files."""
    hits: list[str] = []
    for d in SCAN_DIRS:
        try:
            out = subprocess.run(
                ["grep", "-rn", "-E", "TODO|FIXME", "--include=*.py",
                 str(REPO / d)],
                capture_output=True, text=True, timeout=20).stdout
            hits.extend(h for h in out.splitlines()
                        if "self_improve" not in h)
        except Exception:
            continue
    if not hits:
        return None
    idx = int(hashlib.sha1(date.today().isoformat().encode()).hexdigest(), 16)
    return hits[idx % len(hits)][:300]


# ── the pass ────────────────────────────────────────────────────────────

def _git(*args: str) -> str:
    r = subprocess.run(["git", *args], cwd=REPO, capture_output=True,
                       text=True, timeout=60)
    return (r.stdout + r.stderr).strip()


def build_task() -> str | None:
    errs = recurring_errors()
    if errs:
        pattern, count, example = errs[0]
        evidence = (f"This error repeated {count}x in my log in the last 24h:\n"
                    f"  pattern: {pattern}\n  example: {example}")
    else:
        todo = todays_todo()
        if not todo:
            return None
        evidence = f"Tonight's marker from my own codebase:\n  {todo}"
    return (
        "NIGHTLY SELF-IMPROVEMENT of Zara's own codebase (repo root = "
        "project root you are in).\n\n"
        f"{evidence}\n\n"
        "Investigate the root cause in the code and implement the smallest "
        "correct fix.\nRules:\n"
        f"- NEVER touch: {', '.join(FORBIDDEN)}, anything outside the repo, "
        "or service/systemd files.\n"
        "- Minimal surgical diff. No refactors, no new dependencies.\n"
        "- Verify every edited file with run_command "
        "('python -m py_compile <file>') and run any directly relevant test.\n"
        "- If this cannot be fixed safely tonight, reply exactly "
        "'INFEASIBLE: <reason>' and change nothing.\n"
        "- Finish with a 2-3 line summary of what you changed and why."
    )


async def run_nightly(gateway) -> str:
    """One self-improvement pass. Returns a short note for the cron log.
    Never raises."""
    try:
        if _git("status", "--porcelain"):
            logger.info("self_improve: working tree dirty — skipping tonight")
            return "skip(dirty-tree)"
        task = build_task()
        if task is None:
            return "skip(no-evidence)"
        logger.info(f"self_improve: dispatching Rhea: {task[:120]!r}")
        from agents import subagent_base as sab
        result = await sab.SubAgentRunner.run(
            "coder", task, {"gateway": gateway}, None)
        out = (result.output or "").strip()
        changed = _git("status", "--porcelain")
        if out.upper().startswith("INFEASIBLE") or not changed:
            _git("checkout", "--", ".")
            _git("clean", "-fd")
            logger.info(f"self_improve: no change tonight ({out[:120]!r})")
            return "no-change"
        if result.status != "success":
            _git("checkout", "--", ".")
            _git("clean", "-fd")
            logger.warning(
                f"self_improve: unverified result reverted ({result.status})")
            return "reverted(unverified)"
        # forbidden-file guard, deterministic
        for line in changed.splitlines():
            fname = line[3:].strip()
            if any(f in fname for f in FORBIDDEN):
                _git("checkout", "--", ".")
                _git("clean", "-fd")
                logger.warning(f"self_improve: touched forbidden {fname} — reverted")
                return f"reverted(forbidden:{fname})"
        summary_line = next((l for l in out.splitlines() if l.strip()), "improvement")
        _git("add", "-A")
        _git("commit", "-m",
             f"self-improve: {summary_line[:100]}\n\n"
             f"Autonomous nightly pass — found, fixed and verified by Zara's "
             f"own coder (Rhea).\n\n{out[:800]}")
        sha = _git("rev-parse", "--short", "HEAD")
        logger.info(f"self_improve: committed {sha}: {summary_line[:80]}")
        # memory + briefing
        try:
            store = getattr(gateway, "memory_store", None)
            sab.save_result_to_memory(store, "coder",
                                      "nightly self-improvement", result)
        except Exception:
            pass
        try:
            from core.feed_digest import ingest
            ingest("selfimprove", [{
                "id": f"si-{sha}",
                "title": f"{summary_line[:150]} (commit {sha}; restart to apply)",
                "url": "", "source": "Rhea"}])
        except Exception:
            pass
        return f"committed({sha})"
    except Exception as e:
        logger.exception(f"self_improve failed: {e}")
        try:
            _git("checkout", "--", ".")
            _git("clean", "-fd")
        except Exception:
            pass
        return "error"
