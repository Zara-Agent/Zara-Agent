"""core/self_improve.py — Zara's nightly self-improvement pass.

Owner's rule: he should not have to say "Rhea, fix this in Zara." She
finds her own problems and fixes them. Nightly (from the dreaming tick):

  1. Evidence: recurring ERROR/WARNING patterns across ALL of Zara's
     service logs (gateway, telegram, discord, server) over the last
     24h, plus rotating TODO/FIXME markers in her codebase.
  2. Pick ONE — the most-repeated error wins; otherwise tonight's TODO;
     otherwise Rhea gets the codebase map and CHOOSES her own target.
  3. Dispatch her own coder (Rhea) on it, with guardrails: minimal diff,
     forbidden files, must verify with real runs.
  4. Verified success → git commit + memory + a line in the morning
     briefing ("overnight self-work"). Anything less → Rhea's changes
     are reverted; no half-edits sleep in live code.

BASELINE-AWARE: the working tree is allowed to be dirty (agents write
result files all day; Owner keeps WIP edits). Before dispatch we
snapshot `git status`; afterwards we only ever commit or revert files
that were NOT dirty at baseline — Rhea's own new changes. Owner's WIP
and unrelated agent artifacts are never committed, reverted or cleaned.

Changes activate on the next service restart — Owner (or Zara on his
word) restarts after reading the briefing. Deliberate rail: she may
rewrite herself at night, but new code doesn't take the wheel unread.
"""
from __future__ import annotations

import hashlib
import logging
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import date
from pathlib import Path

logger = logging.getLogger(__name__)

REPO = Path("/opt/zara")
LOGS = (
    REPO / ".agent_data" / "agent_v2.log",
    Path("/opt/zara-data/main_v2.log"),
    Path("/opt/zara-data/discord_bot.log"),
    Path("/opt/zara-data/zara_server.log"),
)
SCAN_DIRS = ("core", "gateway", "agents", "memory_layer", "tools", "cron", "utils")
FORBIDDEN = ("core/config.py", ".agent_env", ".env", "secrets",
             "core/self_improve.py", "agents/job_applier_agent.py")
MIN_ERROR_COUNT = 2

# two live log formats:
#   2026-07-04 00:00:21,282 - agents.subagent_base - ERROR - msg
#   2026-07-04 08:00:11,984 [WARNING] discord_bot: msg
_FMT_DASH = re.compile(
    r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)[^-]*- ([\w.]+) - (ERROR|WARNING) - (.*)")
_FMT_BRACKET = re.compile(
    r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)[^\[]*\[(ERROR|WARNING)\] ([\w.]+): (.*)")


# ── evidence ────────────────────────────────────────────────────────────

def _normalize(msg: str) -> str:
    """Collapse variable parts so identical failures group together."""
    msg = re.sub(r"\b\d+\b", "N", msg)
    msg = re.sub(r"0x[0-9a-f]+", "HEX", msg)
    msg = re.sub(r"/[\w./-]{10,}", "PATH", msg)
    return msg.strip()[:200]


def recurring_errors(hours: int = 24, top: int = 3) -> list[tuple[str, int, str]]:
    """[(normalized_pattern, count, example_line)] across all live logs."""
    cutoff = time.time() - hours * 3600
    counts: Counter[str] = Counter()
    examples: dict[str, str] = {}
    for log in LOGS:
        if not log.exists():
            continue
        try:
            lines = subprocess.run(
                ["tail", "-n", "8000", str(log)],
                capture_output=True, text=True, timeout=20).stdout.splitlines()
        except Exception:
            continue
        for ln in lines:
            m = _FMT_DASH.match(ln)
            if m:
                ts_s, mod, _lvl, msg = m.group(1), m.group(2), m.group(3), m.group(4)
            else:
                m = _FMT_BRACKET.match(ln)
                if not m:
                    continue
                ts_s, _lvl, mod, msg = m.group(1), m.group(2), m.group(3), m.group(4)
            try:
                ts = time.mktime(time.strptime(ts_s, "%Y-%m-%d %H:%M:%S"))
            except ValueError:
                continue
            if ts < cutoff:
                continue
            key = f"{mod}: {_normalize(msg)}"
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


def codebase_map(max_chars: int = 8000) -> str:
    """One line per source file: path, size, first docstring line — so the
    coder can see the whole system and choose where to work."""
    lines: list[str] = []
    for d in SCAN_DIRS:
        root = REPO / d
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*.py")):
            rel = p.relative_to(REPO)
            if ".bak" in p.name or "__pycache__" in str(rel):
                continue
            doc = ""
            try:
                head = p.read_text(errors="ignore")[:400].splitlines()
                for i, ln in enumerate(head[:6]):
                    s = ln.strip()
                    if s.startswith(('"""', "'''")):
                        doc = s.strip("\"' ")[:90]
                        break
                n = sum(1 for _ in p.open(errors="ignore"))
            except Exception:
                n = 0
            lines.append(f"  {rel} ({n}L) {doc}".rstrip())
    out = "\n".join(lines)
    return out[:max_chars]


# ── the pass ────────────────────────────────────────────────────────────

def _git(*args: str) -> str:
    r = subprocess.run(["git", *args], cwd=REPO, capture_output=True,
                       text=True, timeout=60)
    return (r.stdout + r.stderr).strip()


def _porcelain() -> dict[str, str]:
    """{path: status} for every dirty/untracked file."""
    out: dict[str, str] = {}
    for line in _git("status", "--porcelain").splitlines():
        if len(line) > 3:
            out[line[3:].strip().strip('"')] = line[:2]
    return out


def build_task() -> str | None:
    errs = recurring_errors()
    dirty = sorted(_porcelain())
    if errs:
        pattern, count, example = errs[0]
        evidence = (f"This error repeated {count}x in my logs in the last 24h:\n"
                    f"  pattern: {pattern}\n  example: {example}\n\n"
                    "Investigate the root cause in the code and implement the "
                    "smallest correct fix.")
    else:
        todo = todays_todo()
        if todo:
            evidence = (f"Tonight's marker from my own codebase:\n  {todo}\n\n"
                        "Investigate and implement the smallest correct fix.")
        else:
            evidence = (
                "No recurring error and no TODO tonight. Below is the map of "
                "the whole codebase — YOU choose: read whatever looks weak "
                "and pick ONE small, clearly-valuable improvement (a real bug "
                "you can demonstrate, a missing guard, brittle error "
                "handling, dead code). If nothing is clearly worth changing, "
                "reply exactly 'INFEASIBLE: nothing worth changing tonight' "
                "and change nothing.")
    dirty_note = ""
    if dirty:
        dirty_note = (
            "\n- These files have Owner's own uncommitted work — do NOT "
            "edit them tonight: " + ", ".join(dirty[:15]) + "\n")
    return (
        "NIGHTLY SELF-IMPROVEMENT of Zara's own codebase (repo root = "
        "project root you are in).\n\n"
        f"{evidence}\n\n"
        f"CODEBASE MAP (file — lines — purpose):\n{codebase_map()}\n\n"
        "Rules:\n"
        f"- NEVER touch: {', '.join(FORBIDDEN)}, anything outside the repo, "
        "or service/systemd files.\n"
        "- NEVER add or enable anything that submits job applications for "
        "Owner — hard rule, no exceptions. Job pipeline is score/report only.\n"
        f"{dirty_note}"
        "- Minimal surgical diff. No refactors, no new dependencies.\n"
        "- Verify every edited file with run_command "
        "('python -m py_compile <file>') and run any directly relevant test.\n"
        "- If this cannot be fixed safely tonight, reply exactly "
        "'INFEASIBLE: <reason>' and change nothing.\n"
        "- Finish with a 2-3 line summary of what you changed and why."
    )


def _revert(paths: dict[str, str]) -> None:
    """Undo ONLY the given files: delete Rhea's new untracked files,
    checkout her modifications. Never touches anything else."""
    for path, status in paths.items():
        try:
            if status.startswith("??"):
                (REPO / path).unlink(missing_ok=True)
            else:
                _git("checkout", "--", path)
        except Exception as e:
            logger.warning(f"self_improve: revert of {path} failed: {e}")


async def run_nightly(gateway) -> str:
    """One self-improvement pass. Returns a short note for the cron log.
    Never raises. Baseline-aware: only Rhea's own changes are ever
    committed or reverted — pre-existing dirty files are untouched."""
    try:
        baseline = _porcelain()
        task = build_task()
        if task is None:
            return "skip(no-evidence)"
        logger.info(f"self_improve: dispatching Rhea: {task[:120]!r}")
        from agents import subagent_base as sab
        result = await sab.SubAgentRunner.run(
            "coder", task, {"gateway": gateway}, None)
        out = (result.output or "").strip()

        current = _porcelain()
        new = {p: s for p, s in current.items() if p not in baseline}
        if out.upper().startswith("INFEASIBLE") or not new:
            _revert(new)
            logger.info(f"self_improve: no change tonight ({out[:120]!r})")
            return "no-change"
        if result.status != "success":
            _revert(new)
            logger.warning(
                f"self_improve: unverified result reverted ({result.status})")
            return "reverted(unverified)"
        # forbidden-file guard, deterministic
        for fname in new:
            if any(f in fname for f in FORBIDDEN):
                _revert(new)
                logger.warning(f"self_improve: touched forbidden {fname} — reverted")
                return f"reverted(forbidden:{fname})"
        # deterministic compile check on every new/changed .py
        for fname in new:
            if fname.endswith(".py"):
                r = subprocess.run(
                    [sys.executable, "-m", "py_compile", str(REPO / fname)],
                    capture_output=True, text=True, timeout=30)
                if r.returncode != 0:
                    _revert(new)
                    logger.warning(
                        f"self_improve: {fname} does not compile — reverted")
                    return f"reverted(compile:{fname})"
        summary_line = next((l for l in out.splitlines() if l.strip()), "improvement")
        _git("add", "--", *new.keys())
        _git("commit", "-m",
             f"self-improve: {summary_line[:100]}\n\n"
             f"Autonomous nightly pass — found, fixed and verified by Zara's "
             f"own coder (Rhea).\n\n{out[:800]}")
        sha = _git("rev-parse", "--short", "HEAD")
        logger.info(f"self_improve: committed {sha}: {summary_line[:80]}")
        try:
            from core.discord_ping import post as _discord_post
            await _discord_post(
                f"\U0001f319 **Nightly self-improve** committed `{sha}`: "
                f"{summary_line[:200]} (restart to apply)", ping_owner=True)
        except Exception:
            pass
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
            _revert({p: s for p, s in _porcelain().items()
                     if p not in baseline})
        except Exception:
            pass
        return "error"
