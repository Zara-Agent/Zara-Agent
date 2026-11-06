"""Sia -> Rhea write handoff (2026-11-06, Owner: "Sia has no write rights, so she
calls Rhea; Rhea verifies her code, applies it and checks").

Sia (reasoner) is read-only. When the task asks for a change and Sia's answer
contains the change as code, hand it to the coder AFTER Sia's run has finished
(sequential, so the shared Claude-Code lock cannot deadlock). Rhea must verify
the proposal against the real files, fix what is wrong, apply it, run a check,
and report plainly. Never widens scope; never runs for pure analysis."""
import logging
import re

logger = logging.getLogger(__name__)

_INTENT_RE = re.compile(
    r"\b(implement|apply|fix|patch|write|add|create|change|edit|update|refactor|"
    r"build|modify|wire|hook up|make it|code it)\b|"
    r"\b(bana|banao|likh|likho|thik kar|theek kar|laga|badal)\w*", re.I)
_FENCE_RE = re.compile(r"```[^\n]*\n(.*?)```", re.S)

SIA_HINT = (
    "\n\n[HANDOFF] You are read-only. If this task asks for a code/file change, "
    "give the exact change as a unified diff, or as full code blocks each labelled "
    "with its file path, plus how to check it. Rhea (coder) will verify your code "
    "against the real files, apply it and run the check. Do not claim it is applied.")


def wants_change(task: str) -> bool:
    return bool(_INTENT_RE.search(task or ""))


def has_code_proposal(output: str) -> bool:
    if "diff --git" in (output or "") or re.search(r"^@@ .* @@", output or "", re.M):
        return True
    return any(len([l for l in b.splitlines() if l.strip()]) >= 4
               for b in _FENCE_RE.findall(output or ""))


def build_brief(task: str, proposal: str) -> str:
    return (
        "SIA -> RHEA HANDOFF. Sia (read-only analyst) proposed a change for the task "
        f"below. You own the write.\n\nTASK: {task[:1500]}\n\n"
        "DO, in order:\n"
        "1. VERIFY Sia's code against the real files: paths exist, names/signatures "
        "match, it actually solves the task. Do not trust it blindly.\n"
        "2. FIX anything wrong or missing (say what you changed from Sia's version).\n"
        "3. APPLY it with your edit tools.\n"
        "4. CHECK: run the relevant tests or a quick import/run check and quote the real output.\n"
        "5. REPORT: files changed, the check's output, what you rejected or altered. "
        "If it is wrong beyond repair, change nothing and say why.\n"
        "Stay inside the task's scope; do not refactor anything else.\n\n"
        f"--- SIA'S PROPOSAL ---\n{proposal[:9000]}")


async def maybe_handoff(task: str, result, context, chat_id):
    """Return `result` unchanged, or Sia's answer + Rhea's verified outcome."""
    from agents import subagent_base as sab
    out = getattr(result, "output", "") or ""
    if getattr(result, "status", "") == "error" or "[busy]" in out[:80]:
        return result
    if sab.current_agent() not in ("", "reasoner", None):
        return result          # only the top-level Sia run hands off (no chains)
    if not (wants_change(task) and has_code_proposal(out)):
        return result
    logger.info("handoff: reasoner -> coder (proposal %d chars)", len(out))
    rhea = await sab.SubAgentRunner.run("coder", build_brief(task, out), context or {}, chat_id)
    r_out = (getattr(rhea, "output", "") or "(no output)").strip()
    result.output = (f"{out}\n\n---\nRhea verified and applied (status: {rhea.status}):\n{r_out}")
    if getattr(rhea, "status", "success") not in ("success",):
        result.status = "partial"
    try:
        result.files = list(getattr(rhea, "files", []) or [])
        result.branch = getattr(rhea, "branch", None) or getattr(result, "branch", None)
    except Exception:  # noqa: BLE001
        pass
    return result
