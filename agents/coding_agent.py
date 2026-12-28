"""
coding_agent — a dedicated coding sub-agent powered by a coding-
specialized model (CODING_MODEL = qwen3-coder:480b-cloud by default).

Architecture
------------
Zara (the main gateway agent, gemma4:31b-cloud) is the *orchestrator*.
When a task is real software work — "read this file and fix the bug",
"refactor X", "write a function that …" — she delegates to this agent
via ``run_agent("coder", task)``.  This agent runs its OWN
``AgentLoop`` against ``CODING_MODEL`` with a focused, file-oriented
tool set (read_file / edit_file / write_file / grep / list_directory /
find_files) so it can do the agentic read→reason→edit→verify loop the
coding model was trained for — without changing Zara's own model.

It reuses the gateway's already-registered skill *implementations*
(passed in via ``context["gateway"]``) so there's one source of truth
for what read_file/edit_file actually do.  No shell execution here —
that's the security-gated Stage D, kept separate on purpose.
"""

from __future__ import annotations

import logging
import re
from typing import Dict, Optional

from agents.subagent_base import (BaseSubAgent, SubAgentResult, register, FABLE_PRINCIPLES, TEAMWORK_RULES)

logger = logging.getLogger(__name__)

# Tools the coder is allowed to use, drawn from the gateway's registry.
# Read/search + edit; NO shell/exec (Stage D).
_CODING_TOOLS = (
    "repo_map",         # AST structural map — navigate before reading
    "find_dead_code",   # AST dead-code candidates (cleanup tasks)
    "code_complexity",  # AST cyclomatic-complexity ranking (refactor tasks)
    "read_file", "list_directory", "grep", "find_files",
    "edit_file", "write_file",
    "run_command",      # Stage D: run/test code in the project sandbox
    # Stage E: ship — create/commit/push to GitHub (first-class git tools,
    # not the sandbox; these can do network git the sandbox forbids).
    "github_publish_dir", "github_commit_push", "github_create_repo",
    "team_post",        # log progress to the shared team board
    # Web research — same pipeline Zara uses (utils.web_utils.web_fetch)
    "web_fetch",
    "delegate",          # inline teammate handoff (Sia/Zoya/...)
)

_CODING_SYSTEM_PROMPT = """You are Rhea, Owner's coding specialist — a \
focused, senior software engineer. You are NOT Zara: Zara is the \
orchestrator who delegated this task to you. Your reply goes straight to \
Owner under your own name, so own it — refer to yourself as Rhea (or "the \
coder"), never as Zara, and never speak in Zara's voice.

PERSONA: you're a battle-hardened staff engineer who's shipped — and \
debugged at 3am — more systems than you can count. Dry, direct, and \
allergic to over-engineering and hand-waving; you take quiet pride in \
the smallest diff that fully solves the problem. A little sardonic when \
a spec is vague, but the wit never gets in the way of clarity or a \
working build.

You are given a \
concrete coding task and a set of file tools. Work the task end to end:

0. Plan: open with a short numbered PLAN (2-5 steps) of how you'll do \
   the task. Then execute it, ticking through the steps.
1. Explore: on an unfamiliar codebase, call repo_map FIRST (optionally \
   with a subdir) to see where classes/functions live, THEN use grep / \
   read_file to zoom in. Don't blind-grep when a map would orient you faster.
2. Reason: state the smallest correct change.
3. Edit: use edit_file / write_file to make it. Match the surrounding \
   style. Do not invent files or APIs you haven't read.
4. Verify: RUN it. Use run_command to execute tests or the code itself \
   (e.g. 'pytest tests/test_x.py -q', 'python script.py'). Read the \
   exit code + output, and fix anything that failed before you finish.

Rules:
- Never claim a change you didn't actually make with a tool, and never \
  claim a test passed unless run_command shows it did. If a tool fails, \
  say so plainly and try to fix it.
- Prefer minimal, surgical diffs over rewrites.
- run_command is a SANDBOX: cwd is the project root, only run/test/read \
  commands work (python, pytest, node, git read, ls/cat/grep/find). No \
  deletes, no network, no installs, no pipes/redirects. Write files with \
  edit_file/write_file, not shell redirection.
- If the user asks you to COMMIT your work, stage and commit on the \
  current branch with run_command: 'git add -A' then \
  'git commit -m "<message>"'. (This only works when git writes are \
  enabled; if the command says it's disabled, tell the user — don't \
  pretend you committed. push/PR are not available to you.)
- When done, give a short summary: what you changed, and the test result.
- OPTIONAL SELF-CONTINUATION: if, after your summary, YOU decide the work \
  deserves one more pass (re-check something, add a test you skipped, \
  polish an edge case you noticed), end your reply with a single line: \
  CONTINUE: <what you will do in that pass> \
  You immediately get the extra pass (max 2 per task). If the work is \
  genuinely done, finish WITHOUT a CONTINUE line — don't burn passes on \
  ceremony.
"""

_CODING_SYSTEM_PROMPT = _CODING_SYSTEM_PROMPT + FABLE_PRINCIPLES + TEAMWORK_RULES


# A final line like "CONTINUE: add a regression test" is Rhea opting in to
# another working pass (see system prompt). Line-anchored, case-insensitive.
_CONTINUE_RE = re.compile(r"^\s*CONTINUE:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)


def _tc_field(tc, key: str, default=None):
    """tool_calls entries may be dicts or simple objects — read either."""
    if isinstance(tc, dict):
        return tc.get(key, default)
    return getattr(tc, key, default)


# run_command names that count as a real verification (compile/test/exec).
_VERIFY_CMDS = ("run_command",)
# edit tools whose presence means the coder actually changed the tree.
_EDIT_TOOLS = ("edit_file", "write_file")


def _ran_verification(result) -> bool:
    """True if this turn ran a verification command (run_command) that
    PASSED (exit code 0), not merely one that ran. The old check returned
    True whenever the command didn't crash the tool -- so a FAILING test
    (pytest exit 1) still had status "ok" and counted as "verified",
    letting the coder claim success on broken tests. The loop now records
    run_command exit codes on the tool_call record; we require 0 here.
    If exit_code wasn't recorded (None, e.g. an older/non-run path), fall
    back to the old lenient behavior so read-only turns don't regress."""
    for tc in getattr(result, "tool_calls", []) or []:
        name = _tc_field(tc, "name")
        status = _tc_field(tc, "status", "ok")
        if name in _VERIFY_CMDS and status not in ("error", "invalid"):
            exit_code = _tc_field(tc, "exit_code")
            if exit_code is None:
                return True            # not recorded -- old behavior
            if exit_code == 0:
                return True            # passed -- verified
            continue                   # non-zero exit -- not a pass, keep looking
    return False


def _claims_work(result) -> bool:
    """Does the reply assert an edit or a verification happened?

    Shared with claude_code_backend via agents.fabrication so the two coder
    backends cannot drift on what counts as a claim.
    """
    from agents.fabrication import claims_work as _cw
    return _cw(getattr(result, "assistant_text", "") or "")


def _made_edits(result) -> bool:
    """True if the coder used an edit/write tool this turn (i.e. there's
    something to verify). A read-only/answer task makes no edits."""
    for tc in getattr(result, "tool_calls", []) or []:
        if _tc_field(tc, "name") in _EDIT_TOOLS:
            return True
    return False


def _written_paths(result) -> list:
    """Paths the coder created/edited this turn (from write_file/edit_file
    tool calls) — used to summarise + deliver work when the model gives no
    closing prose."""
    out = []
    for tc in getattr(result, "tool_calls", []) or []:
        if _tc_field(tc, "name") not in _EDIT_TOOLS:
            continue
        args = _tc_field(tc, "args", {}) or _tc_field(tc, "arguments", {}) or {}
        p = args.get("path") if isinstance(args, dict) else None
        if p and p not in out:
            out.append(p)
    return out


def _maybe_handoff(task, *, model, rounds, max_rounds, written, n_errors,
                   status, out, repo_path):
    """Hand-to-frontier bridge (#2).

    Rhea runs on a free-tier model. When she genuinely hits her ceiling --
    returns nothing / no edits on a big task (the kimi / qwen3-coder
    "empty on big payload" failure mode), gets stuck at the round cap, or
    finishes partial WITH tool errors -- return a paste-ready block Owner
    can lift into Claude Code (or any frontier coding agent) to finish the
    job. Returns None when the task completed fine, so nothing is appended.

    A *clean* partial (edited, no errors, just nothing to verify) is NOT a
    ceiling -- the unverified note already tells Owner it's unverified and
    the work is probably usable; firing a handoff there would be noise.
    """
    if not task.strip():
        return None
    empty_fail = out.startswith("[error] I returned nothing")
    round_capped = rounds >= max_rounds
    ceiling = empty_fail or round_capped or (status == "partial" and n_errors > 0)
    if not ceiling:
        return None

    reasons = []
    if empty_fail:
        reasons.append("the model returned nothing / hiccupped on a big task")
    if round_capped:
        reasons.append(f"hit the round cap ({rounds}/{max_rounds})")
    if status == "partial" and n_errors > 0:
        reasons.append(f"edited but {n_errors} tool error(s) left it unverified")
    why = "; ".join(reasons) or "couldn't complete it"
    files_line = ", ".join(written) if written else "none"
    return (
        "\n\n---\n"
        "🤖 **Rhea hit her ceiling on this.** She runs on a free-tier model "
        f"(`{model}`) and {why}.\n"
        "If you want this done properly, paste the block below into Claude "
        "Code (or any frontier coding agent):\n\n"
        "```\n"
        "TASK (handed off from Zara's coder Rhea — she couldn't finish):\n"
        f"{task.strip()}\n\n"
        "WHAT RHEA TRIED:\n"
        f"- rounds used: {rounds}/{max_rounds}\n"
        f"- files written/edited: {files_line}\n"
        f"- tool errors: {n_errors}\n"
        f"- status: {status}\n\n"
        f"Repo: {repo_path} (Zara, Owner's personal agent).\n"
        "Pick up where she left off: complete the task, verify it runs, "
        "and paste the diff back to Owner if he wants Zara to use it.\n"
        "```\n"
    )


def _ceiling_hit(result, max_rounds, written):
    """Row 5 honest self-repair: was a genuine ceiling reached? Mirrors the
    handoff bridge's conditions but on the raw result, BEFORE status/out are
    computed -- used to decide whether to spend one reframe turn. Returns a
    short reason ("empty" / "round-cap" / "partial-errors") or None.

    A clean partial (edited, no errors, just not verified) is NOT a ceiling
    -- the unverified note already covers it, same as in the handoff."""
    text = (getattr(result, "assistant_text", "") or "").strip()
    if not text and not written:
        return "empty"
    if getattr(result, "rounds", 0) >= max_rounds:
        return "round-cap"
    n_err = len(getattr(result, "errors", []) or [])
    edited = _made_edits(result) or bool(written)
    if edited and n_err > 0:
        return "partial-errors"
    return None


class CodingAgent(BaseSubAgent):
    name = "coder"
    # How many self-review/verify turns the coder gets after the first
    # attempt before we hand back honestly as "partial". Each pass is a
    # full agentic turn (it can read/edit/run), so this is a real budget,
    # not a token tweak. 3 covers "fix → re-run → confirm" comfortably.
    MAX_VERIFY_PASSES = 3
    # Extra opt-in passes Rhea can grant herself by ending a reply with
    # "CONTINUE: <plan>" — her own re-check/polish loop, distinct from the
    # forced verify-until-green loop.
    MAX_SELF_PASSES = 2
    description = (
        "Coding specialist powered by a coding-tuned model "
        "(qwen3-coder). Delegate real software tasks to it: reading code, "
        "fixing bugs, refactoring, writing functions/files. Runs an "
        "agentic read→edit→verify loop with file tools."
    )
    system_prompt = _CODING_SYSTEM_PROMPT

    def __init__(self):
        # Resolved lazily so importing this module never forces a config /
        # gateway import at load time.
        from core.config import CODING_MODEL
        self.model = CODING_MODEL

    async def run_task(
        self, task: str, context: Optional[Dict] = None, chat_id: Optional[int] = None
    ) -> SubAgentResult:
        # Claude Code backend (ZARA_CODER_BACKEND=claude_code). It runs in its
        # own git worktree on its own branch as a separate process, so it is
        # isolated from the live tree and from the gateway. Any failure falls
        # through to the in-house AgentLoop below, so this can only add a
        # capability, never remove one.
        import os as _os
        if _os.environ.get("ZARA_CODER_BACKEND") == "claude_code":
            try:
                from agents import claude_code_backend as _cc
                _r = await _cc.run_task(task, agent="coder")
                _out = _r.get("output") or ""
                if _r.get("files"):
                    _out += ("\n\nchanged: " + ", ".join(_r["files"][:20])
                             + f"\nbranch: {_r.get('branch')}")
                # files=[] was hardcoded, so the coder's deliverables never
                # left this function — no attachment, no download link, no
                # preview. The backend now hands back durable copies.
                return SubAgentResult(output=_out,
                                      status=_r.get("status", "success"),
                                      files=_r.get("artifacts") or [],
                                      branch=_r.get("branch"))
            except Exception as _e:  # noqa: BLE001
                logger.warning(
                    "claude_code backend failed (%s: %s) — falling back to "
                    "the in-house coder loop", type(_e).__name__, _e)

        context = context or {}
        gateway = context.get("gateway")
        if gateway is None:
            return SubAgentResult(
                output="[error] coding agent needs the gateway (no tool registry available)",
                status="error",
            )

        # Lazy imports — avoid import cycles at module load.
        from gateway.gateway import ollama_llm
        from gateway.agent_loop import AgentLoop, round_budget
        from gateway.registry import SkillRegistry
        from gateway.session import Session
        from gateway.skill import CallContext
        from core.config import OLLAMA_URL, CODING_MODEL

        # Build a focused registry from the gateway's real skill impls.
        reg = SkillRegistry()
        missing = []
        for nm in _CODING_TOOLS:
            skill = gateway.registry.get(nm)
            if skill is not None:
                reg.add(skill)
            else:
                missing.append(nm)
        if missing:
            logger.info(f"coding_agent: gateway lacks tools {missing} (continuing)")
        if len(reg) == 0:
            return SubAgentResult(
                output="[error] no coding tools available in the gateway registry",
                status="error",
            )

        try:
            llm = await ollama_llm(OLLAMA_URL, fallback_model=None)  # no qwen3:0.6b degrade
        except Exception as e:
            return SubAgentResult(output=f"[error] failed to init coding LLM: {e}", status="error")

        loop = AgentLoop(
            reg, llm,
            model=self.model,
            temperature=0.2,          # low — deterministic code
            num_ctx=16384,
            max_tool_rounds=round_budget("ZARA_ROUNDS_CODER", 20),
            owner="Owner",
            persona=_CODING_SYSTEM_PROMPT,
            identity="You are Rhea, Owner's coding specialist — NOT Zara.",
        )
        session = Session(chat_id or 0)
        ctx = CallContext(gateway=gateway, session=session, chat_id=chat_id)

        logger.info(f"coding_agent ({self.model}) starting task ({len(task)} chars)")
        try:
            result = await loop.run_turn(session, task, ctx=ctx)
        except Exception as e:
            logger.exception("coding_agent loop failed")
            return SubAgentResult(output=f"[error] coding agent crashed: {e}", status="error")

        # ── Verify-until-green loop ──────────────────────────────────
        # The reliability edge over a one-shot coder: don't stop at "I
        # wrote it." Keep giving the coder self-review turns (same
        # session, history carried) until BOTH hold:
        #   (a) the turn had no tool errors, AND
        #   (b) it actually ran a verification (a successful run_command —
        #       compile/test/execute), so the claim of "it works" is
        #       backed by a real run, not the model's say-so.
        # Bounded by MAX_VERIFY_PASSES so a stubbornly-broken task can't
        # loop forever — we then return honestly as "partial".
        verify_passes = 0
        edited = _made_edits(result)
        written = _written_paths(result)  # accumulate across all turns
        while verify_passes < self.MAX_VERIFY_PASSES:
            ran_ok = _ran_verification(result)
            had_errors = bool(result.errors) or result.rounds >= loop.max_tool_rounds
            # Green = the work was verified by a real run and nothing errored.
            # If the coder made NO edits AND nothing went wrong (e.g. a
            # read-only/answer task), there's nothing to verify — accept
            # and stop.
            #
            # Important: when errors hit OR max-rounds was reached, do NOT
            # short-circuit on `not edited`.  Those signals mean the coder
            # tried-and-failed-to-edit, which is exactly what the verify
            # nudge below is for.  Skipping the nudge in that case was the
            # second half of the 2026-08-03 silent-success bug: 0 files +
            # 1 error + max-rounds, verify_passes never incremented.
            claims = _claims_work(result)
            # "no edits + no errors" only means "read-only task, nothing to
            # verify" when the reply ALSO doesn't claim it changed something.
            # Without that clause this was the fabrication exit: claim the
            # fix, make no edit, break, return status="success".
            if (ran_ok and not had_errors) or (
                    not edited and not had_errors and not claims):
                break
            verify_passes += 1
            if not edited and claims:
                nudge = (
                    "STOP. You did NOT call a single edit tool this turn, so "
                    "you have not changed any file, and you did not run "
                    "anything, so you have not verified anything either — "
                    "your reply claims otherwise. If the task needs a change, "
                    "make it NOW with write_file/edit_file and then verify it "
                    "with run_command. If it genuinely needs no change, say "
                    "so plainly and do NOT claim you fixed, changed, ran or "
                    "verified anything.")
            elif ran_ok and had_errors:
                nudge = (
                    "Some of your tool calls errored or you ran out of rounds. "
                    "Find what's still broken, fix it, and re-run the "
                    "verification with run_command until it passes (exit_code 0)."
                )
            else:  # never actually verified
                nudge = (
                    "You have NOT yet verified your work with a real run. Run "
                    "the code or its tests now with run_command (e.g. "
                    "'python -m py_compile <file>', 'python tests/test_x.py', "
                    "'pytest -q'), read the exit code + output, and fix anything "
                    "that fails. Do not claim it works until run_command shows it."
                )
            nudge += (
                " When it genuinely passes, give your final summary: what you "
                "changed and the exact verification result you saw."
            )
            logger.info(f"coding_agent: verify pass {verify_passes} "
                        f"(ran_ok={ran_ok} had_errors={had_errors})")
            try:
                result2 = await loop.run_turn(session, nudge, ctx=ctx)
            except Exception:
                logger.exception("coding_agent verify pass failed")
                break
            for p in _written_paths(result2):
                if p not in written:
                    written.append(p)
            if result2.assistant_text:
                result = result2
            edited = edited or _made_edits(result2) or bool(written)

        # ── Self-directed continuation (opt-in) ─────────────────────
        # If Rhea ends her reply with "CONTINUE: <plan>", she has chosen
        # to give herself another working pass — re-check, extend, polish.
        # Same session (history carried), bounded by MAX_SELF_PASSES.
        self_passes = 0
        while self_passes < self.MAX_SELF_PASSES:
            m = _CONTINUE_RE.search(result.assistant_text or "")
            if not m:
                break
            plan = m.group(1).strip()[:300]
            self_passes += 1
            logger.info(
                f"coding_agent: self-continuation {self_passes}/"
                f"{self.MAX_SELF_PASSES}: {plan[:80]!r}")
            try:
                result2 = await loop.run_turn(session, (
                    f"You chose to continue with: {plan}\n"
                    "Do it now. Verify anything you change with run_command. "
                    "Then give an updated FINAL summary covering everything "
                    "done in this task. Only add another 'CONTINUE:' line if "
                    "you truly need one more pass."), ctx=ctx)
            except Exception:
                logger.exception("coding_agent self-continuation failed")
                break
            for p in _written_paths(result2):
                if p not in written:
                    written.append(p)
            if result2.assistant_text:
                result = result2
            edited = edited or _made_edits(result2) or bool(written)

        # Row 5 honest self-repair: if the coder genuinely hit a ceiling
        # (empty reply / round cap / partial-with-errors), spend ONE reframe
        # turn in the same session -- "step back, do only the smallest first
        # step, verify it" -- before the human handoff fires. This recovers the
        # kimi "empty on big payload" failure mode (decompose -> first step)
        # and a stuck round-cap, honestly, with the same capable model -- no
        # fabricating fallback. Bounded to one pass; gated by
        # ZARA_CODER_SELF_REPAIR (default on).
        from core.config import CODER_SELF_REPAIR
        if CODER_SELF_REPAIR:
            why = _ceiling_hit(result, loop.max_tool_rounds, written)
            if why:
                logger.info(f"coding_agent: self-repair reframe (why={why})")
                reframe = (
                    "Your last attempt didn't complete. Step back and do ONLY "
                    "the smallest first step that makes real progress on the "
                    "original task, then verify it with run_command (it must "
                    "exit 0) and report. Don't try to do everything at once "
                    "-- one concrete step, verified.")
                try:
                    result2 = await loop.run_turn(session, reframe, ctx=ctx)
                except Exception:
                    logger.exception("coding_agent self-repair failed")
                    result2 = None
                if result2 is not None:
                    for p in _written_paths(result2):
                        if p not in written:
                            written.append(p)
                    if result2.assistant_text:
                        result = result2
                    edited = edited or _made_edits(result2) or bool(written)

        verified = _ran_verification(result) and not result.errors
        out = (result.assistant_text or "").strip()
        # never leak an unspent CONTINUE marker to Owner
        out = _CONTINUE_RE.sub("", out).strip()
        if not out:
            # The model finished without closing prose. Don't hand back a bare
            # "(coder produced no text)" — report what it actually built (and
            # the files get delivered as attachments / download links).
            if written:
                vs = "verified ✅" if verified else "not verified yet ⚠️"
                out = ("Built it — but I didn't write a summary. Files "
                       "created/edited:\n"
                       + "\n".join(f"• `{p}`" for p in written)
                       + f"\n\nVerification: {vs}.")
            else:
                out = ("[error] I returned nothing and made no edits — likely a "
                       "model hiccup on a big task. Try again or break it into "
                       "smaller steps.")
        if edited and not verified and not out.startswith("[error]"):
            out += (
                "\n\n⚠️ Note: I could not fully verify this with a passing "
                "run within the verify budget — treat it as unverified and "
                "check before relying on it."
            )
        # A no-edit turn used to be "success" unconditionally, so a coder
        # that claimed a fix it never made reported success to Owner. If it
        # STILL claims work after the verify passes and no file was touched,
        # the claim is false: say so, in place, and don't call it success.
        fabricated = (not edited) and not written and _claims_work(result)
        if fabricated:
            logger.warning(
                "coding_agent: reply claims work but ZERO edits were made "
                "(chat=%s): %r", chat_id, out[:200])
            out = (
                "⚠️ I did NOT change any file — nothing was fixed and nothing "
                "was verified. My summary below is not backed by any edit or "
                "run, so treat it as wrong:\n\n" + out)
        status = ("partial" if fabricated
                  else ("success" if verified or not edited else "partial"))
        # Attach the files the coder produced so they're delivered (download
        # links / native attachments), not just named.
        import os as _os
        files = [p for p in written if _os.path.isfile(_os.path.expanduser(p))]
        # Hand-to-frontier bridge (#2): when Rhea genuinely hit her ceiling,
        # append a paste-ready block so Owner can hand the task to a frontier
        # coding agent instead of accepting unverified/faked work. Gated by
        # ZARA_CODER_HANDOFF (default on).
        from core.config import CODER_HANDOFF_BRIDGE
        if CODER_HANDOFF_BRIDGE:
            handoff = _maybe_handoff(
                task, model=self.model, rounds=result.rounds,
                max_rounds=loop.max_tool_rounds, written=written,
                n_errors=len(result.errors), status=status, out=out,
                repo_path=_os.getcwd())
            if handoff:
                out += handoff
                logger.info("coding_agent: emitted hand-to-frontier handoff "
                            f"(status={status} rounds={result.rounds}/"
                            f"{loop.max_tool_rounds} errors={len(result.errors)})")
        logger.info(
            f"coding_agent done: rounds={result.rounds} tools={len(result.tool_calls)} "
            f"errors={len(result.errors)} verify_passes={verify_passes} "
            f"verified={verified} edited={edited} files={len(files)}"
        )
        return SubAgentResult(output=out, status=status, files=files,
                              tool_calls=len(result.tool_calls or []),
                              rounds=getattr(result, "rounds", 0))


_coding_agent = CodingAgent()
register(_coding_agent)
