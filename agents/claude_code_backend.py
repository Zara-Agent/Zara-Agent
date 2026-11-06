#!/usr/bin/env python3
"""Run Rhea's coding tasks through the Claude Code CLI instead of the loop.

Claude Code drives its own read/edit/test cycle, which is exactly where the
in-house coder was weakest -- on 2026-08-16 it repeatedly reported "the
command failed because pipes aren't allowed" and stopped. It talks to
anthropic_shim on :11436, so this runs on the NVIDIA key with no Anthropic
billing.

ISOLATION: every task runs in its own `git worktree` on its own branch under
/tmp, never the live tree at /opt/zara. So a coder that goes
wrong cannot damage the running bot, and the work survives as a branch you
can inspect or delete. This is also, incidentally, the sub-agent isolation
gap (roadmap 1.2) for the one agent that actually writes files: it is a
separate process, so a crash cannot take the gateway down with it.

Enable with ZARA_CODER_BACKEND=claude_code. Anything else keeps the existing
AgentLoop path, so reverting is one env var.
"""
from __future__ import annotations

import asyncio
import json
import logging

from agents.fabrication import (  # noqa: E402
    FABRICATION_BANNER, claims_work,
)
import os
import shutil
import time
import uuid
from pathlib import Path

logger = logging.getLogger(__name__)

REPO = os.environ.get("ZARA_REPO", "/opt/zara")
CLAUDE_BIN = os.environ.get(
    "CLAUDE_CODE_BIN", "/opt/zara-data/.npm-global/bin/claude")

# ── provider ───────────────────────────────────────────────────────────────
# Rhea talks the native Anthropic Messages API. Two ways to serve it:
#
#   PRIMARY   agentrouter.org, which speaks /v1/messages natively. No
#             translation layer, no thinking-suppression hack, and Claude
#             Code stops printing `unrecognized_model` because the model
#             really is a Claude id.
#   FALLBACK  anthropic_shim.py on :11436, which translates Anthropic ->
#             OpenAI and forwards to NVIDIA NIM (nemotron). Kept because
#             agentrouter is a single external dependency and losing it
#             would otherwise take Rhea out entirely; the shim runs on the
#             box and only needs NIM to be up.
#
# Provider choice is made per run by _pick_provider(), which probes the
# primary cheaply. ZARA_CODER_PROVIDER=shim|agentrouter|auto (default auto)
# forces one, which is also the revert path.
AR_URL = os.environ.get("AGENTROUTER_URL", "https://agentrouter.org").rstrip("/")
AR_MODEL = os.environ.get("AGENTROUTER_MODEL", "claude-opus-5")

SHIM_URL = os.environ.get("ANTHROPIC_BASE_URL", "http://127.0.0.1:11436")
MODEL = os.environ.get("ANTHROPIC_MODEL", "nvidia/nemotron-3-super-120b-a12b")


def _ar_key() -> str:
    return (os.environ.get("AGENTROUTER_API_KEY") or "").strip()


#: agentrouter rejects unknown clients with 401 "unauthorized client
#: detected" -- it gates on User-Agent, not just the key. The real CLI sends
#: its own claude-cli UA and passes; our own health probe has to say so
#: explicitly or it will look like a bad key. Cost us a wrong diagnosis once.
_AR_UA = os.environ.get("AGENTROUTER_UA", "claude-cli/2.1.0 (external, cli)")

# 900s let a doomed run burn 15 minutes of quota unnoticed on 2026-08-16.
# Fail fast; raise per-task for something genuinely large.
TIMEOUT = int(os.environ.get("ZARA_CODER_TIMEOUT", "420"))

#: Where an agent's deliverables are kept after its worktree is dropped.
#: On /mnt deliberately — root is small and these accumulate.
ARTIFACT_DIR = os.environ.get(
    "ZARA_ARTIFACT_DIR", "/opt/zara-data/zara_artifacts")
# Claude Code assumes 200k for an unrecognised model and grows context until
# it hits that. super-120b is ~2-3.6s at small context and 100s+ at 130k, so
# the assumed ceiling is far past the point the model stays usable.
MAX_CONTEXT = os.environ.get("CLAUDE_CODE_MAX_CONTEXT_TOKENS", "60000")
# One coding run at a time. Nothing prevented two concurrent runs before.
_RUN_LOCK = asyncio.Lock()
WORKTREE_ROOT = os.environ.get("ZARA_CODER_WORKTREES", "/tmp/rhea-worktrees")

# 2026-11-06 (Owner): Rhea runs ON the Pi. She may call the Pi's own local
# services (factory :7123, etc.) over localhost -- still no outside network.
# Security (2026-11-06 review): prefix rules must pin host:PORT/ so that
# "http://localhost@evil.com" or "http://localhost.evil.com" cannot match.
_LOCAL_PORTS = (7123, 8090, 8765, 8078, 8092, 8093)
_LOCAL_HTTP = [f"Bash(curl {f}{q}http://{h}:{port}/*)"
               for h in ("127.0.0.1", "localhost") for port in _LOCAL_PORTS
               for q in ("", "'", '"')
               for f in ("", "-s ", "-sS ")] + ["Bash(python3 scripts/factory_local.py*)"]
# GET only: anything that sends a body, changes the method or writes a file is
# denied (deny beats allow), so injected text cannot POST to local services.
_CURL_DENY = ",".join(f"Bash(curl{w}{flag}*)" for w in (" ", " * ")
                      for flag in ("-d", "--data", "-X", "--request", "-F", "--form", "-T",
                                   "--upload-file", "-o", "--output", "-O", "-K", "--config"))

# Read/edit/test only. No network, no installs, no deletes -- the coder gets
# what it needs to fix and verify code and nothing that can reach outward.
_WRITE_PROFILE = ",".join([
    "Read", "Edit", "Write", "Glob", "Grep",
    "Bash(python3*)", "Bash(pytest*)", "Bash(ls*)", "Bash(cat*)",
    "Bash(head*)", "Bash(tail*)", "Bash(grep*)", "Bash(find*)",
    "Bash(git diff*)", "Bash(git status*)",
] + _LOCAL_HTTP)

# Look but do not touch. For agents whose job is analysis: they get real file
# access so they stop guessing at contents, and no way to change anything.
_READ_PROFILE = ",".join([
    "Read", "Glob", "Grep",
    "Bash(ls*)", "Bash(cat*)", "Bash(head*)", "Bash(tail*)",
    "Bash(grep*)", "Bash(find*)", "Bash(git log*)", "Bash(git diff*)",
])

_WHERE_YOU_ARE = (
    "ENVIRONMENT: you are running ON Owner's Raspberry Pi 5 (hostname rpi5, user youruser) "
    "right now. You do NOT need ssh and must never try it: every path like /home/user/... "
    "or /opt/zara-data/... is local, and the Pi's services are on localhost "
    "(e.g. shorts-factory http://127.0.0.1:7123). Run commands yourself with your Bash tool; "
    "allowed: python3, pytest, ls/cat/head/tail/grep/find, git diff/status, and GET-only "
    "curl to http://127.0.0.1:<port>/. To queue or start factory work use "
    "`python3 scripts/factory_local.py jobs|backlog|queue \"manga: <Series>|ch<N>\"|run`. Do not hand commands back to Owner to run -- "
    "if a command is denied, say exactly which one and why.\n\n")

PROFILES = {"write": _WRITE_PROFILE, "read": _READ_PROFILE}

ALLOWED_TOOLS = os.environ.get("ZARA_CODER_ALLOWED_TOOLS", _WRITE_PROFILE)

# Exploratory tasks are what blew up: the model read its way to 133k tokens
# and never converged. Nudge toward the files named in the task.
_SCOPE_HINT = (
    "\n\nWork from the files named above. Read only what you need — do not "
    "survey the whole codebase. If you cannot find the cause within a few "
    "files, stop and say what you checked and what you would need, rather "
    "than reading more."
)



#: Appended to UI/web tasks. The design references are in the repo's
#: CLAUDE.md, but at line 1563 of 1633 -- the tail of the context window,
#: which a non-Claude model on the shim will not act on. _SCOPE_HINT already
#: showed that task-appended instructions land; this is the same lever.
#:
#: Written as REJECTIONS of specific defaults rather than "be tasteful",
#: because the failure is not lack of effort, it is reaching for the same
#: template every time. Measured 2026-08-23 21:18: a coffee-brand site that
#: passed tag-balance, non-empty and render checks and was still #8B4513 on
#: white, 4.2KB, no hero. None of the harness checks can see design.
_DESIGN_HINT = (
    "\n\nDESIGN BAR — this is judged on how it LOOKS, and the automated "
    "checks cannot see that, so they are not the bar.\n"
    "Do NOT ship the default AI-generated look. Specifically avoid: centred "
    "black text on a white page; one generic accent colour; a row of "
    "identical evenly-spaced cards; a purple gradient; glassmorphism; a page "
    "that opens with a heading instead of a hero.\n"
    "Instead, commit to actual decisions:\n"
    "- A real palette: background, surface, text, muted-text and at least "
    "one accent, defined as CSS custom properties, plus a dark-mode block. "
    "Pick colours that belong to THIS brand, not defaults.\n"
    "- A type scale with a genuinely large display size for the hero, and a "
    "clear step down to body text. Set line-height and letter-spacing.\n"
    "- Density and rhythm: consistent spacing scale, generous section "
    "padding, content held to a max-width so lines stay readable.\n"
    "- An opening hero that carries the brand -- not just an <h1>.\n"
    "- One or two considered transitions/animations, wrapped in a "
    "prefers-reduced-motion guard.\n"
    "- Responsive down to a phone without horizontal scrolling.\n"
    "The repo's CLAUDE.md has the smoothui.dev / aicss.dev / shadcn notes and "
    "the 'AI Design Slop' reference -- read that section before styling. For "
    "a self-contained HTML page you cannot import those libraries: take the "
    "design DECISIONS (spacing, motion curves, type scale, state treatments) "
    "and write plain HTML/CSS.\n"
    "Before you finish, re-read your own page and name one thing that would "
    "make a designer call it generic, then fix it."
)

#: Task words that mean "a human is going to LOOK at this".
_UI_TASK_WORDS = (
    "website", "web site", "webpage", "web page", "landing", "portfolio",
    "html", "css", "ui", "ux", "front-end", "frontend", "design", "styling",
    "stylesheet", "dashboard", "component", "page for", "site for", "theme",
    "layout", "brand",
)


def _is_ui_task(task: str) -> bool:
    """True if the task will be judged by eye."""
    low = (task or "").lower()
    return any(w in low for w in _UI_TASK_WORDS)


class ClaudeCodeUnavailable(RuntimeError):
    """Raised so the caller can fall back to the in-house loop."""


def available() -> bool:
    return bool(CLAUDE_BIN) and Path(CLAUDE_BIN).exists()


#: Provider errors the CLI reports as ordinary output rather than a non-zero
#: exit. The CLI exits 0 and prints the upstream refusal, so nothing raises
#: and `except Exception` never fires -- which is how Nova returned
#: "Failed to authenticate. API Error: 403 user quota is not enough" as a
#: 114-character *briefing* twice on 2026-08-22 instead of falling back.
_PROVIDER_ERROR_MARKERS = (
    "quota is not enough",
    "usage limit",
    "insufficient_quota",
    "failed to authenticate",
    "api error: 401",
    "api error: 403",
    "api error: 429",
    "rate limit",
    "unauthorized client detected",
)


def _quota_or_auth_error(text: str) -> bool:
    """Is this text an upstream quota/auth refusal rather than real work?

    Deliberately narrow. A coder legitimately discussing rate limits in a
    code review must not be misread as a provider failure, so the markers
    are provider error strings, not topic words. Only consulted on SHORT
    replies (see _run_locked) for the same reason.
    """
    low = (text or "").lower()
    return any(m in low for m in _PROVIDER_ERROR_MARKERS)


async def _ar_healthy(timeout: float = 25.0) -> bool:
    """Can agentrouter actually SERVE a completion right now?

    This used to check /v1/models and stop there. That was the wrong test and
    it cost Nova two briefings on 2026-08-22: /v1/models is free, so it kept
    returning 200 with our model listed while real inference returned
    ``403 user quota is not enough``. The probe passed, the run proceeded, and
    the CLI came back in 4 seconds with an error string instead of a briefing.

    So spend a couple of tokens -- a real completion is the only thing that
    exercises quota, and quota is the failure mode we actually have.

    ``thinking: disabled`` is load-bearing, not a nicety. claude-opus-5 is a
    thinking model: with thinking on, ``max_tokens: 1`` still took **38s**
    (it burns thinking tokens before the cap applies), which blew a 20s
    probe budget and made _pick_provider fall back for EVERY agent -- a
    health check that reports permanent illness. Disabled, the same call is
    2.4s.
    """
    key = _ar_key()
    if not key:
        return False
    try:
        import aiohttp
    except Exception:  # noqa: BLE001
        return False
    try:
        async with aiohttp.ClientSession() as s:
            async with s.post(
                f"{AR_URL}/v1/messages",
                headers={"Authorization": f"Bearer {key}",
                         "x-api-key": key,
                         "anthropic-version": "2023-06-01",
                         "Content-Type": "application/json",
                         "User-Agent": _AR_UA},
                json={"model": AR_MODEL, "max_tokens": 4,
                      "thinking": {"type": "disabled"},
                      "messages": [{"role": "user", "content": "hi"}]},
                timeout=aiohttp.ClientTimeout(total=timeout),
            ) as r:
                body = await r.text()
                if r.status != 200:
                    logger.warning(
                        "claude_code: agentrouter probe -> %s %s",
                        r.status, body[:200].replace("\n", " "))
                    return False
        # A 200 whose body is an error payload counts as unhealthy: the
        # gateway answers 200 and puts the refusal in the body.
        if _quota_or_auth_error(body):
            logger.warning("claude_code: agentrouter 200 but body is an "
                           "error: %s", body[:200].replace("\n", " "))
            return False
        return True
    except Exception as e:  # noqa: BLE001
        # Log the type as well: an asyncio timeout stringifies to "" and the
        # bare "probe failed ()" it produced was unreadable.
        logger.warning("claude_code: agentrouter probe failed (%s: %s)",
                       type(e).__name__, e)
        return False


async def _pick_provider(agent: str = "coder") -> tuple[str, str, str]:
    """Return (label, base_url, model) for this run.

    Per-AGENT, because three agents share this backend -- coder (Rhea),
    ml_intern (Nova) and reasoner (Sia) -- and one global switch moved all
    three onto agentrouter at once. Nova's twice-daily briefing is scheduled
    and unattended, so she is the one that must not sit on a provider with
    exhaustible quota. ZARA_<AGENT>_PROVIDER wins over ZARA_CODER_PROVIDER,
    which stays the global default.

    Probed per run, not cached: a run is minutes long and costs far more than
    the probe, and a stale "agentrouter is fine" would fail every request in
    the run rather than one probe.
    """
    specific = os.environ.get(f"ZARA_{agent.upper()}_PROVIDER")
    forced = (specific or os.environ.get("ZARA_CODER_PROVIDER")
              or "auto").strip().lower()
    if forced == "shim":
        return "shim", SHIM_URL, MODEL
    if forced == "agentrouter":
        # Explicitly forced: honour it and let the run fail loudly rather
        # than silently serving a different model than was asked for.
        return "agentrouter", AR_URL, AR_MODEL
    if forced not in ("auto", ""):
        logger.warning("claude_code: unknown ZARA_CODER_PROVIDER %r, using "
                       "auto", forced)
    if await _ar_healthy():
        return "agentrouter", AR_URL, AR_MODEL
    logger.info("claude_code: agentrouter unavailable -> anthropic_shim/NIM")
    return "shim", SHIM_URL, MODEL


async def _sh(*args, cwd: str | None = None, timeout: int = 120) -> tuple[int, str]:
    p = await asyncio.create_subprocess_exec(
        *args, cwd=cwd,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    try:
        out, _ = await asyncio.wait_for(p.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        p.kill()
        raise
    return p.returncode or 0, (out or b"").decode(errors="replace")


async def _make_worktree(tag: str) -> tuple[str, str]:
    """A worktree on a fresh branch. Returns (path, branch)."""
    Path(WORKTREE_ROOT).mkdir(parents=True, exist_ok=True)
    branch = f"rhea/{tag}"
    path = str(Path(WORKTREE_ROOT) / tag)
    rc, out = await _sh("git", "worktree", "add", "-b", branch, path,
                        cwd=REPO, timeout=300)
    if rc != 0:
        raise ClaudeCodeUnavailable(f"git worktree failed: {out[:300]}")
    return path, branch


async def _drop_worktree(path: str) -> None:
    """Remove the worktree dir; the BRANCH is kept so work is never lost."""
    try:
        await _sh("git", "worktree", "remove", "--force", path,
                  cwd=REPO, timeout=120)
    except Exception:                                          # noqa: BLE001
        shutil.rmtree(path, ignore_errors=True)


async def run_task(task: str, *, profile: str = "write",
                   agent: str = "coder") -> dict:
    """Run one task in an isolated worktree. Returns a dict for SubAgentResult.

    profile: "write" (read/edit/test) or "read" (analysis, no Edit/Write).
    agent:   which sub-agent is calling, so ZARA_<AGENT>_PROVIDER can pin a
             provider per agent instead of all three sharing one switch.
    Keys: output, status, files (changed paths), branch, diff.
    """
    if not available():
        raise ClaudeCodeUnavailable(f"claude CLI not found at {CLAUDE_BIN}")
    # Queue behind the running task instead of bouncing it: Rhea/Sia/Zoya share
    # one lock, so a second request used to come back "[busy]", count as a failed
    # attempt and spam Owner with closer alerts.
    _waited = 0.0
    _cap = float(os.environ.get("ZARA_CODER_QUEUE_S", "900"))
    while _RUN_LOCK.locked() and _waited < _cap:
        await asyncio.sleep(3)
        _waited += 3
    if _RUN_LOCK.locked():
        return {"output": "[busy] another coding task is already running — "
                          "try again when it finishes",
                "status": "error", "files": [], "branch": None}
    async with _RUN_LOCK:
        r = await _run_locked(task, profile, agent)
        # Provider refused (quota/auth) rather than did the work. The CLI
        # exits 0 with the refusal as its output, so this cannot be caught by
        # the caller's `except Exception` -- retry once on the other provider
        # instead of handing an error string back as a result.
        if r.pop("_provider_failed", False):
            other = "shim" if r.get("_provider") == "agentrouter" \
                else "agentrouter"
            logger.warning("claude_code: %s refused (quota/auth) — retrying "
                           "%s on %s", r.get("_provider"), agent, other)
            prev = os.environ.get("ZARA_CODER_PROVIDER")
            os.environ["ZARA_CODER_PROVIDER"] = other
            try:
                r2 = await _run_locked(task, profile, agent,
                                       force_provider=other)
            finally:
                if prev is None:
                    os.environ.pop("ZARA_CODER_PROVIDER", None)
                else:
                    os.environ["ZARA_CODER_PROVIDER"] = prev
            r2.pop("_provider_failed", None)
            r2.pop("_provider", None)
            return r2
        r.pop("_provider", None)
        return r


async def _run_locked(task: str, profile: str, agent: str = "coder",
                      *, force_provider: str | None = None) -> dict:
    tag = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    path, branch = await _make_worktree(tag)
    if force_provider == "shim":
        provider, base_url, model = "shim", SHIM_URL, MODEL
    elif force_provider == "agentrouter":
        provider, base_url, model = "agentrouter", AR_URL, AR_MODEL
    else:
        provider, base_url, model = await _pick_provider(agent)
    if provider == "agentrouter":
        auth = _ar_key()
    else:
        auth = os.environ.get("ANTHROPIC_AUTH_TOKEN", "dummy")
    env = {
        **os.environ,
        "ANTHROPIC_BASE_URL": base_url,
        "ANTHROPIC_AUTH_TOKEN": auth,
        # Claude Code reads the key from either name depending on version;
        # set both so a CLI upgrade cannot silently fall back to an
        # unauthenticated request (which agentrouter answers with a 401 that
        # reads like a client problem).
        "ANTHROPIC_API_KEY": auth,
        "ANTHROPIC_MODEL": model,
    }
    if provider == "agentrouter":
        # A real Claude id, so let Claude Code use the model's own context
        # window instead of the nemotron clamp below. Drop any inherited
        # override rather than leaving the 60k cap in place.
        env.pop("CLAUDE_CODE_MAX_CONTEXT_TOKENS", None)
        env.pop("CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT", None)
    else:
        # The shim's backend is not a model Claude Code knows, so it would
        # otherwise refuse to assume a context window.
        env["CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT"] = "1"
        env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] = MAX_CONTEXT
    logger.info("claude_code: agent=%s provider=%s model=%s branch=%s",
                agent, provider, model, branch)
    started = time.perf_counter()
    try:
        # An allowlist does not deny what it omits -- it only withholds
        # pre-approval, and acceptEdits then approves the edit anyway. Sia
        # wrote a file on the "read" profile because of exactly that. Deny
        # writes explicitly and drop the blanket edit approval.
        _task = _WHERE_YOU_ARE + task + _SCOPE_HINT
        if _is_ui_task(task):
            _task += _DESIGN_HINT
            logger.info("claude_code: UI task — design bar appended")
        _args = [CLAUDE_BIN, "-p", _task,
                 "--model", model,
                 "--allowedTools", PROFILES.get(profile, ALLOWED_TOOLS)]
        if profile == "read":
            _args += ["--permission-mode", "default",
                      "--disallowedTools", "Write,Edit,NotebookEdit"]
        else:
            _args += ["--permission-mode", "acceptEdits", "--disallowedTools", _CURL_DENY]
        p = await asyncio.create_subprocess_exec(
            *_args, cwd=path, env=env,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        try:
            raw, _ = await asyncio.wait_for(p.communicate(), timeout=TIMEOUT)
        except asyncio.TimeoutError:
            p.kill()
            await _drop_worktree(path)
            return {"output": f"[error] coder timed out after {TIMEOUT}s",
                    "status": "error", "files": [], "branch": None}

        out = (raw or b"").decode(errors="replace").strip()
        # Claude Code prints an unrecognized-model notice on stderr; harmless.
        out = "\n".join(l for l in out.splitlines()
                        if "unrecognized_model" not in l).strip()

        # Provider refusal, not work. Only checked on SHORT replies: a real
        # code review may legitimately discuss rate limits, and misreading
        # that as a provider failure would throw away a good run. A refusal
        # is always tiny -- Nova's was 114 chars in 4 seconds against a
        # normal 65-330s -- so the length bound costs nothing and removes
        # the false-positive class entirely.
        if len(out) <= 400 and _quota_or_auth_error(out):
            await _drop_worktree(path)
            logger.warning("claude_code: %s refused after %dms: %s",
                           provider, int((time.perf_counter() - started) * 1000),
                           out[:160].replace("\n", " "))
            return {"output": f"[error] {provider} refused: {out[:200]}",
                    "status": "error", "files": [], "branch": None,
                    "_provider_failed": True, "_provider": provider}

        _checks_failed = False
        # What actually changed -- ground truth, not the coder's word for it.
        # -uall: without it git collapses a wholly-new directory into a
        # single "portfolio/" entry, so the artifact save, the harness
        # checks and the render gate all saw a path with no file suffix and
        # skipped it — the coder built a page and nothing downstream could
        # find it.
        _, status_out = await _sh("git", "status", "--porcelain", "-uall",
                                  cwd=path, timeout=60)
        files = [l[3:].strip() for l in status_out.splitlines() if l.strip()]
        _, diff = await _sh("git", "diff", cwd=path, timeout=60)

        if files:
            await _sh("git", "add", "-A", cwd=path, timeout=120)
            await _sh("git", "-c", "user.name=Rhea",
                      "-c", "user.email=rhea@zara.local",
                      "commit", "-q", "-m", f"rhea: {task[:60]}",
                      cwd=path, timeout=120)

        ms = int((time.perf_counter() - started) * 1000)
        logger.info("claude_code: %d file(s) changed on %s in %dms",
                    len(files), branch, ms)

        # Fabrication gate. `files` is git ground truth for this worktree, so
        # "zero changed" is not a guess. status was already downgraded to
        # "partial" below, but the OUTPUT was handed back verbatim -- so a
        # reply reading "Fixed the add() function ... Verified by running the
        # script, which prints 'OK add(2,3)=5'" reached Owner unmarked while
        # the file was untouched (coder eval, 2026-08-18, reproduced twice).
        # A wrong status is survivable; a confident wrong ANSWER is not.
        if not files and profile != "read" and claims_work(out):
            logger.warning(
                "claude_code: reply claims work but git shows 0 changed "
                "files on %s -- prefixing the correction. reply=%r",
                branch, (out or "")[:200])
            out = FABRICATION_BANNER + (out or "")

        # Harness-run verification. The brief asked her to paste the output
        # of specific checks; she replied "All verification checks pass" and
        # pasted nothing. Telling her more firmly does not fix that — the
        # 2026-08-18 brief already said "do not claim a fix you have not
        # run" and the next reply asserted anyway. Prompt text is the
        # weakest layer in the stack.
        #
        # So we run them ourselves, on the files GIT says changed, and put
        # the real numbers under her summary. What she claims stops
        # mattering. A failing check also downgrades the status, so a green
        # "success" cannot sit on top of a broken artifact.
        try:
            from core.artifact_checks import check_files
            _chk = check_files([str(Path(path) / f) for f in files])
            if _chk["checked"]:
                _head = ("\n\n— harness checks (run by Zara, not by the agent) —\n"
                         if not _chk["failed"] else
                         f"\n\n⚠️ — harness checks: {_chk['failed']} FAILED "
                         f"(run by Zara, not by the agent) —\n")
                out = (out or "") + _head + _chk["report"]
                if _chk["failed"]:
                    logger.warning(
                        "claude_code: %d harness check(s) failed on %s",
                        _chk["failed"], branch)
                    _checks_failed = True
        except Exception as _e:  # noqa: BLE001
            logger.warning("claude_code: harness checks skipped: %s", _e)

        # Render gate. The structural checks above cannot see a page: the
        # 2026-08-19 portfolio was well-formed, balanced, and completely
        # blank because its script hid every section and never revealed
        # them. This loads the page in a real browser, lets the JS settle,
        # scrolls it, and asks the DOM how much text is actually visible.
        # Inconclusive (no driver) never fails a delivery.
        try:
            from core import render_check as _rc
            if _rc.available():
                for _f in files:
                    if Path(_f).suffix.lower() not in (".html", ".htm"):
                        continue
                    _v = _rc.check(Path(path) / _f)
                    if not _v["conclusive"]:
                        continue
                    out = (out or "") + "\n  " + _rc.describe(_v)
                    if not _v["ok"]:
                        logger.warning("claude_code: render gate FAILED on %s: %s",
                                       _f, _v["reason"])
                        _checks_failed = True
        except Exception as _e:  # noqa: BLE001
            logger.warning("claude_code: render gate skipped: %s", _e)

        # Copy the artifacts somewhere durable BEFORE the finally below
        # deletes the worktree. Until now `files` held paths RELATIVE to a
        # directory that no longer exists by the time anything tried to send
        # or preview them — which is why every page Rhea built reached Owner
        # as prose describing a file he never received.
        _artifacts = []
        try:
            # NOT `as _sh`: _sh is this module's shell runner, used for
            # every git call in this same function. Aliasing shutil to it
            # made _sh a function-local, so the earlier
            # `await _sh("git","status",...)` raised UnboundLocalError and
            # took the whole backend down to the fallback loop.
            import shutil as _shutil
            _keep = {".html", ".htm", ".svg", ".png", ".jpg", ".jpeg",
                     ".gif", ".webp", ".pdf", ".md", ".csv", ".json", ".txt"}
            _dest = Path(ARTIFACT_DIR) / (branch or "run").replace("/", "_")
            for _f in files:
                _src = Path(path) / _f
                if _src.suffix.lower() not in _keep or not _src.is_file():
                    continue
                _dest.mkdir(parents=True, exist_ok=True)
                _tgt = _dest / _src.name
                _shutil.copy2(_src, _tgt)
                _artifacts.append(str(_tgt))
            if _artifacts:
                logger.info("claude_code: saved %d artifact(s) to %s",
                            len(_artifacts), _dest)
        except Exception as _e:  # noqa: BLE001
            logger.warning("claude_code: could not save artifacts: %s", _e)

        return {
            "output": out or "(no output)",
            "artifacts": _artifacts,
            # No file changed and no explicit failure is not a success -- it
            # is the "announced it and stopped" pattern this backend exists
            # to avoid.
            "status": ("partial" if _checks_failed else
                       ("success" if (files or profile == "read")
                        else "partial")),
            "files": files,
            "branch": branch if files else None,
            "diff": diff[:4000],
        }
    finally:
        await _drop_worktree(path)
