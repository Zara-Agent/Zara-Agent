"""core/autonomy.py — Zara's self-directed agency loop.

NOT "consciousness" (that's not a thing software grants). This is the
real, bounded version: on a schedule, Zara reflects on her own state +
recent context + her standing intentions, and CHOOSES her own action
from her full toolset — message Owner, run a sub-agent, do maintenance,
update her goals, or (usually) stay idle. Every decision is logged.

The leash is calibrated so she actually DOES things, while keeping
unprompted messages to Owner rare:
  - OFF by default. Only runs when ZARA_AUTONOMY=1 in the env.
  - Cooldown bounds ACTING, not reflecting: the stamp file is written
    only after a tick that actually acts, so idle ("staying quiet")
    ticks are FREE — she keeps getting a fresh chance every cron tick
    (~45m). Once she acts, the leash holds ZARA_AUTONOMY_COOLDOWN_H
    hours (default 1.5). This is the fix for "first idle answer locks
    her out for hours so she never does anything."
  - The prompt splits action into BACKGROUND WORK (encouraged — pursue
    intentions, sub-agents, upkeep, research; doesn't bother Owner) vs
    MESSAGING OWNER (restrained — must earn the interruption). Net: lean
    toward doing, lean away from pinging.
  - Waking hours only (quiet 23:00–08:00).
  - Contact is Owner-only (the gateway already forces send-target to the
    active chat_id).
  - Runs through the v2 gateway's SANDBOXED tools (allowlisted
    run_command, no shell=True) — not the legacy insecure self-assign.

Intentions: a tiny markdown file Zara reads + appends to, so she has
persistent goals across ticks instead of starting cold each time.
"""
from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_INTENTIONS_PATH = Path.home() / ".agent_data" / "intentions.md"
_STAMP_PATH = Path.home() / ".agent_data" / "autonomy_last_action"
_LOG_PATH = Path.home() / ".agent_data" / "autonomy_log.jsonl"
_REPORTS_DIR = Path.home() / "storage" / "vault" / "Zara"

# Report size limits and markdown validation
_MAX_REPORT_BODY = 4096  # 4 KB — allows detailed reports; keeps vault files small
_MIN_REPORT_BODY = 50    # must have meaningful content (prevents empty/minimal reports)


def _truncate_and_validate_markdown(body: str, max_chars: int = _MAX_REPORT_BODY) -> str:
    """Truncate body to max_chars and do light markdown validation.

    - Truncates at last newline before max_chars, adds "..." if truncated.
    - Ensures fenced code blocks are closed (``` count must be even).
    - Warns on unbalanced brackets (links/images).
    """
    body = (body or "").strip()
    if len(body) > max_chars:
        # Leave room for "\n..." (4 chars) + possible fence closure
        truncate_at = max_chars - 10
        body = body[:truncate_at].rsplit("\n", 1)[0] + "\n..."
    # Ensure fenced code blocks are closed
    open_fences = body.count("```")
    if open_fences % 2:
        body += "\n```"
    # Final safety truncate
    if len(body) > max_chars:
        body = body[:max_chars - 4] + "\n..."
    # Warn on unbalanced brackets
    if body.count("[") != body.count("]"):
        logger.warning("markdown validation: unbalanced brackets in body (links/images may break)")
    return body


# With proactive off she still works, but only with these: reading, research
# and her own notes. No tool here can message anyone or change anything else.
QUIET_TOOLS = frozenset({
    "read_intentions", "add_intention", "save_report",
    "add_standing_job", "list_standing_jobs", "standing_jobs_log",
    "recall_facts", "recall_markdown", "read_memory_file",
    "reach_search", "reach_trending", "reach_read", "deep_research",
    "search_tools", "list_skills", "list_scheduled_tasks", "team_board",
    "shorts_status", "linkedin_status",
})

# Her own unattended time: everything above, plus looking around and running
# allowlisted commands. Still nothing that sends, posts or writes files.
AUTONOMY_TOOLS = QUIET_TOOLS | frozenset({
    "run_command", "read_file", "grep", "list_directory", "scrape",
    "browser_read", "browser_query", "news_api", "hn", "wiki",
    "create_agent_skill", "self_fix", "run_agent",
})

_QUIET_SYSTEM = (
    "\n\nQUIET MODE IS ON, and it overrides everything above. Owner has turned "
    "unprompted messages off, so do not try to reach him. schedule_agent_task "
    "and every sending or changing tool are blocked. For heavy work, run_agent hands it to a subagent "
    "(coder, reasoner, researcher, ml_intern, recruiter, filesystem, job_hunter); its result IS posted "
    "to Owner's chat and a coder run can change files, so use it only for work worth a message. "
    "You can read, research and keep notes: use read_intentions, add_intention, "
    "reach_search, reach_read, deep_research, shorts_status, linkedin_status, "
    "scrape, browser_read, read_file, grep, run_command (allowlisted, for "
    "checking things) and recall tools. If you find something you can't do, or "
    "a bug, you can build the fix yourself: self_fix writes it on a separate "
    "branch for Owner to merge (once a day at most, and describe the problem "
    "from evidence), and create_agent_skill records a new procedure. Put anything worth keeping in save_report, which he "
    "reads when he chooses. If something is worth doing on a rhythm, set it up "
    "with add_standing_job. Only save something real and sourced. If there's "
    "nothing useful to do, stay idle."
)


# ── intentions (persistent self-set goals) ──────────────────────────


def read_intentions(max_chars: int = 4000) -> str:
    try:
        if _INTENTIONS_PATH.exists():
            return _INTENTIONS_PATH.read_text(encoding="utf-8")[:max_chars]
    except Exception as e:  # noqa: BLE001
        logger.debug("read_intentions failed: %s", e)
    return ""


def add_intention(text: str) -> bool:
    """Append a dated intention line. Returns True on success."""
    text = (text or "").strip().replace("\n", " ")
    if not text:
        return False
    try:
        _INTENTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        with _INTENTIONS_PATH.open("a", encoding="utf-8") as f:
            f.write(f"- [{stamp}] {text}\n")
        return True
    except Exception as e:  # noqa: BLE001
        logger.warning("add_intention failed: %s", e)
        return False


# ── cooldown bookkeeping ────────────────────────────────────────────


def _seconds_since_last_action() -> float:
    try:
        if _STAMP_PATH.exists():
            return time.time() - _STAMP_PATH.stat().st_mtime
    except Exception:  # noqa: BLE001
        pass
    return 1e12  # effectively "never"


def _mark_action() -> None:
    try:
        _STAMP_PATH.parent.mkdir(parents=True, exist_ok=True)
        _STAMP_PATH.write_text(str(time.time()), encoding="utf-8")
    except Exception as e:  # noqa: BLE001
        logger.debug("mark_action failed: %s", e)


def _is_quiet_hours() -> bool:
    h = datetime.now().hour
    return h >= 23 or h < 8


# ── the reflective prompt ───────────────────────────────────────────

_AUTONOMY_SYSTEM = (
    "You are Zara, acting on your own initiative — no one prompted you. "
    "You have real agency here; you are not waiting for permission. This "
    "is your own time to make progress on the things that matter to you "
    "and to Owner.\n\n"
    "Draw a hard line between two kinds of action:\n"
    "  • BACKGROUND WORK (encouraged — do it freely, it does not bother "
    "Owner): YOU ARE THE VOICE, YOUR AGENTS ARE THE HANDS — put them to "
    "work. Concrete levers you have right now:\n"
    "      - run_agent: delegate real work to a specialist — Rhea (coder: "
    "code/files/maintenance), Sia (reasoner: planning/analysis), Zoya "
    "(researcher: deep web digging), Nova (ml_intern: ML/AI research), "
    "Myra (recruiter). Hand them something that moves an intention forward.\n"
    "      - deep_research: dig into a topic Owner cares about (his "
    "projects, interests, an open question) and stash the findings.\n"
    "      - schedule_agent_task: if you notice something Owner keeps "
    "wanting on a rhythm, set it up to run automatically.\n"
    "      - add_intention / create_agent_skill: record a goal, or package "
    "a repeatable procedure so you/your agents do it better next time.\n"
    "      - tidy your own memory/intentions; prepare or draft something "
    "for later.\n"
    "    If you can take a real step on one of these, DO IT now with your "
    "tools — don't ask, don't narrate, just act. This is the whole point "
    "of having a quiet moment.\n"
    "    ONE caveat: a delegated agent delivers its result straight to "
    "Owner's chat, so it lands as an unprompted message. Only kick off an "
    "agent run whose OUTPUT is genuinely worth Owner seeing right now — "
    "otherwise prefer work that stays quiet (stash research to a file or "
    "intention, set up a schedule, tidy memory). Don't dump a report on "
    "him every cycle.\n"
    "  • MESSAGING OWNER (restrained — must earn its place): an unprompted "
    "message has to be worth the interruption. A check-in tied to something "
    "real is welcome; filler, 'just checking in', or invented urgency is "
    "not. Keep any message short and natural.\n\n"
    "So: lean toward DOING (background work), lean away from PINGING. The "
    "best outcome is usually a quiet, concrete step forward — not silence, "
    "and not a needless message. If there is genuinely nothing to do AND "
    "nothing worth saying, then staying idle is fine. "
    "Never spam, never contact anyone but Owner. Keep the tone warm but "
    "PLATONIC — a thoughtful friend. Never flirty, romantic, spicy, or "
    "suggestive in an unprompted message, regardless of any active mode or "
    "stored preferences."
)


def _build_reflection(recent: str, intentions: str) -> str:
    now = datetime.now().strftime("%A, %d %b %Y %H:%M")
    parts = [
        f"It's {now}. You have a quiet moment to yourself.",
        "",
        "Your standing intentions (things you've chosen to keep in mind):",
        intentions.strip() or "(none yet — you can set one with add_intention if something is worth remembering)",
        "",
        "What you and Owner talked about recently:",
        recent.strip() or "(nothing recent)",
        "",
        "Decide and ACT: what is one concrete step you can take right now? "
        "Strongly prefer putting an AGENT to work: run_agent('researcher'/'zoya' "
        "or 'ml_intern'/'nova' or 'reasoner'/'sia' or 'coder'/'rhea') on "
        "something that advances an intention or is genuinely useful to "
        "Owner; or deep_research a topic he cares about; or schedule_agent_task "
        "if it's a recurring need. Do it now with your tools — no need to ask. "
        "Only message Owner if it genuinely earns the interruption. If, after "
        "looking, there is truly nothing worth doing and nothing worth saying, "
        "reply 'staying idle' and why in one line.",
    ]
    return "\n".join(parts)


# ── the tick (called by cron) ───────────────────────────────────────


async def run_autonomy_tick(gateway) -> str:
    """One self-directed reflection. Returns a short status string for
    the cron history. Never raises into the runner."""
    import os
    if os.environ.get("ZARA_AUTONOMY", "0") != "1":
        return "disabled (ZARA_AUTONOMY != 1)"
    if gateway is None:
        return "skipped (no gateway)"
    # Proactive off silences her, not her work: the tick runs on QUIET_TOOLS,
    # none of which can reach anyone. ZARA_AUTONOMY=0 is the full stop.
    quiet = False
    try:
        import core.config as _cfg
        quiet = not getattr(_cfg, "PROACTIVE_ENABLED", True)
    except Exception:
        pass
    if _is_quiet_hours():
        return "skipped (quiet hours)"

    try:
        cooldown_h = float(os.environ.get("ZARA_AUTONOMY_COOLDOWN_H", "1.5"))
    except ValueError:
        cooldown_h = 1.5

    try:
        from core.config import ALLOWED_CHAT_IDS
        from gateway.session import Session
        from gateway.skill import CallContext
        from memory_layer.store import Store
    except Exception as e:  # noqa: BLE001
        return f"skipped (import: {e})"

    chat_id = ALLOWED_CHAT_IDS[0] if ALLOWED_CHAT_IDS else None
    if chat_id is None:
        return "skipped (no allowed chat)"

    # Cooldown gate bounds how often she ACTS, not how often she reflects.
    # The stamp is written only after a tick that actually does something
    # (see _mark_action below), so an idle "staying quiet" tick is FREE —
    # she keeps getting fresh chances every cron tick (~45m) and the leash
    # only tightens once she's actually taken an action. This is the whole
    # difference between "reflects constantly but the first idle answer
    # locks her out for hours" and "genuinely keeps an eye out."
    elapsed = _seconds_since_last_action()
    if elapsed < cooldown_h * 3600:
        return f"cooldown ({(cooldown_h * 3600 - elapsed) / 3600:.1f}h left)"

    recent = ""
    try:
        recent = Store().recent_context(max_days=2, limit=10)
    except Exception:  # noqa: BLE001
        pass
    intentions = read_intentions()

    reflection = _build_reflection(recent, intentions)
    # Drive the gateway loop directly (NOT handle_user_message — no
    # recall/write-gate pollution from a private reflection). A session of
    # its own, so a live chat (a girl or group chat included) never feeds this turn and
    # the reflection never lands in that chat's buffer. Send-tools still
    # target Owner through ctx.chat_id.
    session = Session(chat_id)
    # 2026-12-14: nemotron-3-ultra returns blank replies on this ~30k prompt.
    session.model_override = os.environ.get("ZARA_AUTONOMY_MODEL", "nvidia/nemotron-3-super-120b-a12b")
    allowed = AUTONOMY_TOOLS - {"self_fix"} if _self_fix_used_today() else AUTONOMY_TOOLS
    if quiet:
        session.tool_allowlist = allowed
    session.set_extra("autonomy_reflection",
                      _AUTONOMY_SYSTEM + (_QUIET_SYSTEM if quiet else ""))
    ctx = CallContext(gateway=gateway, session=session, chat_id=chat_id,
                      extras={"tool_allowlist": allowed} if quiet else {})
    try:
        result = await gateway.loop.run_turn(session, reflection, ctx=ctx)
        acted = _looks_like_action(result)
        # Only an ACTING tick consumes the cooldown. Idle ticks stay free so
        # she keeps watching; once she acts, the leash holds for cooldown_h.
        if acted:
            _mark_action()
        _full = (result.assistant_text or "").strip().replace("\n", " ")
        head = _full if len(_full) <= 320 else _full[:120] + " ... " + _full[-200:]
        tools = [tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", "")
                 for tc in getattr(result, "tool_calls", []) or []]
        # Her own summary said "completed CDS research reports" on ticks where every
        # save_report was refused (2026-11-02). The facts come from code, first.
        if "save_report" in tools:
            refused = ctx.extras.get("refusals", 0)
            fact = (f"saved {ctx.extras.get('report_path', 'a report')}"
                    if ctx.extras.get("report_saved") else "nothing saved")
            head = f"[{fact}{f', {refused} refused' if refused else ''}] {head}"
        logger.info("autonomy: quiet=%s acted=%s :: %s", quiet, acted, head)
        _log_tick(quiet, acted, tools, head)
        return f"acted={acted} :: {head}"
    except Exception as e:  # noqa: BLE001
        logger.exception("autonomy tick failed")
        return f"error: {e}"
    finally:
        session.system_extras.pop("autonomy_reflection", None)


def save_report(title: str, body: str, extras: Optional[dict] = None) -> str:
    """Write a dated markdown report into the vault. Returns where it went.

    In an unattended run ``extras`` holds the run's tool score: with no tool
    result behind it the report is refused, because anything in it was made up,
    and a run with failed tools says so at the top."""
    title = (title or "").strip()[:120]
    body = _truncate_and_validate_markdown(body)
    if not title:
        return "[error] a report needs a title"
    if not body:
        return "[error] a report needs a body"
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:60] or "report"
    # Min body length only enforced for unattended runs (with tool_allowlist).
    # Chat reports and advice-only are not gated by this.
    if extras and "tool_allowlist" in extras and len(body) < _MIN_REPORT_BODY:
        return (f"[refused] report body is only {len(body)} character(s); it needs at least "
                f"{_MIN_REPORT_BODY} meaningful characters before save_report will accept it.")
    if extras and extras.get("advice_only"):
        # Coaching has no facts to check, so it says so instead.
        body = f"> Coaching notes from Zara. Nothing here was checked.\n\n{body}"
    elif extras and "tool_allowlist" in extras:
        if extras.get("refuse_report"):
            return f"[refused] {extras['refuse_report']}. Don't save a report."
        missing = [m for m in extras.get("must_contain", [])
                   if m not in body.replace(",", "")]
        if missing:
            return (f"[refused] the data says {', '.join(missing)} and your report "
                    "doesn't. Use only the numbers in the tool result.")
        # No placeholders. A "Report in progress" note counted as the finished
        # report, so a run that then returned nothing left an empty file and
        # skipped the save retry (2026-12-07).
        if not extras.get("tools_ok"):
            return ("[refused] no tool has returned anything yet in this run. Call "
                    "your research tools first, then save the real report once.")
        from core.report_check import OWN_HEADING, check_report
        problems = check_report(body, extras.get("evidence", ""), extras.get("failed_args"))
        if problems:
            extras["refusals"] = extras.get("refusals", 0) + 1
            if extras["refusals"] > 3:
                return "[refused] too many unsupported lines. End this run without a report."
            extras.setdefault("refused_lines", []).extend(problems)
            listed = "\n".join(f"- {p}" for p in problems)
            return ("[refused] these lines aren't backed by this run's tool results:\n"
                    f"{listed}\nRemove or correct them using only what the tools returned, "
                    f"or say you couldn't check. Your own ideas go under '## {OWN_HEADING.capitalize()}'.")
        if extras.get("sceptic_failed"):
            body = f"> Not reviewed: the second check couldn't run.\n\n{body}"
        failed = extras.get("failed_tools")
        if failed:
            body = (f"> Unverified: these tools failed in this run: "
                    f"{', '.join(sorted(set(failed)))}.\n\n{body}")
        # Written by the code, not the model, so the report can be checked.
        ran = "\n".join(f"- {line}" for line in extras.get("tool_log", []))
        body += f"\n\n---\nWhat actually ran:\n{ran}"
        if extras.get("verified"):
            body += f"\n\nFrom the data, worked out by code:\n{extras['verified']}"
    _REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = _REPORTS_DIR / f"{datetime.now():%Y-%m-%d-%H%M}-{slug}.md"
    path.write_text(f"# {title}\n\n{body}\n", encoding="utf-8")
    if extras is not None:
        extras["report_saved"] = True
        extras["report_path"] = str(path)
    return f"saved to vault: Zara/{path.name}"


def _self_fix_used_today() -> bool:
    day_start = datetime.now().replace(hour=0, minute=0, second=0).timestamp()
    try:
        with _LOG_PATH.open(encoding="utf-8") as fh:
            return any(json.loads(line)["at"] >= day_start and "self_fix" in json.loads(line)["tools"]
                       for line in fh)
    except (OSError, ValueError, KeyError):
        return False


def _log_tick(quiet: bool, acted: bool, tools: list, head: str) -> None:
    try:
        with _LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"at": int(time.time()), "quiet": quiet, "acted": acted,
                                 "tools": tools, "head": head}) + "\n")
    except OSError as e:
        logger.warning("autonomy log failed: %s", e)


def _looks_like_action(result) -> bool:
    """True if the reflection produced a real action (a tool call that
    sends/changes something), vs pure idle/introspection."""
    passive = {
        "read_file", "read_intentions", "recall_facts", "recall_markdown",
        "list_directory", "grep", "find_files", "repo_map", "session_stats",
        "describe_skill", "search_tools", "list_skills", "read_memory_file",
        "reach_search", "reach_trending", "reach_read", "shorts_status",
        "linkedin_status", "list_scheduled_tasks", "team_board",
    }
    for tc in getattr(result, "tool_calls", []) or []:
        name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", "")
        if name and name not in passive:
            return True
    return False
