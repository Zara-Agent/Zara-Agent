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

import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_INTENTIONS_PATH = Path.home() / ".agent_data" / "intentions.md"
_STAMP_PATH = Path.home() / ".agent_data" / "autonomy_last_action"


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
    # The proactive off-switch silences ALL unprompted outreach, autonomy
    # included — turning proactive off must actually stop everything.
    try:
        import core.config as _cfg
        if not getattr(_cfg, "PROACTIVE_ENABLED", True):
            return "skipped (proactive off)"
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
    # recall/write-gate pollution from a private reflection). Use the
    # gateway's own session so send-tools target Owner, and inject the
    # autonomy overlay via session extras so the orchestrator knows it's
    # acting unprompted and should lean toward restraint.
    session = gateway.session_for(chat_id) if hasattr(gateway, "session_for") else Session(chat_id)
    session.set_extra("autonomy_reflection", _AUTONOMY_SYSTEM)
    ctx = CallContext(gateway=gateway, session=session, chat_id=chat_id)
    try:
        result = await gateway.loop.run_turn(session, reflection, ctx=ctx)
        acted = _looks_like_action(result)
        # Only an ACTING tick consumes the cooldown. Idle ticks stay free so
        # she keeps watching; once she acts, the leash holds for cooldown_h.
        if acted:
            _mark_action()
        head = (result.assistant_text or "").strip()[:120].replace("\n", " ")
        logger.info("autonomy: acted=%s :: %s", acted, head)
        return f"acted={acted} :: {head}"
    except Exception as e:  # noqa: BLE001
        logger.exception("autonomy tick failed")
        return f"error: {e}"
    finally:
        session.system_extras.pop("autonomy_reflection", None)


def _looks_like_action(result) -> bool:
    """True if the reflection produced a real action (a tool call that
    sends/changes something), vs pure idle/introspection."""
    passive = {
        "read_file", "read_intentions", "recall_facts", "recall_markdown",
        "list_directory", "grep", "find_files", "repo_map", "session_stats",
        "describe_skill", "search_tools",
    }
    for tc in getattr(result, "tool_calls", []) or []:
        name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", "")
        if name and name not in passive:
            return True
    return False
