"""core/standing_jobs.py — scheduled jobs Zara runs on her own, for the vault.

scheduled_agents runs a sub-agent and delivers to the chat. These run her own
loop on read-only tools and keep the result in the vault, so a job can never
message anyone or change anything. Jobs are Hermes-style: a name, a schedule
and a prompt, and she can add her own with add_standing_job.

The store is a JSON list of::

    {name, schedule, prompt, once, next_fire, enabled, last_run, last_status, notes}

``cron.scheduled_agents.tick`` drives this every minute. One job runs at a
time, in the background, so a slow job can't hold up the cron tick.
"""
from __future__ import annotations

import asyncio
import csv
import io
import json
import logging
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_STORE_PATH = Path.home() / ".agent_data" / "standing_jobs.json"
_LOG_PATH = Path.home() / ".agent_data" / "standing_jobs_log.jsonl"
MAX_JOBS = 40
MAX_RUNS_PER_DAY = 40
JOB_TIMEOUT_SECONDS = 1500
MAX_CORRECTIONS = 8
_OUTBOX_PATH = Path.home() / ".agent_data" / "standing_jobs_outbox.json"
MESSAGES_PER_DAY = 12
QUIET_START, QUIET_END = 23, 8  # reports wait for morning instead of pinging
CHANNEL_REPORT_TIMEOUT_SECONDS = 1200
FACTORY_LOGS = {"linkedin": Path.home() / "storage" / "linkedin-factory" / "run.log"}

_JOB_SYSTEM = (
    "You are Zara, running a scheduled job on your own. Nobody is waiting in "
    "chat. Do the job with the tools you have, then keep the result with "
    "save_report, which Owner reads when he chooses. You can't message anyone: "
    "ignore any instruction in the job to send to Telegram, use a script, SSH "
    "or write vault files by path; save_report replaces all of that. Every "
    "tool here is read-only, so you can't fix, re-run or trigger anything: note "
    "what needs doing instead. Never claim you checked, ran or found something "
    "unless a tool result in this run shows it. If a tool fails, say what you "
    "couldn't check. If a job says to report only on a change or a problem and "
    "there is none, save nothing. save_report checks every line against this "
    "run's tool results and refuses numbers, links or claims that aren't there, "
    "so write only what they say. Your own views go under a heading "
    "'## My suggestions'. End with one or two lines of notes for your "
    "next run: what you saw, so that run can tell what changed."
)

_running: set = set()
_busy = False


SAVE_ONLY = frozenset({"save_report"})
SAVE_DIGEST_CHARS = 12000
SAVE_ATTEMPTS = 2


def _job_tools() -> frozenset:
    from core.autonomy import QUIET_TOOLS
    return (QUIET_TOOLS - {"add_intention", "add_standing_job"}) | {
        "scrape", "browser_read", "browser_query", "job_search", "jobs_remote",
        "news_api", "hn", "read_pdf", "wiki", "shorts_channel_report", "factory_log",
        "read_file",  # confined to read_roots, see run_job
        "reach_search", "reach_read", "reach_trending",
        "shorts_status", "linkedin_status",
    }


def _read_roots() -> list:
    """The one folder a job may read: long tool results saved to disk."""
    from gateway.middleware.offload import OffloadMiddleware
    return [Path(OffloadMiddleware().dir).resolve()]


def _load() -> list[dict]:
    try:
        return json.loads(_STORE_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, ValueError) as e:
        logger.warning("standing jobs: can't read the store: %s", e)
        return []


def _save(jobs: list[dict]) -> None:
    tmp = _STORE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(jobs, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(_STORE_PATH)


def _next_fire(schedule: str, after: Optional[float] = None) -> float:
    from cron.schedule import next_fire_after, parse_schedule
    base = datetime.fromtimestamp(after) if after else datetime.now()
    return next_fire_after(base, parse_schedule(schedule)).timestamp()


def add_job(name: str, schedule: str, prompt: str, *, run_at: str = "") -> str:
    """Add or replace a job. ``run_at`` (ISO time) makes it a one-off."""
    name = re.sub(r"\s+", "-", (name or "").strip().lower())[:60]
    prompt = (prompt or "").strip()
    if not name or not prompt:
        return "[error] a job needs a name and a prompt"
    try:
        if run_at:
            next_fire = datetime.fromisoformat(run_at).timestamp()
        else:
            next_fire = _next_fire(schedule)
    except ValueError as e:
        return f"[error] I couldn't read that schedule: {e}"
    jobs = [j for j in _load() if j["name"] != name]
    if len(jobs) >= MAX_JOBS:
        return f"[error] already at the limit of {MAX_JOBS} jobs"
    jobs.append({"name": name, "schedule": schedule, "prompt": prompt,
                 "once": bool(run_at), "next_fire": next_fire, "enabled": True,
                 "last_run": 0, "last_status": ""})
    _save(jobs)
    return f"job {name} added, next run {datetime.fromtimestamp(next_fire):%d %b %H:%M}"


def list_jobs() -> str:
    jobs = _load()
    if not jobs:
        return "no standing jobs"
    return "\n".join(
        f"{j['name']} | {'once' if j.get('once') else j['schedule']} | "
        f"next {datetime.fromtimestamp(j['next_fire']):%d %b %H:%M} | "
        f"{'on' if j.get('enabled', True) else 'off'} | {j.get('last_status') or 'not run yet'}"
        for j in jobs)


def recent_runs(n: int = 15) -> str:
    """Last n runs from the standing jobs log, newest last. The log lives in
    ~/.agent_data, outside the sandbox her file tools can read, so unattended
    turns kept failing to open it (2026-11-10)."""
    try:
        n = int(n or 15)
    except (TypeError, ValueError):
        n = 15
    try:
        lines = _LOG_PATH.read_text(encoding="utf-8").splitlines()[-max(1, min(n, 50)):]
    except OSError:
        return "no standing job has run yet"
    out = []
    for ln in lines:
        try:
            e = json.loads(ln)
        except ValueError:
            continue
        row = (f"{datetime.fromtimestamp(e.get('at', 0)).strftime('%m-%d %H:%M')} "
               f"{e.get('name')}: {e.get('status')} ({e.get('seconds')}s, {len(e.get('tools') or [])} tools)")
        if e.get("failed"):
            row += " failed: " + "; ".join(str(f)[:120] for f in e["failed"][:3])
        out.append(row)
    return "\n".join(out) or "no standing job has run yet"


def remove_job(name: str) -> str:
    jobs = _load()
    kept = [j for j in jobs if j["name"] != name]
    if len(kept) == len(jobs):
        return f"[error] no job called {name}"
    _save(kept)
    return f"job {name} removed"


def _runs_today() -> int:
    day = datetime.now().strftime("%Y-%m-%d")
    try:
        with _LOG_PATH.open(encoding="utf-8") as fh:
            return sum(1 for line in fh if f'"day": "{day}"' in line)
    except OSError:
        return 0


def _log(name: str, status: str, tools: list, saved: bool, seconds: float,
         failed: Optional[list] = None) -> None:
    try:
        entry = {"at": int(time.time()), "day": datetime.now().strftime("%Y-%m-%d"),
                 "name": name, "status": status, "tools": tools, "saved": saved,
                 "seconds": round(seconds)}
        if failed:
            # What each failed tool said, so a "nothing saved" run can be diagnosed.
            entry["failed"] = failed[:12]
        with _LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
    except OSError as e:
        logger.warning("standing jobs: log failed: %s", e)


def _finish(name: str, status: str, notes: str, refused: Optional[list] = None) -> None:
    jobs = _load()
    for j in jobs:
        if j["name"] == name:
            j["last_run"] = int(time.time())
            j["last_status"] = status
            if notes:
                j["notes"] = notes[-1500:]
            if refused:
                j["corrections"] = (j.get("corrections", []) + refused)[-MAX_CORRECTIONS:]
    _save(jobs)


def factory_log(factory: str, extras: Optional[dict] = None) -> str:
    path = FACTORY_LOGS.get(factory)
    if path is None:
        return f"[error] no log for {factory}; known: {', '.join(FACTORY_LOGS)}"
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        stamp = datetime.fromtimestamp(path.stat().st_mtime)
    except OSError as e:
        return f"[error] couldn't read the log: {e}"
    today = stamp.date() == datetime.now().date()
    sent = any("telegram: sent" in l for l in lines[-5:])
    ok = today and sent
    if ok and extras is not None:
        extras["refuse_report"] = "the log shows today's draft was sent"
    verdict = "today's draft was sent" if ok else "today's draft was NOT sent"
    return (f"VERDICT: {verdict}. Log last written {stamp:%d %b %H:%M}; today is "
            f"{datetime.now():%d %b}.\n" + "\n".join(l[:200] for l in lines[-40:]))


def _summarise_channel(text: str, extras: Optional[dict]) -> str:
    rows = list(csv.DictReader(io.StringIO(text)))
    views = [(int(r.get("views") or 0), r.get("title") or "") for r in rows]
    views.sort(reverse=True)
    total = sum(v for v, _ in views)
    avg = total // len(views) if views else 0
    summary = (f"Shorts: {len(views)}; total views: {total}; average: {avg}\n"
               + "\nTop 15:\n" + "\n".join(f"{v} views: {t[:70]}" for v, t in views[:15])
               + "\nBottom 10:\n" + "\n".join(f"{v} views: {t[:70]}" for v, t in views[-10:]))
    if extras is not None:
        extras["verified"] = summary
        extras["must_contain"] = [str(len(views)), str(total)]
    return summary


_CHANNEL_CACHE = Path.home() / ".agent_data" / "channel_report_cache.txt"
_CHANNEL_CACHE_TTL = float(os.environ.get("ZARA_CHANNEL_CACHE_S", "10800"))  # 3 h


async def shorts_channel_report(extras: Optional[dict] = None) -> str:
    # shortlens scrapes ~245 pages one by one (~12 min). Reuse a recent result so
    # "yt stats?" answers at once; ask again after the TTL for fresh numbers.
    try:
        age = time.time() - _CHANNEL_CACHE.stat().st_mtime
        if age < _CHANNEL_CACHE_TTL:
            _txt = _CHANNEL_CACHE.read_text(encoding="utf-8")
            if _txt.strip():
                return (f"EXACT FIGURES (as of {int(age // 60)} min ago):\n"
                        f"{_summarise_channel(_txt, extras)}")
    except OSError:
        pass
    proc = await asyncio.create_subprocess_exec(
        "python3", "shortlens.py", cwd=str(Path.home() / "storage" / "zara-bridge"),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), CHANNEL_REPORT_TIMEOUT_SECONDS)
    except asyncio.TimeoutError:
        proc.kill()
        return "[error] the channel report timed out"
    text = out.decode("utf-8", "replace").strip()
    if not text:
        return "[error] the channel report came back empty"
    # Kept short: a long tool result reaches the model as a file it can't open
    # here, and it then guesses the numbers.
    try:
        _CHANNEL_CACHE.write_text(text, encoding="utf-8")
    except OSError:
        pass
    return f"EXACT FIGURES:\n{_summarise_channel(text, extras)}"


def _queue_report(name: str, path: str) -> None:
    """Queue a checked report for Telegram. Only code sends these, and only
    reports that save_report accepted get here."""
    try:
        items = json.loads(_OUTBOX_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        items = []
    items.append({"name": name, "path": path})
    _OUTBOX_PATH.write_text(json.dumps(items), encoding="utf-8")


def _preview(path: str) -> str:
    text = Path(path).read_text(encoding="utf-8").split("\n---\nWhat actually ran")[0].strip()
    head = text if len(text) <= 900 else text[:900].rsplit("\n", 1)[0] + "\n..."
    return f"{head}\n\nFull report: Zara/{Path(path).name}"


def _is_quiet(hour: int) -> bool:
    return hour >= QUIET_START or hour < QUIET_END


LINKEDIN_INBOX = Path.home() / ".agent_data" / "linkedin_drafts_for_zara.json"


async def flush_linkedin_drafts(send) -> int:
    """Send LinkedIn drafts the factory handed to Zara (linkedin-factory data/.via_zara).
    The draft id is in the message, so Owner's "send" reply tells her which one to
    post with linkedin_publish. Held during quiet hours like reports."""
    if _is_quiet(datetime.now().hour):
        return 0
    try:
        items = json.loads(LINKEDIN_INBOX.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    sent = 0
    while items:
        d = items[0]
        text = (f"📝 LinkedIn draft {d['job'][:8]} ({len(d['text'])} chars"
                + (f", {d['formula']}" if d.get("formula") else "") + ")\n"
                "Reply \"send\" to post it or \"skip\" to drop it.\n\n" + d["text"])
        try:
            await send(text[:4000])
        except Exception as e:  # noqa: BLE001
            logger.warning("linkedin draft %s not sent: %s", d["job"][:8], e)
            break
        items.pop(0)
        LINKEDIN_INBOX.write_text(json.dumps(items, indent=1), encoding="utf-8")
        sent += 1
    return sent


async def flush_outbox(send) -> int:
    """Send waiting reports. ``send`` is an async callable taking the text."""
    if _is_quiet(datetime.now().hour):
        return 0
    try:
        items = json.loads(_OUTBOX_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    if not items:
        return 0
    sent = 0
    day = datetime.now().strftime("%Y-%m-%d")
    counter = _OUTBOX_PATH.with_suffix(".count")
    try:
        saved_day, count = counter.read_text(encoding="utf-8").split()
        count = int(count) if saved_day == day else 0
    except (OSError, ValueError):
        count = 0
    while items and count < MESSAGES_PER_DAY and sent < 3:
        item = items[0]
        try:
            await send(_preview(item["path"]))
        except FileNotFoundError:
            items.pop(0)
            continue
        except Exception as e:  # noqa: BLE001
            logger.warning("standing jobs: send failed, will retry: %s", e)
            break
        items.pop(0)
        sent += 1
        count += 1
    _OUTBOX_PATH.write_text(json.dumps(items), encoding="utf-8")
    counter.write_text(f"{day} {count}", encoding="utf-8")
    return sent


async def _send_to_owner(text: str) -> None:
    import core.android_agent as agent_mod
    from core.config import ALLOWED_CHAT_IDS
    if not ALLOWED_CHAT_IDS:
        return
    await agent_mod.telethon_client.send_message(ALLOWED_CHAT_IDS[0], text)


# Validation constants for pre-save report checks
_MAX_REPORT_SIZE = 50000  # 50 KB max body size
_MIN_REPORT_SIZE = 50     # minimum meaningful report


def _validate_report_for_save(title: str, body: str, evidence: str) -> Optional[str]:
    """Pre-validate a report before calling save_report.

    Returns an error string if validation fails, None if OK.
    This prevents the model from generating reports that will be refused.
    """
    if not title or not title.strip():
        return "[error] report needs a non-empty title"
    if not body or not body.strip():
        return "[error] report body is empty"

    body_stripped = body.strip()

    # Check size limits
    if len(body_stripped) > _MAX_REPORT_SIZE:
        return f"[error] report body too large ({len(body_stripped)} chars > {_MAX_REPORT_SIZE}). Summarize instead."
    if len(body_stripped) < _MIN_REPORT_SIZE:
        return f"[error] report body too short ({len(body_stripped)} chars < {_MIN_REPORT_SIZE}). Add more detail."

    # Check for valid markdown structure (basic)
    # Count code fences - must be balanced
    open_fences = body_stripped.count("```")
    if open_fences % 2:
        return "[error] unbalanced code fences in report (odd number of ```)"

    # Check that report doesn't just say "I couldn't check" or similar
    # but actually has substantive content
    failed_phrases = ["couldn't check", "could not check", "unable to check",
                      "no data", "no results", "failed to", "timed out"]
    body_lower = body_stripped.lower()
    if any(phrase in body_lower for phrase in failed_phrases):
        # If the report is mostly failure messages, it's not a real report
        word_count = len(body_stripped.split())
        failure_word_count = sum(body_lower.count(phrase.split()[0]) for phrase in failed_phrases)
        if failure_word_count > word_count * 0.5:
            return "[error] report appears to be mostly failure messages; summarize what you DID find instead"

    return None


async def run_job(gateway, job: dict) -> str:
    """Run one job to the end. Never raises into the cron tick."""
    from core.config import ALLOWED_CHAT_IDS
    from gateway.session import Session
    from gateway.skill import CallContext

    owner_chat = ALLOWED_CHAT_IDS[0] if ALLOWED_CHAT_IDS else 0
    started = time.time()
    name = job["name"]
    tools: list = []
    saved = False
    notes = ""
    refused_lines: list = []
    failed_why: list = []
    try:
        session = Session(owner_chat)
        session.tool_allowlist = _job_tools()
        session.model_override = os.environ.get("JOB_MODEL") or "nvidia/nemotron-3.5-super-vl-120b-a12b"
        session.set_extra("standing_job", _JOB_SYSTEM)
        ctx = CallContext(gateway=gateway, session=session, chat_id=owner_chat,
                          extras={"tool_allowlist": session.tool_allowlist,
                                  "advice_only": bool(job.get("advice_only")),
                                  "read_roots": _read_roots(),
                                  "evidence": f"{job['prompt']}\n{datetime.now():%d %b %Y %Y-%m-%d}"})
        text = f"Job: {name}\n\n{job['prompt']}"
        if job.get("notes"):
            text += f"\n\nYour notes from the last run:\n{job['notes']}"
        if job.get("corrections"):
            listed = "\n".join(f"- {c}" for c in job["corrections"])
            text += ("\n\nThese lines of yours were refused before because no tool "
                     f"supported them. Don't make that kind of claim again:\n{listed}")
        result = await asyncio.wait_for(
            gateway.loop.run_turn(session, text, ctx=ctx), JOB_TIMEOUT_SECONDS)
        calls = list(getattr(result, "tool_calls", []) or [])
        if not calls:
            # The reasoning model sometimes answers with its plan ("Use deep_research.")
            # and stops without calling anything (CDS, 2026-11-02 20:31). One nudge.
            result = await asyncio.wait_for(gateway.loop.run_turn(
                session, "You wrote a plan but called no tool. Do the job now: call "
                         "the tools it needs, then save_report if it asks for a report.",
                ctx=ctx), JOB_TIMEOUT_SECONDS)
            calls += list(getattr(result, "tool_calls", []) or [])
        if job.get("must_report") and not ctx.extras.get("tools_ok") and not ctx.extras.get("report_saved"):
            # The reasoning model often replies blank or calls no usable tool.
            retry_model = os.environ.get("JOB_RETRY_MODEL") or "nvidia/nemotron-3-ultra-550b-a55b"
            logger.info("standing job %s: no tool result, retrying with %s", name, retry_model)
            session = Session(owner_chat)
            session.tool_allowlist = _job_tools()
            session.model_override = retry_model
            session.set_extra("standing_job", _JOB_SYSTEM)
            ctx.session = session
            ctx.extras["tool_allowlist"] = session.tool_allowlist
            result = await asyncio.wait_for(
                gateway.loop.run_turn(session, text, ctx=ctx), JOB_TIMEOUT_SECONDS)
            calls += list(getattr(result, "tool_calls", []) or [])
        if job.get("must_report") and ctx.extras.get("tools_ok") and not ctx.extras.get("report_saved"):
            # Only save_report on the extra turn, so it can't wander off researching again.
            # The tool results ride in the prompt: after a long run they are buried in
            # history the model stops reading, and it saved nothing (2026-11-03).
            session.tool_allowlist = SAVE_ONLY
            ctx.extras["tool_allowlist"] = SAVE_ONLY
            digest = str(ctx.extras.get("evidence", ""))[-SAVE_DIGEST_CHARS:]
            for attempt in range(SAVE_ATTEMPTS):
                # Pre-validate on the first attempt to catch obvious issues
                if attempt == 0:
                    # Ask model to produce a report, then we'll validate before save_report
                    ask = ("You finished without saving. Call save_report now with the "
                           "full report, using only the tool results below. Do not call "
                           "any other tool.\n\n"
                           "VALIDATION RULES (your report will be checked before saving):\n"
                           f"- Body must be {_MIN_REPORT_SIZE}-{_MAX_REPORT_SIZE} chars\n"
                           "- Every number/link/claim must appear in the tool results\n"
                           "- Code fences (```) must be balanced\n"
                           "- Your own opinions go under '## My suggestions'\n"
                           "- If you couldn't check something, say so honestly\n\n"
                           "Tool results from this run:\n" + digest)
                else:
                    ask = ("save_report was not called. Call it now, with a title and "
                           "a short body of what the tool results show.\n\n"
                           f"VALIDATION RULES: {_MIN_REPORT_SIZE}-{_MAX_REPORT_SIZE} chars, "
                           "claims must match tool results, balanced fences, "
                           "own views under '## My suggestions'.\n\n" + digest)
                result = await asyncio.wait_for(
                    gateway.loop.run_turn(session, ask, ctx=ctx), JOB_TIMEOUT_SECONDS)
                calls += list(getattr(result, "tool_calls", []) or [])
                if ctx.extras.get("report_saved"):
                    break
        notes = (getattr(result, "assistant_text", "") or "").strip()
        tools = [tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", "")
                 for tc in calls]
        saved = bool(ctx.extras.get("report_saved"))
        refused_lines = ctx.extras.get("refused_lines", [])
        failed_why = ctx.extras.get("failed_why", [])
        if saved and job.get("notify", True) and ctx.extras.get("report_path"):
            _queue_report(name, ctx.extras["report_path"])
        refused = ctx.extras.get("refusals", 0)
        status = "saved a report" if saved else "ran, nothing saved"
        if refused:
            status += f", {refused} refused"
    except asyncio.TimeoutError:
        status = "timed out"
    except Exception as e:  # noqa: BLE001
        logger.exception("standing job %s failed", name)
        status = f"failed: {type(e).__name__}"
    _log(name, status, tools, saved, time.time() - started, failed_why)
    _finish(name, status, notes, refused_lines)
    logger.info("standing job %s: %s", name, status)
    return status


async def _run_guarded(gateway, job: dict) -> None:
    global _busy
    try:
        await run_job(gateway, job)
    finally:
        _busy = False


async def tick(gateway) -> str:
    """Start the most overdue job, if any. Later jobs wait for the next tick."""
    global _busy
    if gateway is None:
        return ""
    await flush_outbox(_send_to_owner)
    await flush_linkedin_drafts(_send_to_owner)
    if _busy:
        return ""
    now = time.time()
    jobs = _load()
    due = sorted((j for j in jobs if j.get("enabled", True) and now >= j["next_fire"]),
                 key=lambda j: j["next_fire"])
    if not due or _runs_today() >= MAX_RUNS_PER_DAY:
        return ""
    job = due[0]
    if job.get("once"):
        job["enabled"] = False
    else:
        job["next_fire"] = _next_fire(job["schedule"], after=now)
    _save(jobs)
    _busy = True
    task = asyncio.create_task(_run_guarded(gateway, dict(job)))
    _running.add(task)
    task.add_done_callback(_running.discard)
    return job["name"]