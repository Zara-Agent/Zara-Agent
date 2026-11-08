"""Zara's view of her two content pipelines: shorts-factory and linkedin-factory.

Both live outside this project, in their own virtualenvs, so nothing here
imports them. State is read the way an outside observer would -- SQLite files,
the outbox directory, and the two local HTTP APIs -- which also means a broken
pipeline degrades into a readable status line rather than an ImportError.

  shorts_status    what the video pipeline is doing right now
  shorts_render    start a new video (topic sourced automatically)
  shorts_post      upload the next ready video, honouring the daily cap
  linkedin_status  drafts waiting on approval, and what was posted
  linkedin_draft   write a new LinkedIn draft and page it to Telegram

The two "do something" tools are deliberately separate from the status ones:
shorts_post publishes to the real YouTube channel and linkedin_draft costs an
LLM call plus a Telegram message, so neither should be reachable by accident
from a question that only wanted to know the state of things.
"""
from __future__ import annotations

import asyncio
import json
import re
import os
import sqlite3
import subprocess
import time
from pathlib import Path

HOME = Path.home()
SF = HOME / "storage" / "shorts-factory"
SP_ = HOME / "storage" / "shorts-poster"
LF = HOME / "storage" / "linkedin-factory"
OUTBOX = HOME / "storage" / "shorts-outbox"
RENDER_API = os.environ.get("SHORTS_RENDER_API", "http://127.0.0.1:7123")
POSTER_API = os.environ.get("SHORTS_POSTER_API", "http://127.0.0.1:7124")

_HTTP_TIMEOUT = 30


def _ago(ts: float) -> str:
    d = max(0, int(time.time() - ts))
    if d < 3600:
        return f"{d // 60}m ago"
    if d < 86400:
        return f"{d // 3600}h ago"
    return f"{d // 86400}d ago"


def _counts(db: Path) -> dict:
    if not db.is_file():
        return {}
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            rows = con.execute("select status, count(*) from jobs group by status").fetchall()
        finally:
            con.close()
        return dict(rows)
    except Exception:
        return {}


def _latest_error(db: Path) -> str:
    if not db.is_file():
        return ""
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            r = con.execute(
                "select id, status, error from jobs "
                "where error is not null and error != '' "
                "order by updated_at desc limit 1").fetchone()
        finally:
            con.close()
        return f"{r[0][:8]} {r[1]}: {r[2][:150]}" if r else ""
    except Exception:
        return ""


def _http(method: str, url: str, timeout: int = _HTTP_TIMEOUT) -> tuple[int, str]:
    import urllib.error
    import urllib.request
    req = urllib.request.Request(url, method=method,
                                 data=b"{}" if method == "POST" else None,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")[:600]
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")[:600]
    except Exception as e:
        return 0, f"{type(e).__name__}: {e}"


# ── shorts ────────────────────────────────────────────────────────────────────
def _shorts_status() -> str:
    lines = []
    code, _ = _http("GET", f"{RENDER_API}/api/jobs", timeout=10)
    lines.append(f"renderer: {'up' if code == 200 else f'DOWN ({code})'}")
    code_p, _ = _http("GET", f"{POSTER_API}/api/queue", timeout=10)
    lines.append(f"poster:   {'up' if code_p == 200 else f'DOWN ({code_p})'}")

    c = _counts(SF / "data" / "jobs.db")
    if c:
        lines.append("jobs: " + ", ".join(f"{k}={v}" for k, v in sorted(c.items())))

    ready = sorted(OUTBOX.glob("*/.ready")) if OUTBOX.is_dir() else []
    lines.append(f"queued for upload: {len(ready)}")

    lp = SP_ / "last_post.json"
    if lp.is_file():
        try:
            d = json.loads(lp.read_text())
            lines.append(f"last upload: {d.get('status')} {_ago(d.get('at', 0))}")
        except Exception:
            pass
    try:
        con = sqlite3.connect(f"file:{SP_ / 'poster.db'}?mode=ro", uri=True)
        try:
            n = con.execute(
                "select count(*) from posts where status='posted' "
                "and updated_at > ?", (time.time() - 86400,)).fetchone()[0]
        finally:
            con.close()
        lines.append(f"uploaded in last 24h: {n} (cap 2/day)")
    except Exception:
        pass

    err = _latest_error(SF / "data" / "jobs.db")
    if err:
        lines.append(f"last error: {err}")
    return "\n".join(lines)


def _linkedin_status() -> str:
    lines = []
    c = _counts(LF / "data" / "jobs.db")
    lines.append("drafts: " + (", ".join(f"{k}={v}" for k, v in sorted(c.items())) or "none yet"))

    ap = LF / "data" / "approvals.json"
    if ap.is_file():
        try:
            db = json.loads(ap.read_text())
            pend = [k for k, v in db.items() if v.get("state") == "pending"]
            post = [k for k, v in db.items() if v.get("state") == "posted"]
            lines.append(f"awaiting your approval on Telegram: {len(pend)}")
            lines.append(f"published: {len(post)}")
            for k in pend[:3]:
                first = (db[k].get("text") or "").strip().splitlines()
                lines.append(f"  pending {k[:8]}: {first[0][:70] if first else ''}")
        except Exception:
            pass
    else:
        lines.append("no drafts paged yet")

    err = _latest_error(LF / "data" / "jobs.db")
    if err:
        lines.append(f"last error: {err}")
    return "\n".join(lines)


def _run_linkedin_draft() -> str:
    py = SF / ".venv" / "bin" / "python"
    if not py.is_file():
        return "[error] shorts-factory venv missing"
    env = dict(os.environ)
    # nim.env carries NVIDIA_API_KEY; the drafting stage cannot run without it.
    nim = SF / "nim.env"
    if nim.is_file():
        for line in nim.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env.setdefault(k.strip(), v.strip())
    try:
        p = subprocess.run([str(py), "linkedin_run.py", "--config", "config.linkedin.yaml"],
                           cwd=str(SF), env=env, capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        return "[error] draft timed out after 15m"
    out = (p.stdout or "").strip() or (p.stderr or "").strip()
    return out[-800:] or "(no output)"


LI = Path("/home/user/storage/linkedin-factory")


def _run_linkedin_act(argv: list) -> str:
    """linkedin_act.py: list, post or skip a draft, the same path as the Telegram
    button (2026-11-02: Owner replied "send" to her report and she couldn't act)."""
    py = Path("/home/user/storage/shorts-poster/.venv/bin/python")
    env = dict(os.environ)
    agent_env = Path("/opt/zara/.agent_env")
    if agent_env.is_file():
        for line in agent_env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env.setdefault(k.replace("export ", "").strip(), v.strip().strip('"').strip("'"))
    try:
        p = subprocess.run([str(py), "linkedin_act.py", *argv], cwd=str(LI), env=env,
                           capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        return "[error] LinkedIn publish timed out after 10m; check the feed before retrying"
    out = (p.stdout or "").strip() or (p.stderr or "").strip()
    # Never hand a bot token back to the model (Telegram URLs carry it).
    out = re.sub(r"bot\d+:[A-Za-z0-9_-]+", "bot<token>", out)
    return out[-1200:] or "(no output)"


# ── tool entry points ─────────────────────────────────────────────────────────
async def shorts_status_fn(args, *, ctx=None):
    return await asyncio.to_thread(_shorts_status)


async def linkedin_status_fn(args, *, ctx=None):
    return await asyncio.to_thread(_linkedin_status)


def _render_eta() -> str:
    """Expected time for a render started now: median of the last ready jobs'
    created->ready minutes (outliers dropped) x (renders already in flight + 1)."""
    try:
        import statistics
        c = sqlite3.connect(f"file:{SF / 'data' / 'jobs.db'}?mode=ro", uri=True)
        mins = [(u - cr) / 60 for cr, u in c.execute(
            "select created_at, updated_at from jobs where status='ready' "
            "order by created_at desc limit 12")]
        mins = [m for m in mins if 2 <= m <= 60]
        busy = c.execute(
            "select count(*) from jobs where status not in "
            "('ready','rejected','failed','posted','duplicate','blocked','skipped') "
            "and updated_at > ?", (time.time() - 7200,)).fetchone()[0]
        if not mins:
            return ""
        per = statistics.median(mins)
        total = per * (busy + 1)
        return (f" Expected time: about {int(round(total))} min"
                + (f" ({busy} render(s) ahead of it, ~{int(round(per))} min each)" if busy else
                   " (nothing else rendering)") + ".")
    except Exception:  # noqa: BLE001
        return ""


async def shorts_render_fn(args, *, ctx=None):
    """No args: render the next automatic topic. series[+chapter]: queue that
    manga (MangaDex) first so THIS render is the one Owner asked for."""
    import re as _re
    args = args or {}
    series = str(args.get("series") or "").strip()
    note = ""
    if series:
        if not _re.fullmatch(r"[^|\n:]{2,80}", series):
            return "[error] series name looks invalid"
        ch = str(args.get("chapter") or "").strip()
        if ch and not _re.fullmatch(r"\d+(\.\d+)?", ch):
            return "[error] chapter must be a number"
        topic = f"manga: {series}" + (f"|ch{ch}" if ch else "")
        import json as _json, urllib.request as _ur
        try:
            rq = _ur.Request(f"{RENDER_API}/api/backlog", method="POST",
                             data=_json.dumps({"topic": topic, "source": "manual"}).encode(),
                             headers={"Content-Type": "application/json"})
            _ur.urlopen(rq, timeout=30).read()
        except Exception as e:  # noqa: BLE001
            return f"[error] could not queue {topic!r}: {type(e).__name__}: {e}"
        note = f" (queued {topic!r} first)"
    eta = _render_eta()
    code, body = await asyncio.to_thread(_http, "POST", f"{RENDER_API}/api/run", 900)
    if code == 200:
        return ("started a render" + note + "." + (eta or " It takes several minutes.")
                + " Tell Owner the expected time. Use shorts_status to check.")
    return f"[error] renderer returned {code}: {body}"


async def shorts_post_fn(args, *, ctx=None):
    code, body = await asyncio.to_thread(_http, "POST", f"{POSTER_API}/api/post_next", 900)
    if code == 200:
        return f"poster: {body}"
    return f"[error] poster returned {code}: {body}"


async def linkedin_draft_fn(args, *, ctx=None):
    return await asyncio.to_thread(_run_linkedin_draft)


async def linkedin_drafts_fn(args, *, ctx=None):
    return await asyncio.to_thread(_run_linkedin_act, ["--list"])


async def linkedin_publish_fn(args, *, ctx=None):
    draft = str((args or {}).get("draft") or "latest").strip() or "latest"
    action = "--skip" if str((args or {}).get("action") or "post").lower() == "skip" else "--post"
    if action == "--post":
        # 2026-11-08: only the draft Owner replied "send" to, within 15 min, once.
        import json as _j, time as _t
        ap = Path("/home/user/storage/linkedin-factory/data/zara_approved.json")
        try:
            rec = _j.loads(ap.read_text())
        except Exception:
            rec = {}
        if not rec or _t.time() - float(rec.get("at", 0)) > 900:
            return ("[refused] No LinkedIn approval from Owner. He must reply 'send' to the "
                    "'LinkedIn draft <id>' message itself. Nothing was posted.")
        if not str(rec.get("draft", "")).startswith(draft[:8]) or len(draft) < 8:
            return (f"[refused] Owner approved draft {rec.get('draft')}, not {draft!r}. "
                    "Nothing was posted.")
        ap.unlink(missing_ok=True)
    return await asyncio.to_thread(_run_linkedin_act, [action, draft])


# -- Roblox-style story videos (roblox-factory, rendered on the Pi only) --
ROBLOX = Path("/home/user/storage/roblox-factory/factory.py")


def _run_roblox(argv: list, detach: bool = False) -> str:
    """factory.py propose / make / status. make renders for ~20 minutes, so it is
    detached; the factory pages Telegram itself when it starts and finishes."""
    cmd = ["/usr/bin/python3", str(ROBLOX), *argv]
    try:
        if detach:
            log = open(ROBLOX.parent / "make.log", "a")
            subprocess.Popen(cmd, cwd=str(ROBLOX.parent), stdout=log, stderr=log, start_new_session=True)
            return "started; the video arrives on Telegram in about 20 minutes. Nothing is posted anywhere."
        p = subprocess.run(cmd, cwd=str(ROBLOX.parent), capture_output=True, text=True, timeout=300)
        return (p.stdout or p.stderr).strip()[-3000:] or "[no output]"
    except Exception as e:
        return f"[error] {type(e).__name__}: {e}"


async def roblox_propose_fn(args, *, ctx=None):
    return await asyncio.to_thread(_run_roblox, ["propose"])


async def roblox_make_fn(args, *, ctx=None):
    a = args or {}
    pid, n = str(a.get("proposal") or "").strip(), str(a.get("idea") or "").strip()
    if not pid or not n.isdigit():
        return "[error] need proposal id and idea number from roblox_status"
    return await asyncio.to_thread(_run_roblox, ["make", pid, n], True)


async def roblox_status_fn(args, *, ctx=None):
    return await asyncio.to_thread(_run_roblox, ["status"])
