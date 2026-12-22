"""Polling GitHub accounts and posting new activity."""

from __future__ import annotations

import asyncio
import os
from core.config import DATA_DIR
from pathlib import Path
from discord_app.state import _clients, logger
from discord_app.messaging import _find_channel, _send


# ── GitHub watcher → pings #projects on new repos / PRs / issues ─────────────
_GH_PATH = Path(DATA_DIR) / "github_seen.json"


def _gh_load() -> dict:
    import json
    try:
        return json.loads(_GH_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _gh_save(state: dict) -> None:
    import json
    try:
        _GH_PATH.parent.mkdir(parents=True, exist_ok=True)
        _GH_PATH.write_text(json.dumps(state), encoding="utf-8")
    except Exception as e:  # noqa: BLE001
        logger.warning("github state save failed: %s", e)


def _gh_get(path: str, token: str, params=None):
    import requests
    return requests.get(
        f"https://api.github.com{path}",
        headers={"Authorization": f"Bearer {token}",
                 "Accept": "application/vnd.github+json",
                 "User-Agent": "zara-watcher"},
        params=params, timeout=20)


def _gh_push_line(e: dict, token: str = "") -> str:
    repo = (e.get("repo", {}) or {}).get("name", "")
    p = e.get("payload", {}) or {}
    ref = (p.get("ref", "") or "").replace("refs/heads/", "")
    commits = p.get("commits", []) or []
    n = p.get("size")
    before = p.get("before", "") or ""
    head = p.get("head", "") or ""
    # GitHub's events feed returns a STRIPPED PushEvent for these repos — no
    # `size`, no `commits` (just before/head/ref), which is why every push
    # showed "0 commit(s)". Recover the real count + messages from the
    # before..head range via the compare API (verified token can read it).
    if token and repo and head and (n is None or not commits):
        zero = "0" * 40
        try:
            if before and before != zero:
                cmp = _gh_get(f"/repos/{repo}/compare/{before}...{head}", token)
                if cmp.status_code == 200:
                    cj = cmp.json()
                    commits = cj.get("commits", []) or commits
                    n = cj.get("total_commits", len(commits))
            else:  # new branch (no `before`) — describe the head commit
                hc = _gh_get(f"/repos/{repo}/commits/{head}", token)
                if hc.status_code == 200:
                    commits = [hc.json()]
                    n = 1
        except Exception:  # noqa: BLE001 — fall back to whatever we have
            pass
    if n is None:
        n = len(commits)

    def _msg(c):
        # compare/commits API nests under "commit"; events feed has it flat
        text = (c.get("commit", {}) or {}).get("message") or c.get("message", "") or ""
        return text.splitlines()[0] if text else ""
    msgs = "; ".join(m for m in (_msg(c) for c in commits[:3]) if m)
    url = f"https://github.com/{repo}/commits/{ref}" if (repo and ref) else (
        f"https://github.com/{repo}" if repo else "")
    line = f"📝 **Push** — {n} commit(s) to {repo} ({ref})"
    if msgs:
        line += f"\n   {msgs}"
    if url:
        line += f"\n   {url}"
    return line


def _gh_notif_line(n: dict) -> str:
    subj = n.get("subject", {}) or {}
    typ = subj.get("type", "")
    title = subj.get("title", "")
    repo = (n.get("repository", {}) or {}).get("full_name", "")
    reason = n.get("reason", "")
    url = (subj.get("url", "") or "").replace(
        "https://api.github.com/repos/", "https://github.com/").replace(
        "/pulls/", "/pull/")
    emoji = {"PullRequest": "🔀", "Issue": "🐛", "Release": "🚀",
             "Commit": "📝", "Discussion": "💬"}.get(typ, "🔔")
    line = f"{emoji} **{typ or 'update'}** — {title}\n   {repo} · _{reason}_"
    return line + (f"\n   {url}" if url.startswith("https://github.com") else "")


# 2026-07-24: GITHUB_MEMORY_TOKEN returned 401 (expired / wrong scope).
# Don't spam the log every 5 min - throttle the warning to once/hour
# and bail out so we don't burn API calls on a dead token. Once a
# fresh token is in env, polling resumes automatically.
# 2026-07-24: two GitHub accounts (Owner + zara-agent) instead of one.
# Per-account 401 throttle; after 3 consecutive fails in an hour the
# discord bot writes a record to /home/user/.agent_data/gh_alerts.jsonl
# and the live telethon process (main_v2._gh_alert_drain) DM's Owner.
_GH_ACCOUNTS: tuple = (
    ("GITHUB_MEMORY_TOKEN",   "owner"),
    ("GITHUB_TOKEN_SECONDARY", "zara-agent"),
)
_GH_AUTH_FAIL_THROTTLE_S: float = 3600.0
_GH_AUTH_FAIL_ESCALATE_N:  int   = 3
_GH_AUTH_FAIL_WINDOW_S:   float  = 3600.0
_GH_ALERTS_PATH = Path("/home/user/.agent_data/gh_alerts.jsonl")


def _gh_emit_alert(label: str, status: int, env_var: str) -> None:
    """Write a 401-escalation record to the alert queue."""
    import json as _json, time as _t
    try:
        _GH_ALERTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with _GH_ALERTS_PATH.open("a", encoding="utf-8") as f:
            f.write(_json.dumps({
                "ts": _t.time(),
                "label": label,
                "env_var": env_var,
                "status": status,
                "msg": (
                    f"⚠️ GitHub 401 escalation: account `{label}` "
                    f"(env: `{env_var}`) has returned HTTP {status} "
                    f"{_GH_AUTH_FAIL_ESCALATE_N}+ times in the last hour. "
                    f"Regenerate at https://github.com/settings/tokens "
                    f"(scope: `notifications`) and update "
                    f"/opt/zara/.agent_env, then "
                    f"`sudo systemctl restart zara-discord`."
                ),
            }) + "\n")
    except Exception as _e:  # noqa: BLE001
        logger.warning("gh alert emit failed: %s", _e)


async def _gh_poll_account(token: str, label: str, account_state: dict,
                             first_run: bool, loop) -> tuple[list[str], dict]:
    """Poll one GitHub account. Returns (posts, updated_state)."""
    import time as _t
    posts: list[str] = []
    now = _t.time()
    # fail-counter window
    fail_count = int(account_state.get("_fail_count", 0))
    fail_window_start = float(account_state.get("_fail_window_start", 0.0))
    if now - fail_window_start > _GH_AUTH_FAIL_WINDOW_S:
        fail_count = 0
        fail_window_start = now
    last_warn = float(account_state.get("_last_warn", 0.0))

    def _record_fail(status: int) -> None:
        nonlocal fail_count
        fail_count += 1
        account_state["_fail_count"] = fail_count
        account_state["_fail_window_start"] = fail_window_start
        if fail_count >= _GH_AUTH_FAIL_ESCALATE_N:
            _gh_emit_alert(label, status, _gv)
            account_state["_fail_count"] = 0
            account_state["_fail_window_start"] = now
        elif now - last_warn >= _GH_AUTH_FAIL_THROTTLE_S:
            logger.warning(
                "github notifications: %s -- account `%s` (env: `%s`) token "
                "is dead or missing scope `notifications`. (%d consecutive "
                "fail(s) in %.0fs window. Escalates to Telegram at %d.)",
                status, label, _gv, fail_count, _GH_AUTH_FAIL_WINDOW_S,
                _GH_AUTH_FAIL_ESCALATE_N,
            )
            account_state["_last_warn"] = now

    _gv = next((v for v, l in _GH_ACCOUNTS if l == label), "?")

    # 1. Notifications
    try:
        r = await loop.run_in_executor(
            None, lambda: _gh_get("/notifications", token,
                                  {"all": "false", "per_page": 20}))
        if r.status_code == 200:
            items = r.json()
            last = account_state.get("last_notif", "")
            fresh = [n for n in items if n.get("updated_at", "") > last]
            if items:
                account_state["last_notif"] = max(n.get("updated_at", "") for n in items)
            if not first_run:
                posts += [_gh_notif_line(n) for n in fresh]
            # any successful call resets the fail counter
            account_state["_fail_count"] = 0
            account_state["_fail_window_start"] = now
        elif r.status_code in (401, 403):
            _record_fail(r.status_code)
            return posts, account_state
    except Exception as e:  # noqa: BLE001
        logger.warning("github notifications poll failed for %s: %s", label, e)

    # 2. New repos
    try:
        r2 = await loop.run_in_executor(
            None, lambda: _gh_get("/user/repos", token,
                                  {"sort": "created", "direction": "desc", "per_page": 10}))
        if r2.status_code == 200:
            repos = r2.json()
            known = set(account_state.get("repo_ids", []))
            for repo in repos:
                rid = repo.get("id")
                if rid and rid not in known:
                    known.add(rid)
                    if not first_run:
                        posts.append(f"📦 **New repo** — {repo.get('full_name')}\n"
                                     f"   {repo.get('html_url')}")
            account_state["repo_ids"] = list(known)
    except Exception as e:  # noqa: BLE001
        logger.warning("github repos poll failed for %s: %s", label, e)

    # 3. Pushes / commits
    try:
        login = account_state.get("login")
        if not login:
            ru = await loop.run_in_executor(None, lambda: _gh_get("/user", token))
            if ru.status_code == 200:
                login = ru.json().get("login")
                account_state["login"] = login
        if login:
            re_ = await loop.run_in_executor(
                None, lambda: _gh_get(f"/users/{login}/events", token,
                                      {"per_page": 30}))
            if re_.status_code == 200:
                evs = re_.json()
                last_e = account_state.get("last_event", "")
                pushes = [e for e in evs if e.get("type") == "PushEvent"
                          and e.get("created_at", "") > last_e]
                if evs:
                    account_state["last_event"] = max(e.get("created_at", "") for e in evs)
                if not first_run:
                    for e in reversed(pushes):
                        posts.append(await loop.run_in_executor(
                            None, _gh_push_line, e, token))
    except Exception as e:  # noqa: BLE001
        logger.warning("github events poll failed for %s: %s", label, e)

    return posts, account_state


async def _gh_poll():
    chan = _find_channel(_clients.get("zara"), "projects")
    if chan is None:
        return
    loop = asyncio.get_event_loop()
    state = _gh_load()
    # Lazy migration: pre-2026-07-24 state had login/last_notif/etc at the
    # top level. Move them under accounts["owner"] if not already nested.
    if "accounts" not in state:
        old_keys = ("login", "last_notif", "last_event", "repo_ids",
                    "_fail_count", "_fail_window_start", "_last_warn")
        old_state = {k: state[k] for k in old_keys if k in state}
        state = {"accounts": {"owner": old_state, "zara-agent": {}}}
    accounts = state.setdefault("accounts", {})
    any_first_run = not any(accounts.values())
    all_posts: list[str] = []

    for env_var, label in _GH_ACCOUNTS:
        token = os.environ.get(env_var, "")
        if not token:
            continue
        account_state = accounts.setdefault(label, {})
        first_run = not account_state
        try:
            posts, account_state = await _gh_poll_account(
                token, label, account_state, first_run, loop)
        except Exception as e:  # noqa: BLE001
            logger.warning("github poll for %s crashed: %s", label, e)
            continue
        accounts[label] = account_state
        all_posts.extend(
            (f"[{label}] " + p) if not p.startswith(f"[{label}] ") else p
            for p in posts
        )

    state["accounts"] = accounts
    _gh_save(state)
    if any_first_run:
        configured = [lbl for _, lbl in _GH_ACCOUNTS
                      if os.environ.get(_[0], "")]
        await _send(chan, f"📡 GitHub watching is on for: {', '.join(configured) or 'no accounts'}"
                          f" — I'll ping here on new repos, pushes/commits, "
                          f"PRs, issues and mentions.")
        return
    for p in all_posts:
        await _send(chan, p)
