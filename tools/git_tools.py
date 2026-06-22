"""
git_tools — let Zara create GitHub repos and publish code.

The sandboxed coder (core.safe_exec) deliberately blocks network git
(push/fetch/remote) and scrubs the GitHub token from its env, so neither Zara
nor Rhea could ever create a repo through run_command. This module does it as a
first-class gateway skill instead: the account PAT (GITHUB_TOKEN, GH_TOKEN, or
GITHUB_MEMORY_TOKEN) creates the repo via the REST API, and the phone's
authorized SSH key pushes the code.

Registered as gateway skills `github_create_repo` and `github_publish_dir`.
"""
from __future__ import annotations

import asyncio
import logging
import os
import subprocess

import requests

logger = logging.getLogger(__name__)

API = "https://api.github.com"
_COMMIT_NAME = os.environ.get("GIT_AUTHOR_NAME", "Owner")
_COMMIT_EMAIL = os.environ.get("GIT_AUTHOR_EMAIL", "owner@mail.test")


def _token() -> str:
    for k in ("GITHUB_TOKEN", "GH_TOKEN", "GITHUB_MEMORY_TOKEN"):
        v = (os.environ.get(k) or "").strip()
        if v:
            return v
    return ""


def _headers():
    tok = _token()
    if not tok:
        return None, "no GitHub token — set GITHUB_TOKEN (or GITHUB_MEMORY_TOKEN) in ~/.agent_env"
    return {
        "Authorization": f"token {tok}",
        "User-Agent": "zara",
        "Accept": "application/vnd.github+json",
    }, None


def _create_repo(name: str, private: bool = True, description: str = "") -> dict:
    h, err = _headers()
    if err:
        return {"error": err}
    me = requests.get(f"{API}/user", headers=h, timeout=20)
    if me.status_code != 200:
        return {"error": f"GitHub auth failed (HTTP {me.status_code})"}
    owner = me.json().get("login")
    chk = requests.get(f"{API}/repos/{owner}/{name}", headers=h, timeout=20)
    if chk.status_code == 200:
        d = chk.json()
        return {"exists": True, "owner": owner, "name": name,
                "html_url": d["html_url"], "ssh_url": d["ssh_url"]}
    r = requests.post(f"{API}/user/repos", headers=h, timeout=30, json={
        "name": name, "private": bool(private),
        "description": description or "", "auto_init": False})
    if r.status_code not in (200, 201):
        try:
            msg = r.json().get("message")
        except Exception:
            msg = r.text[:200]
        return {"error": f"create failed (HTTP {r.status_code}): {msg}"}
    d = r.json()
    return {"created": True, "owner": owner, "name": name,
            "html_url": d["html_url"], "ssh_url": d["ssh_url"]}


def _run(args, cwd):
    try:
        p = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=180)
        return p.returncode, (p.stdout + p.stderr).strip()
    except Exception as e:  # noqa: BLE001
        return 1, str(e)


def _publish_dir(path: str, name=None, private=True, description="",
                 message="Initial commit") -> str:
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isdir(path):
        return f"[error] not a directory: {path}"
    name = name or os.path.basename(path.rstrip("/"))

    info = _create_repo(name, private, description)
    if info.get("error"):
        return f"[error] {info['error']}"
    ssh_url, html = info["ssh_url"], info["html_url"]

    if not os.path.isdir(os.path.join(path, ".git")):
        rc, out = _run(["git", "init", "-b", "main"], path)
        if rc:
            return f"[error] git init: {out}"
    _run(["git", "add", "-A"], path)
    _run(["git", "-c", f"user.name={_COMMIT_NAME}", "-c", f"user.email={_COMMIT_EMAIL}",
          "commit", "-m", message], path)            # ok if nothing to commit
    _run(["git", "branch", "-M", "main"], path)
    _run(["git", "remote", "remove", "origin"], path)
    _run(["git", "remote", "add", "origin", ssh_url], path)
    rc, out = _run(["git", "push", "-u", "origin", "main"], path)
    if rc:
        return f"[partial] repo ready at {html} but push failed: {out[:300]}"
    verb = "exists; pushed" if info.get("exists") else "created + pushed"
    return f"✅ {verb} → {html}"


async def github_create_repo_fn(args, *, ctx):
    name = (args.get("name") or "").strip()
    if not name:
        return "[error] name is required"
    info = await asyncio.to_thread(
        _create_repo, name, bool(args.get("private", True)), args.get("description", ""))
    if info.get("error"):
        return f"[error] {info['error']}"
    verb = "already exists" if info.get("exists") else "created"
    return f"✅ repo {verb}: {info['html_url']}  (clone: {info['ssh_url']})"


async def github_publish_dir_fn(args, *, ctx):
    path = (args.get("path") or "").strip()
    if not path:
        return "[error] path is required"
    return await asyncio.to_thread(
        _publish_dir, path,
        (args.get("name") or "").strip() or None,
        bool(args.get("private", True)),
        args.get("description", ""),
        args.get("message") or "Initial commit")


# ── lifecycle: commit/push, clone, list, PRs, issues ──────────────────────

def _default_owner():
    h, err = _headers()
    if err:
        return None, err
    me = requests.get(f"{API}/user", headers=h, timeout=20)
    if me.status_code != 200:
        return None, f"GitHub auth failed (HTTP {me.status_code})"
    return me.json().get("login"), None


def _commit_push(path: str, message: str, branch=None) -> str:
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isdir(os.path.join(path, ".git")):
        return f"[error] not a git repo: {path} (use github_publish_dir to create one)"
    if branch:
        _run(["git", "checkout", "-B", branch], path)
    _run(["git", "add", "-A"], path)
    rc, out = _run(["git", "-c", f"user.name={_COMMIT_NAME}", "-c",
                    f"user.email={_COMMIT_EMAIL}", "commit", "-m", message], path)
    if rc and "nothing to commit" in out.lower():
        return "nothing to commit (working tree clean)"
    rc, out = _run(["git", "push"], path)
    if rc:
        # first push of a new branch needs upstream
        cur = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], path)[1].strip()
        rc, out = _run(["git", "push", "-u", "origin", cur], path)
        if rc:
            return f"[error] push failed: {out[:300]}"
    return "✅ committed + pushed"


def _clone(repo: str, dest=None) -> str:
    owner, err = _default_owner()
    if err:
        return f"[error] {err}"
    if repo.startswith(("git@", "https://", "http://")):
        url = repo
        name = repo.rstrip("/").split("/")[-1].removesuffix(".git")
    else:
        if "/" not in repo:
            repo = f"{owner}/{repo}"
        url = f"git@github.com:{repo}.git"
        name = repo.split("/")[-1]
    root = os.path.expanduser(os.environ.get(
        "AGENT_WORKSPACE_ROOT", "~/files/agent_workspaces"))
    dest = os.path.abspath(os.path.expanduser(dest or os.path.join(root, name)))
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    rc, out = _run(["git", "clone", url, dest], os.path.dirname(dest))
    if rc:
        return f"[error] clone failed: {out[:300]}"
    return f"✅ cloned {repo} → {dest}"


def _list_repos(limit=30) -> str:
    h, err = _headers()
    if err:
        return f"[error] {err}"
    r = requests.get(f"{API}/user/repos",
                     headers=h, timeout=25,
                     params={"per_page": min(int(limit), 100), "sort": "updated"})
    if r.status_code != 200:
        return f"[error] HTTP {r.status_code}"
    rows = r.json()
    if not rows:
        return "no repos"
    out = [f"{len(rows)} most-recent repos:"]
    for d in rows:
        vis = "🔒" if d.get("private") else "🌐"
        out.append(f"  {vis} {d['full_name']} — {d.get('description') or '(no description)'}")
    return "\n".join(out)


def _open_pr(repo, title, head, base="main", body="") -> str:
    owner, err = _default_owner()
    if err:
        return f"[error] {err}"
    if "/" not in repo:
        repo = f"{owner}/{repo}"
    h, _ = _headers()
    r = requests.post(f"{API}/repos/{repo}/pulls", headers=h, timeout=30,
                      json={"title": title, "head": head, "base": base, "body": body or ""})
    if r.status_code not in (200, 201):
        return f"[error] PR failed (HTTP {r.status_code}): {r.json().get('message')}"
    return f"✅ PR opened: {r.json().get('html_url')}"


def _create_issue(repo, title, body="") -> str:
    owner, err = _default_owner()
    if err:
        return f"[error] {err}"
    if "/" not in repo:
        repo = f"{owner}/{repo}"
    h, _ = _headers()
    r = requests.post(f"{API}/repos/{repo}/issues", headers=h, timeout=30,
                      json={"title": title, "body": body or ""})
    if r.status_code not in (200, 201):
        return f"[error] issue failed (HTTP {r.status_code}): {r.json().get('message')}"
    return f"✅ issue created: {r.json().get('html_url')}"


async def github_commit_push_fn(args, *, ctx):
    path = (args.get("path") or "").strip()
    msg = (args.get("message") or "").strip()
    if not path or not msg:
        return "[error] path and message are required"
    return await asyncio.to_thread(_commit_push, path, msg, (args.get("branch") or "").strip() or None)


async def github_clone_fn(args, *, ctx):
    repo = (args.get("repo") or "").strip()
    if not repo:
        return "[error] repo is required (name, owner/name, or git url)"
    return await asyncio.to_thread(_clone, repo, (args.get("dest") or "").strip() or None)


async def github_list_repos_fn(args, *, ctx):
    return await asyncio.to_thread(_list_repos, int(args.get("limit", 30)))


async def github_open_pr_fn(args, *, ctx):
    repo = (args.get("repo") or "").strip()
    title = (args.get("title") or "").strip()
    head = (args.get("head") or "").strip()
    if not repo or not title or not head:
        return "[error] repo, title and head (branch) are required"
    return await asyncio.to_thread(_open_pr, repo, title, head,
                                   (args.get("base") or "main").strip(), args.get("body", ""))


async def github_create_issue_fn(args, *, ctx):
    repo = (args.get("repo") or "").strip()
    title = (args.get("title") or "").strip()
    if not repo or not title:
        return "[error] repo and title are required"
    return await asyncio.to_thread(_create_issue, repo, title, args.get("body", ""))
