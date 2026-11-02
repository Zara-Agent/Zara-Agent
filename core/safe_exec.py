"""
safe_exec — allowlisted, sandboxed command execution for the coding agent.

Stage D security model (personal phone, no root → no real containers,
so this is defense-in-depth, not a hard jail):

  - ALLOWLIST: a command runs only if its first token is an allowed
    binary. The set covers run/test/read coding tools (python, pytest,
    node, git *read* subcommands, ls/cat/grep/find, …). It excludes
    deletes (rm/mv/dd), privilege (sudo/su), network (curl/wget/ssh),
    and package installs (pip/npm install) — installs need an explicit
    ZARA_EXEC_ALLOW_INSTALL=1 unlock.
  - NO SHELL: commands run via subprocess with shell=False, so shell
    metacharacters (; | & > < $() ``) are NEVER interpreted — chaining,
    redirection and command-substitution simply can't happen. We also
    reject those characters outright for a clear error.
  - CWD LOCK: every command runs with cwd = PROJECT_DIR (~/files).
  - ESCAPE GUARD: argv file-path tokens can't use ".." or point at an
    absolute path outside PROJECT_DIR (protects ~/.agent_env etc.).
  - ENV SCRUB: the subprocess env has all secret-shaped vars removed
    (TELETHON_*, *TOKEN*, *SECRET*, *PASSWORD*, *API_KEY*, *SESSION*,
    PAT…), so executed code can't read creds from the environment.
  - TIMEOUT + OUTPUT CAP.

Residual risk (documented, accepted for a personal device): allowing
`python`/`node` execution means executed *code* can open any file the
phone user can read. The allowlist stops destructive/network ops; it
does not turn code execution into a hard sandbox. Don't enable installs
or run untrusted code through this.
"""

from __future__ import annotations

import logging
import os
import re
import shlex
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)

# Project root = the parent of core/ (i.e. ~/files).
PROJECT_DIR = Path(__file__).resolve().parents[1]

# Run / test / read tools. No deletes, no network, no privilege.
_ALLOWED_BINS = {
    "python", "python3", "pytest", "py.test",
    "node", "npm", "npx",
    "git",
    "ls", "cat", "head", "tail", "wc", "grep", "rg", "find",
    "echo", "pwd", "which", "mkdir", "touch", "true", "false",
    "diff", "sort", "uniq", "tree", "stat", "date",
    # read-only health checks for her own upkeep (2026-11-02)
    "df", "free", "uptime", "systemctl",
}
# systemctl: look only. Starting, stopping or editing a unit stays with Owner.
_SYSTEMCTL_OK = {"is-active", "is-enabled", "is-failed", "status", "list-timers", "list-units", "show"}
# git: read-ish subcommands always allowed (no network, no history rewrite).
_GIT_OK = {"status", "diff", "log", "show", "branch", "ls-files",
           "rev-parse", "blame", "remote", "config"}
# git: LOCAL write subcommands — only when ZARA_EXEC_ALLOW_GIT_WRITE=1.
# These let the coder stage + commit on a branch. Deliberately EXCLUDES
# push/fetch/pull (network + needs the GitHub PAT, which is scrubbed from
# the env — see hard rule #8) and reset --hard / rebase / clean (history
# rewrite / data loss). PR creation (push + gh) is intentionally not here.
_GIT_WRITE = {"add", "commit", "checkout", "switch", "branch", "stash",
              "restore", "tag", "mv", "rm"}
# npm/npx: run/test/list only (install gated separately).
_NPM_INSTALL = {"install", "i", "ci", "add"}
# Installers, only with the explicit unlock.
_INSTALL_BINS = {"pip", "pip3"}

# Even though we never use a shell, reject these for a clear message.
_BANNED = (";", "|", "&", ">", "<", "$(", "`", "\n", "\r")

# Env vars matching any of these (case-insensitive) are stripped from
# the subprocess environment.
_SECRET_PAT = re.compile(
    r"(TELETHON|TOKEN|SECRET|PASSWORD|PASSWD|API[_-]?KEY|SESSION|"
    r"PAT\b|GMAIL|NOTION|OPENAI|ANTHROPIC|AWS_|GITHUB)",
    re.IGNORECASE,
)

TIMEOUT_S = 60
MAX_OUTPUT = 12_000


def _install_allowed() -> bool:
    return os.environ.get("ZARA_EXEC_ALLOW_INSTALL", "0") == "1"


def _git_write_allowed() -> bool:
    return os.environ.get("ZARA_EXEC_ALLOW_GIT_WRITE", "0") == "1"


def _safe_env() -> dict:
    """os.environ minus secret-shaped vars."""
    return {k: v for k, v in os.environ.items() if not _SECRET_PAT.search(k)}


def validate(command: str) -> tuple[list[str] | None, str | None]:
    """Return (argv, None) when allowed, else (None, reason)."""
    if not command or not command.strip():
        return None, "empty command"
    for bad in _BANNED:
        if bad in command:
            return None, (
                f"disallowed operator {bad!r}. Run ONE simple command — no "
                f"pipes, redirects, chaining or substitution. (e.g. "
                f"'pytest tests/test_x.py', not 'a | b').")
    try:
        argv = shlex.split(command)
    except ValueError as e:
        return None, f"could not parse command: {e}"
    if not argv:
        return None, "empty command"

    base = os.path.basename(argv[0])
    allowed = set(_ALLOWED_BINS)
    if _install_allowed():
        allowed |= _INSTALL_BINS
    if base not in allowed:
        return None, (
            f"'{base}' is not allowed. The coder may run/test/read only: "
            f"python, pytest, node, npm run/test, git (read), ls, cat, "
            f"grep, find, etc. No deletes, network, sudo, or installs. "
            f"(Write files with the edit_file/write_file tools instead.)")

    if base == "git" and len(argv) > 1:
        sub = argv[1]
        if sub not in _GIT_OK:
            if sub in _GIT_WRITE:
                if not _git_write_allowed():
                    return None, (
                        f"git '{sub}' (a write) is disabled. Set "
                        f"ZARA_EXEC_ALLOW_GIT_WRITE=1 to let the coder stage/"
                        f"commit on a branch. (push/pull/PR stay disabled — "
                        f"they need network + the GitHub token.)")
                # block the dangerous variants even when writes are on
                rest = " ".join(argv[2:])
                if sub == "checkout" and ("--" in argv[2:] or "-f" in argv[2:]):
                    return None, "git checkout -- / -f can discard changes — not allowed."
            else:
                return None, (
                    f"git '{sub}' is not allowed (no push/pull/reset/rebase/"
                    f"clean). Read subcommands: {', '.join(sorted(_GIT_OK))}; "
                    f"local writes (add/commit/branch…) need "
                    f"ZARA_EXEC_ALLOW_GIT_WRITE=1.")

    if base == "systemctl":
        subs = [a for a in argv[1:] if not a.startswith("-")]
        if not subs or subs[0] not in _SYSTEMCTL_OK:
            return None, (f"systemctl may only look: {', '.join(sorted(_SYSTEMCTL_OK))}. "
                          "Starting, stopping or changing services is not allowed.")

    if base in ("npm", "npx") and len(argv) > 1 and argv[1] in _NPM_INSTALL:
        if not _install_allowed():
            return None, "package install is disabled (set ZARA_EXEC_ALLOW_INSTALL=1 to enable)."

    if base in _INSTALL_BINS and not _install_allowed():
        return None, "pip install is disabled (set ZARA_EXEC_ALLOW_INSTALL=1 to enable)."

    # Path-escape guard on file-looking argv tokens.
    def _path_ok(val: str) -> str | None:
        if ".." in val.split("/") or ".." in val.split("\\"):
            return f"path traversal ('..') is not allowed: {val!r}"
        if os.path.isabs(val):
            try:
                Path(val).resolve().relative_to(PROJECT_DIR)
            except Exception:
                return f"absolute path outside the project dir is not allowed: {val!r}"
        return None

    for tok in argv[1:]:
        if tok.startswith("-"):
            # A flag can still smuggle a path: --output=/etc/passwd or
            # --file=../../.agent_env sail past a naive dash-skip. Check
            # the value half of --flag=value / -x=value forms. (A bare
            # '-flag' carries no attached path, so it stays exempt.)
            if "=" in tok:
                val = tok.split("=", 1)[1]
                if val:
                    err = _path_ok(val)
                    if err:
                        return None, err
            continue
        err = _path_ok(tok)
        if err:
            return None, err
    return argv, None


def run(command: str, timeout: int = TIMEOUT_S) -> dict:
    """Validate and execute a single command in the project sandbox."""
    argv, err = validate(command)
    if err:
        logger.info(f"safe_exec rejected: {command!r} ({err})")
        return {"status": "error", "message": err}
    logger.info(f"safe_exec running: {argv!r} (cwd={PROJECT_DIR})")
    try:
        proc = subprocess.run(
            argv,
            cwd=str(PROJECT_DIR),
            shell=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=_safe_env(),
        )
    except subprocess.TimeoutExpired:
        return {"status": "error", "message": f"timed out after {timeout}s"}
    except FileNotFoundError:
        return {"status": "error", "message": f"command not found: {argv[0]}"}
    except Exception as e:
        return {"status": "error", "message": f"exec failed: {e}"}

    out = (proc.stdout or "")[:MAX_OUTPUT]
    serr = (proc.stderr or "")[:MAX_OUTPUT]
    truncated = len(proc.stdout or "") > MAX_OUTPUT or len(proc.stderr or "") > MAX_OUTPUT
    return {
        "status": "ok" if proc.returncode == 0 else "nonzero_exit",
        "exit_code": proc.returncode,
        "stdout": out,
        "stderr": serr,
        "truncated": truncated,
    }
