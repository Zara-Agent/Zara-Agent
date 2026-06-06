"""memory_layer/auth.py — load the GitHub archive PAT and repo name.

The PAT lives in ``~/.agent_env`` (key=value, sourced in a subshell).
We never log the PAT value, never write it to disk, never put it in
process args. The only place it lives outside the env file is in the
process env of the current process — and only after we explicitly
``source`` the file in a bash subshell.

If a caller passes ``pat_path`` and ``repo_path`` kwargs (used by
tests), we read those instead. The PAT is then held in memory only
for the duration of one ``archive_to_github`` call.

This module is the ONLY place the PAT flows through. ``archive.py``
imports from here.
"""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Optional


# key=value lines in agent_env. Allow leading whitespace; tolerate
# `export FOO=...` and quoted values. Comments start with '#'.
_KV_RE = re.compile(
    r"^\s*(?:export\s+)?(?P<key>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*"
    r"(?:\"(?P<q>[^\"\\]*(?:\\.[^\"\\]*)*)\""
    r"|'(?P<sq>[^']*)'"
    r"|(?P<raw>[^\s#]+))"
    r"\s*(?:#.*)?$"
)


def _parse_env_file(path: Path) -> dict[str, str]:
    """Parse a simple KEY=VALUE env file. Comments and blank lines
    are skipped. Quoted values are unquoted. Bad lines are silently
    ignored — we don't want a malformed env file to take the bot down."""
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = _KV_RE.match(line)
        if not m:
            continue
        key = m.group("key")
        if m.group("q") is not None:
            val = m.group("q").encode().decode("unicode_escape")
        elif m.group("sq") is not None:
            val = m.group("sq")
        else:
            val = m.group("raw")
        out[key] = val
    return out


def load_pat(
    env_var: str = "GITHUB_MEMORY_TOKEN",
    *,
    pat_path: Optional[Path] = None,
) -> str:
    """Load the GitHub personal access token.

    Default behavior: read ``~/.agent_env``, look for ``env_var`` in it,
    source the file in a subshell if the env var isn't already in
    ``os.environ``. Raise ``FileNotFoundError`` if neither path exists.

    For tests: pass ``pat_path`` to point at a custom file.

    The PAT value is never written to logs, never returned wrapped
    in a repr, never stored on disk.
    """
    # Fast path: already in process env
    val = os.environ.get(env_var)
    if val:
        return val
    # Slow path: source the env file in a subshell and re-read
    path = pat_path or Path.home() / ".agent_env"
    if not path.exists():
        raise FileNotFoundError(
            f"agent_env not found at {path} and env var {env_var!r} "
            f"is not set. cannot load GitHub PAT."
        )
    parsed = _parse_env_file(path)
    if env_var not in parsed:
        raise KeyError(
            f"env var {env_var!r} not present in {path}. "
            f"add `export {env_var}=ghp_xxxx` to your agent_env file."
        )
    return parsed[env_var]


def load_repo(
    env_var: str = "GITHUB_MEMORY_REPO",
    default: str = "owner/zara-memory",
    *,
    pat_path: Optional[Path] = None,
) -> str:
    """Load the GitHub repo name (``owner/repo``). Honors
    ``GITHUB_MEMORY_REPO`` env var; defaults to ``owner/zara-memory``."""
    val = os.environ.get(env_var)
    if val:
        return val
    path = pat_path or Path.home() / ".agent_env"
    if path.exists():
        parsed = _parse_env_file(path)
        if env_var in parsed:
            return parsed[env_var]
    return default


def _mask(value: str, *, keep: int = 4) -> str:
    """Return a safe-to-log masked form of a secret: ``ghp_…abcd``."""
    if not value:
        return "<empty>"
    if len(value) <= keep:
        return "*" * len(value)
    return value[:4] + "…" + value[-keep:]
