"""Per-agent sandboxes.

Every sub-agent (coder/Rhea, reasoner/Sia, recruiter/Myra,
researcher/Zoya, ml_intern, …) gets its OWN working directory under
``AGENT_WORKSPACE_ROOT``:

    agent_workspaces/<agent>/
        results/   ← one markdown file per run (task + status + output)
        files/     ← a scratch dir the agent can drop artifacts into

Two reasons:

1. **Durable results.** Today a run's output only lives in the chat
   message we push back. Saving a copy here means every delegation
   leaves a record on disk Owner (or another agent) can go back to.
2. **Isolation.** Each agent has a private scratch space instead of
   everything dumping into the repo root.

The root sits UNDER the project dir (``~/files``) on purpose: the
coder's sandboxed ``run_command`` is locked to ``~/files``, so an
agent's own tools can still reach its workspace. The directory is
gitignored — results are disposable, not source.

This module is pure stdlib (no LLM, no network) and safe to import
anywhere.
"""

from __future__ import annotations

import logging
import os
import re
import time
from pathlib import Path
from typing import Iterable, Optional

logger = logging.getLogger(__name__)

# Repo root = parent of this file's package (``core/`` lives in the repo).
_REPO_ROOT = Path(__file__).resolve().parent.parent

WORKSPACE_ROOT = Path(
    os.environ.get("AGENT_WORKSPACE_ROOT", str(_REPO_ROOT / "agent_workspaces"))
)


def _slug(text: str, *, default: str = "agent") -> str:
    """Filesystem-safe slug: lowercase, alnum + dash, collapsed."""
    s = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return s or default


def workspace_for(agent_name: str) -> Path:
    """Return (creating if needed) the sandbox dir for ``agent_name``.
    Always returns a real, writable Path — falls back to a temp dir if
    the configured root can't be created."""
    name = _slug(agent_name)
    ws = WORKSPACE_ROOT / name
    try:
        (ws / "results").mkdir(parents=True, exist_ok=True)
        (ws / "files").mkdir(parents=True, exist_ok=True)
    except OSError as e:
        import tempfile
        ws = Path(tempfile.gettempdir()) / "zara_agent_workspaces" / name
        (ws / "results").mkdir(parents=True, exist_ok=True)
        (ws / "files").mkdir(parents=True, exist_ok=True)
        logger.warning(f"agent_workspace: fell back to {ws} ({e})")
    return ws


def save_result(
    agent_name: str,
    task: str,
    output: str,
    *,
    status: str = "success",
    files: Optional[Iterable[str]] = None,
) -> Optional[Path]:
    """Persist one run's result into ``<workspace>/results/`` as a
    timestamped markdown file. Returns the path, or None on failure
    (saving is best-effort — never let it break a delegation)."""
    try:
        ws = workspace_for(agent_name)
        ts = time.strftime("%Y%m%d_%H%M%S")
        slug = _slug(task, default="task")[:48]
        path = ws / "results" / f"{ts}_{slug}.md"
        lines = [
            f"# {agent_name} — run result",
            "",
            f"- when: {time.strftime('%Y-%m-%d %H:%M:%S')}",
            f"- status: {status}",
            f"- task: {task}",
            "",
            "## output",
            "",
            (output or "(no output)").strip(),
        ]
        flist = list(files or [])
        if flist:
            lines += ["", "## files produced", ""]
            lines += [f"- {f}" for f in flist]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path
    except Exception as e:
        logger.warning(f"agent_workspace: save_result failed for {agent_name}: {e}")
        return None


def rel_to_repo(path: Path | str) -> str:
    """Render ``path`` relative to the repo root when possible (nicer to
    show Owner than an absolute /data/data/... path)."""
    try:
        return str(Path(path).resolve().relative_to(_REPO_ROOT))
    except Exception:
        return str(path)
