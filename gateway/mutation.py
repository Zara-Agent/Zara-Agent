"""
mutation — audit log + safety net for agent self-modifications.

The agent can edit its own source files (read+write+hot-reload model).
That power needs a guardrail: every mutation must be logged, dry-runnable,
and reversible.

This module provides:
  MutationLog    — append-only JSONL log of every change
  dry_run(path)  — does the file parse? do its imports resolve?
  apply_change() — write + verify + commit; rolls back on failure
  list_recent()  — for /mutations command in Telegram

The log lives in ~/.agent_data/mutations.jsonl.  It's small (one line
per change) and human-readable.
"""

from __future__ import annotations

import ast
import importlib
import json
import logging
import shutil
import tempfile
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Optional


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Record
# ---------------------------------------------------------------------------

@dataclass
class MutationRecord:
    ts: float
    actor: str              # "agent" or "operator"
    kind: str               # "edit_file" | "write_file" | "reload_skill" | "register_skill" | "evolve_skill"
    path: str               # file path or skill name
    summary: str            # one-line description
    diff: Optional[str] = None   # unified diff if available
    backup: Optional[str] = None  # path to backup of pre-change content
    success: bool = True
    error: Optional[str] = None
    extra: dict[str, Any] = None  # type: ignore
    # Genealogy: if this mutation created a new skill variant, `parent` is
    # the name of the skill it was evolved from.  Set by the agent (or
    # champion_promoter) when it writes a new tools.py under a new name.
    parent: Optional[str] = None


# ---------------------------------------------------------------------------
# Dry-run validation
# ---------------------------------------------------------------------------

# Output dirs holding code meant to RUN ELSEWHERE (Owner's RTX 4060 PC),
# not on the phone. Their scripts legitimately import torch/transformers/
# peft etc. which are deliberately absent here — so import-resolution must
# be SKIPPED for them, or every ml_intern/coder deliverable gets rolled
# back ("import 'torch' fails: No module named 'torch'") and never saves.
# Syntax is still checked. Matched on any path component.
_NO_IMPORT_CHECK_DIRS = {"finetune", "recruiter_reports", "agent_workspaces"}


def dry_run_python(path: Path, *, check_imports: bool = True) -> tuple[bool, str]:
    """Check that `path` is a syntactically valid Python file and (unless
    ``check_imports`` is False) that its imports resolve.  Returns
    (ok, message)."""
    try:
        src = path.read_text(encoding="utf-8")
    except Exception as e:
        return False, f"could not read {path}: {e}"
    try:
        tree = ast.parse(src, filename=str(path))
    except SyntaxError as e:
        return False, f"syntax error: {e}"
    if not check_imports:
        return True, "ok (syntax only — imports not checked for offboard script)"
    # Check imports resolve (best-effort — actually importable modules
    # we can probe; relative imports we skip)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                try:
                    importlib.import_module(alias.name)
                except ImportError as e:
                    return False, f"import {alias.name!r} fails: {e}"
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.module:
                # relative — skip (can't resolve without package context)
                continue
            if node.module:
                try:
                    importlib.import_module(node.module)
                except ImportError as e:
                    return False, f"from {node.module!r} import ... fails: {e}"
    return True, "ok"


# ---------------------------------------------------------------------------
# MutationLog
# ---------------------------------------------------------------------------

class MutationLog:
    """Append-only JSONL log of all self-modifications."""

    def __init__(self, log_path: str | Path):
        self.path = Path(log_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # touch
        if not self.path.exists():
            self.path.touch()

    def append(self, record: MutationRecord):
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
        logger.info(
            f"mutation: {record.kind} on {record.path} — "
            f"{'ok' if record.success else 'FAILED: ' + (record.error or '')}"
        )

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        # Read tail efficiently — small files, so just read all
        lines = self.path.read_text(encoding="utf-8").splitlines()
        out = []
        for line in lines[-limit:]:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out

    def all(self) -> list[dict[str, Any]]:
        """Every record in the log (oldest first).  Same shape as recent().

        Use this for genealogy — lineage walks need the full history,
        not just the tail.  Bounded by the fact that the log is small
        (one line per mutation)."""
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out

    def lineage(self, name: str) -> dict[str, list]:
        """For a given skill name, return the chain of mutations that
        created/edited/evolved it, plus all known children.

        Shape:
            {
              "ancestors": [name, ...],   # parent -> grandparent -> ...
              "children":  [name, ...],   # names of skills evolved from this one
            }

        "Ancestors" walks up via the `parent` field on records.  We
        don't require a separate register record for each ancestor —
        the parent pointer is enough to establish the link.

        "Children" comes from any record where `parent == name`.

        The log is read fully (small file), so this is fine for the
        sizes we expect (hundreds to low thousands of entries).
        """
        records = self.all()
        # Index by path/name for quick lookup
        by_path: dict[str, list[dict]] = {}
        for r in records:
            by_path.setdefault(r.get("path", ""), []).append(r)

        # Walk back via `parent` pointers
        ancestors: list[str] = []
        current = name
        seen = set()
        for _ in range(100):  # bounded — no real lineage goes this deep
            if current in seen:
                break
            seen.add(current)
            parent = None
            # Look for a record on `current`'s path that names a parent
            for r in by_path.get(current, []):
                p = r.get("parent")
                if p and p != current:
                    parent = p
                    break
            if parent is None:
                # Try matching by path layout: skills/<current>/tools.py
                for path, recs in by_path.items():
                    if path.endswith(f"/{current}.py") or path.endswith(f"/{current}/tools.py"):
                        for r in recs:
                            p = r.get("parent")
                            if p and p != current:
                                parent = p
                                break
                        if parent:
                            break
            if parent is None:
                break
            ancestors.append(parent)
            current = parent

        # Children: any record where parent == name
        children: list[str] = []
        for r in records:
            if r.get("parent") == name and r.get("path"):
                child = r["path"]
                if child not in children:
                    children.append(child)

        return {"ancestors": ancestors, "children": children}


# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------

def apply_text_change(
    path: Path,
    old: str,
    new: str,
    *,
    log: Optional[MutationLog] = None,
    actor: str = "agent",
    summary: str = "",
) -> tuple[bool, str]:
    """Replace `old` with `new` in `path`.  Validates, backs up, writes,
    re-validates.  On failure, rolls back from the backup.

    For Python files, also runs dry_run_python() before AND after.
    """
    if not path.exists():
        return False, f"file not found: {path}"
    try:
        original = path.read_text(encoding="utf-8")
    except Exception as e:
        return False, f"could not read {path}: {e}"

    if old not in original:
        return False, "old text not found in file (must match exactly)"

    # Pre-flight: does the result parse?
    updated = original.replace(old, new, 1)
    if path.suffix == ".py":
        try:
            compile(updated, str(path), "exec")
        except SyntaxError as e:
            return False, f"result has syntax error: {e}"

    # Back up the original to a temp file
    backup = tempfile.NamedTemporaryFile(
        prefix=f"{path.name}.bak.",
        delete=False, dir=path.parent,
    )
    backup_path = Path(backup.name)
    backup.write(original.encode("utf-8"))
    backup.close()

    # Write
    try:
        path.write_text(updated, encoding="utf-8")
    except Exception as e:
        # Restore
        shutil.copy2(str(backup_path), str(path))
        return False, f"write failed (rolled back): {e}"

    # Post-flight validation (Python only)
    if path.suffix == ".py":
        ok, msg = dry_run_python(path)
        if not ok:
            # Roll back
            shutil.copy2(str(backup_path), str(path))
            return False, f"post-write validation failed (rolled back): {msg}"

    # Commit: log + delete backup (or keep it for one day)
    if log is not None:
        log.append(MutationRecord(
            ts=time.time(),
            actor=actor,
            kind="edit_file",
            path=str(path),
            summary=summary or f"replaced {len(old)} chars with {len(new)}",
            backup=str(backup_path),
            success=True,
        ))
    # Keep the backup — the mutation log records its path.  Operator
    # can rm them later if disk fills.
    return True, f"ok ({len(old)} -> {len(new)} chars; backup at {backup_path.name})"


def apply_full_write(
    path: Path,
    content: str,
    *,
    log: Optional[MutationLog] = None,
    actor: str = "agent",
    summary: str = "",
) -> tuple[bool, str]:
    """Overwrite `path` with `content`.  Backs up, writes, validates.
    On failure rolls back."""
    if path.exists():
        try:
            original = path.read_text(encoding="utf-8")
        except Exception as e:
            return False, f"could not read existing {path}: {e}"
    else:
        original = ""

    # Pre-flight syntax check (python only)
    if path.suffix == ".py":
        try:
            compile(content, str(path), "exec")
        except SyntaxError as e:
            return False, f"new content has syntax error: {e}"

    backup = tempfile.NamedTemporaryFile(
        prefix=f"{path.name}.bak.",
        delete=False, dir=path.parent if path.parent.exists() else None,
    )
    backup_path = Path(backup.name)
    if original:
        backup.write(original.encode("utf-8"))
    backup.close()

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    except Exception as e:
        if original:
            shutil.copy2(str(backup_path), str(path))
        return False, f"write failed (rolled back): {e}"

    if path.suffix == ".py":
        # Skip import-resolution for offboard deliverables (finetune/ etc.)
        # — they import GPU/ML libs absent on the phone by design.
        check_imports = not (_NO_IMPORT_CHECK_DIRS & set(path.parts))
        ok, msg = dry_run_python(path, check_imports=check_imports)
        if not ok:
            if original:
                shutil.copy2(str(backup_path), str(path))
            else:
                path.unlink(missing_ok=True)
            return False, f"post-write validation failed (rolled back): {msg}"

    if log is not None:
        log.append(MutationRecord(
            ts=time.time(),
            actor=actor,
            kind="write_file",
            path=str(path),
            summary=summary or f"wrote {len(content)} chars",
            backup=str(backup_path),
            success=True,
        ))
    return True, f"ok ({len(content)} chars)"


# ---------------------------------------------------------------------------
# Rollback
# ---------------------------------------------------------------------------

def find_latest_backup(
    target: Path | str,
    log: "MutationLog",
) -> tuple[Optional[Path], Optional[dict]]:
    """Find the most recent successful mutation for `target` that has a
    backup file still on disk.

    `target` can be a path (matched against `record.path`) or a skill
    name (matched against the basename of the recorded path, e.g.
    `my_skill` matches `.../skills/my_skill/tools.py`).

    Returns (backup_path, record_dict) or (None, None) if no rollback
    is possible.
    """
    target_path = Path(target) if isinstance(target, str) else target
    target_str = str(target_path)
    target_name = target_path.name
    candidates: list[dict] = []
    for rec in log.recent(limit=1000):  # bounded scan; log is small
        rec_path = rec.get("path", "")
        # Match by exact path OR by basename (so "my_skill" finds
        # "skills/my_skill/tools.py")
        if rec_path != target_str and not rec_path.endswith("/" + target_name):
            continue
        if not rec.get("success"):
            continue
        backup = rec.get("backup")
        if not backup:
            continue
        if not Path(backup).exists():
            continue
        candidates.append(rec)
    if not candidates:
        return None, None
    # Newest first
    candidates.sort(key=lambda r: r.get("ts", 0), reverse=True)
    return Path(candidates[0]["backup"]), candidates[0]


def rollback_to_backup(
    target: Path | str,
    log: "MutationLog",
    *,
    actor: str = "agent",
    summary: str = "",
) -> tuple[bool, str]:
    """Revert `target` to the most recent successful backup recorded
    in the mutation log.

    The current contents are NOT backed up here — the assumption is
    that you want to go *back* to the previous version, and the new
    (broken) version is what's getting overwritten.  If you need a
    belt-and-braces approach, copy `target` aside first.

    Logs a new entry of kind 'rollback_skill' (or 'rollback_file' if
    the target isn't under skills/) on success.
    """
    backup_path, record = find_latest_backup(target, log)
    if backup_path is None:
        return False, f"no rollback backup found for {target}"
    target_path = Path(target) if isinstance(target, str) else target
    try:
        shutil.copy2(str(backup_path), str(target_path))
    except Exception as e:
        return False, f"copy failed: {e}"
    kind = "rollback_skill" if "skills/" in str(target_path) else "rollback_file"
    log.append(MutationRecord(
        ts=time.time(),
        actor=actor,
        kind=kind,
        path=str(target_path),
        summary=summary or f"reverted to backup of {record.get('kind', '?')} from {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(record.get('ts', 0)))}",
        backup=str(backup_path),
        success=True,
        extra={"rolled_back_from_record": record},
    ))
    return True, f"rolled back to {backup_path} (from {record.get('kind')} at {record.get('ts')})"


# ---------------------------------------------------------------------------
# Genealogy helpers
# ---------------------------------------------------------------------------

def next_child_name(
    parent: str,
    log: "MutationLog",
    *,
    taken: Optional[set[str]] = None,
) -> str:
    """Propose a child skill name based on the parent and the existing
    log.  Default scheme: `<parent>_v2`, `<parent>_v3`, ...

    `taken` is an optional set of names to also avoid (e.g. live
    registry names).  The first available suffix wins.
    """
    taken = set(taken or set())
    # Add any names already in the log as a path (catches planned
    # children that haven't been registered yet)
    for r in log.all():
        path = r.get("path", "")
        if path:
            taken.add(path)
    n = 2
    while True:
        candidate = f"{parent}_v{n}"
        if candidate not in taken:
            return candidate
        n += 1
        if n > 9999:
            # Pathological — fall back to a timestamp suffix
            return f"{parent}_v{int(time.time())}"
