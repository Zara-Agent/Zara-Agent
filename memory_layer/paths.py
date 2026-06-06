"""memory_layer/paths.py — on-disk locations for the memory layer.

The memory layer lives under ``cwd() / .memory/`` so the layer is
self-contained, gitignored, and easy to wipe (rm -rf .memory/) if
anything goes wrong. The existing ``~/zara_memory/`` sqlite stores
(ConversationMemory, HindsightMemory) are *not* touched.

Two env vars are honored:

  MEMORY_LAYER_DIR   override the base directory
  GITHUB_MEMORY_REPO the default github repo for archive (Phase 7)
"""
from __future__ import annotations

import os
from pathlib import Path


def _base_dir() -> Path:
    """Return the memory-layer base dir, honoring MEMORY_LAYER_DIR."""
    override = os.environ.get("MEMORY_LAYER_DIR")
    if override:
        return Path(override)
    return Path.cwd() / ".memory"


def memory_dir() -> Path:
    """The base .memory/ directory. Created lazily by callers."""
    return _base_dir()


def day_path(date_str: str) -> Path:
    """Path to the markdown file for a given day (YYYY-MM-DD)."""
    return _base_dir() / f"{date_str}.md"


def bootstrap_dir() -> Path:
    """The bootstrap/ directory inside the memory layer."""
    return _base_dir() / "bootstrap"


def index_path() -> Path:
    """Path to the local sqlite index file."""
    return _base_dir() / "index.sqlite"


def commits_audit_path() -> Path:
    """Path to the commit audit JSONL log (one row per pre-commit check)."""
    return _base_dir() / "agent_commits.jsonl"


def archive_clone_dir() -> Path:
    """Where the github archive clone lives. Created by Phase 7."""
    return _base_dir() / "archive"


def github_repo_default() -> str:
    """Default github repo for archive pushes."""
    return os.environ.get("GITHUB_MEMORY_REPO", "owner/zara-memory")


def github_pat_env_var() -> str:
    """Name of the env var holding the github PAT. Used by auth.py."""
    return os.environ.get("GITHUB_MEMORY_TOKEN_ENV", "GITHUB_MEMORY_TOKEN")
