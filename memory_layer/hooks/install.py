"""memory_layer/hooks/install.py — install the pre-commit hook into a repo.

Usage::

    python memory_layer/hooks/install.py --target .
    python memory_layer/hooks/install.py --target /path/to/repo

Copies ``memory_layer/hooks/pre-commit`` to ``<target>/.git/hooks/pre-commit``
and ``chmod 755`` it. Idempotent: re-running overwrites the existing hook.

Doesn't touch anything outside the target repo. Doesn't run the hook
itself — it only installs it.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path


def install(target: Path) -> Path:
    target = target.resolve()
    git_dir = target / ".git"
    if not git_dir.exists():
        raise SystemExit(f"error: {target} is not a git repo (no .git/)")
    hooks_dir = git_dir / "hooks"
    hooks_dir.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).resolve().parent / "pre-commit"
    if not src.exists():
        raise SystemExit(f"error: hook source not found at {src}")
    dst = hooks_dir / "pre-commit"
    shutil.copy2(src, dst)
    os.chmod(dst, 0o755)
    return dst


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--target", default=".", help="path to a git repo (default: cwd)")
    args = p.parse_args()
    dst = install(Path(args.target))
    print(f"installed: {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
