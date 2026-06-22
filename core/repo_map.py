"""core/repo_map.py — a fast structural map of the codebase.

The coder's "eyes": instead of blind-grepping, it can ask for a compact
map of the repo — every Python file with its top-level classes,
functions (with signatures), and imports — so it knows WHERE things
live before it starts reading. This is the archaeologist idea, native
and dependency-free: pure `ast` + stdlib, no pip install, no LLM.

Built to be cheap and safe on the phone:
  - skips heavy/noise dirs (zara_env, unsloth_compiled_cache, .git, …);
  - caps files scanned and output size so a huge tree can't blow up the
    prompt or the wall clock;
  - never raises — a parse error on one file is logged and skipped.

Public entry: ``build_repo_map(root, ...)`` returns a markdown string.
"""
from __future__ import annotations

import ast
import logging
from pathlib import Path
from typing import Iterable, Optional

logger = logging.getLogger(__name__)

# Directories we never want in the map (vendored envs, caches, build junk).
_SKIP_DIRS = {
    "zara_env", "unsloth_compiled_cache", ".git", "__pycache__",
    ".memory", ".agent_data", "node_modules", ".venv", "venv",
    "site-packages", ".mypy_cache", ".pytest_cache", "data",
    "recruiter_reports", "finetune",
}


def _iter_py_files(root: Path, max_files: int) -> Iterable[Path]:
    count = 0
    for p in sorted(root.rglob("*.py")):
        # Match skip dirs against the path RELATIVE to the scan root —
        # the absolute path can legitimately contain a skip token (e.g.
        # the phone's temp dir lives under /data/data/com.termux/…, and
        # 'data' is a skip token).
        try:
            rel_parts = p.relative_to(root).parts
        except ValueError:
            rel_parts = p.parts
        if any(part in _SKIP_DIRS for part in rel_parts):
            continue
        yield p
        count += 1
        if count >= max_files:
            logger.info("repo_map: hit max_files=%d cap", max_files)
            return


def _sig(node: ast.AST) -> str:
    """Render a def/async-def signature like ``foo(a, b=1, *args)``."""
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return getattr(node, "name", "?")
    a = node.args
    parts: list[str] = []
    posonly = getattr(a, "posonlyargs", [])
    for arg in posonly:
        parts.append(arg.arg)
    if posonly:
        parts.append("/")
    # positional args with defaults aligned to the tail
    defaults = list(a.defaults)
    n_no_default = len(a.args) - len(defaults)
    for i, arg in enumerate(a.args):
        if i >= n_no_default:
            parts.append(f"{arg.arg}=…")
        else:
            parts.append(arg.arg)
    if a.vararg:
        parts.append(f"*{a.vararg.arg}")
    elif a.kwonlyargs:
        parts.append("*")
    for arg in a.kwonlyargs:
        parts.append(f"{arg.arg}=…")
    if a.kwarg:
        parts.append(f"**{a.kwarg.arg}")
    prefix = "async " if isinstance(node, ast.AsyncFunctionDef) else ""
    return f"{prefix}{node.name}({', '.join(parts)})"


def _summarize_file(path: Path, root: Path, max_imports: int = 8) -> str:
    try:
        src = path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src)
    except Exception as e:  # noqa: BLE001
        logger.debug("repo_map: skip %s (%s)", path, e)
        return ""
    rel = path.relative_to(root).as_posix()
    classes: list[str] = []
    funcs: list[str] = []
    imports: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            methods = [
                _sig(n) for n in node.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            head = f"class {node.name}"
            if methods:
                shown = ", ".join(methods[:10])
                more = "" if len(methods) <= 10 else f" (+{len(methods) - 10} more)"
                head += f": {shown}{more}"
            classes.append(head)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs.append(_sig(node))
        elif isinstance(node, ast.Import):
            for n in node.names:
                imports.append(n.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            imports.append(mod)
    lines = [f"### {rel}"]
    if imports:
        uniq = list(dict.fromkeys(imports))[:max_imports]
        lines.append(f"- imports: {', '.join(uniq)}")
    for c in classes:
        lines.append(f"- {c}")
    if funcs:
        lines.append(f"- functions: {', '.join(funcs[:20])}")
    # File with nothing top-level (only runtime code) — still note it exists.
    if not classes and not funcs and not imports:
        lines.append("- (no top-level defs)")
    return "\n".join(lines)


def build_repo_map(
    root: Optional[str | Path] = None,
    *,
    subdir: Optional[str] = None,
    max_files: int = 120,
    max_chars: int = 14000,
) -> str:
    """Return a compact markdown map of the repo's Python structure.

    ``subdir`` narrows the scan to one package (e.g. 'gateway'); without
    it the whole project (minus vendored/cache dirs) is mapped. Output is
    capped at ``max_chars`` so it stays prompt-friendly.
    """
    base = Path(root).expanduser() if root else Path.cwd()
    scan_root = base / subdir if subdir else base
    if not scan_root.exists():
        return f"[error] no such path: {scan_root}"
    header = (
        f"# Repo map — {scan_root.name}/\n"
        "Structural overview (classes, functions, imports) so you know "
        "where to look before reading. Not exhaustive; read the file for "
        "bodies.\n"
    )
    out_parts = [header]
    total = len(header)
    n = 0
    for path in _iter_py_files(scan_root, max_files):
        block = _summarize_file(path, base)
        if not block:
            continue
        if total + len(block) + 2 > max_chars:
            out_parts.append(f"\n… (map truncated at {max_chars} chars — "
                             "narrow with subdir= for more detail)")
            break
        out_parts.append(block)
        total += len(block) + 2
        n += 1
    out_parts.insert(1, f"_{n} files mapped._\n")
    return "\n\n".join(out_parts)
