"""core/code_analysis.py — native codebase intelligence (archaeologist,
built in-house with stdlib `ast` only — no pip install, no LLM).

Two analyses that give the most value for Zara's self-maintenance
(CLAUDE.md has standing TODOs about stale duplicate modules):

  - find_dead_code(): top-level functions/classes that are DEFINED but
    never REFERENCED anywhere in the repo — candidates for deletion.
    This is the call-graph signal archaeologist scores; we report
    *candidates*, not certainties, and list the caveats, because Python
    has dynamic dispatch (getattr/strings/registries) a static pass
    can't see.
  - score_complexity(): cyclomatic complexity per function, ranked, so
    you can find the gnarly functions worth refactoring.

Reuses repo_map's file iteration + skip-dir set so both tools agree on
what "the codebase" is and neither walks the vendored env.
"""
from __future__ import annotations

import ast
import logging
from pathlib import Path
from typing import Optional

from core.repo_map import _iter_py_files, _SKIP_DIRS  # noqa: F401 (shared)

logger = logging.getLogger(__name__)

# Names we never flag as dead even if no static reference is found —
# common entry points / framework hooks invoked by name or by the runtime.
_DEAD_CODE_WHITELIST = {
    "main", "run", "setup", "teardown", "tick",
    "__init__", "__call__", "__enter__", "__exit__", "__repr__",
}


# ── dead code ────────────────────────────────────────────────────────


def _collect_defs(tree: ast.AST, rel: str) -> list[tuple[str, int, str]]:
    """(name, lineno, kind) for top-level funcs/classes in one file."""
    out: list[tuple[str, int, str]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append((node.name, node.lineno, "function"))
        elif isinstance(node, ast.ClassDef):
            out.append((node.name, node.lineno, "class"))
    return out


def _collect_refs(tree: ast.AST) -> set[str]:
    """Every identifier that appears as a *reference*: a bare Name, an
    attribute (.foo), a decorator, or inside a string-ish call. We also
    fold in string literals so name-based registries (register("foo"))
    don't false-positive a definition as dead."""
    refs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            refs.add(node.id)
        elif isinstance(node, ast.Attribute):
            refs.add(node.attr)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # a string equal to a symbol name (decorators-by-name,
            # getattr targets, skill registries keyed by name)
            refs.add(node.value)
    return refs


def find_dead_code(
    root: Optional[str | Path] = None,
    *,
    subdir: Optional[str] = None,
    max_files: int = 400,
) -> str:
    """Find top-level defs that are never referenced anywhere in the repo.

    Definitions are collected from ``subdir`` (or the whole project);
    references are always collected from the WHOLE project (a function
    in gateway/ may be used only in main_v2.py). Returns a markdown
    report of candidates with caveats.
    """
    base = Path(root).expanduser() if root else Path.cwd()
    def_scope = base / subdir if subdir else base
    if not def_scope.exists():
        return f"[error] no such path: {def_scope}"

    # Pass 1: all definitions in the def scope.
    defs: dict[str, list[tuple[str, int, str]]] = {}  # name -> [(rel, line, kind)]
    for p in _iter_py_files(def_scope, max_files):
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        rel = p.relative_to(base).as_posix()
        for name, line, kind in _collect_defs(tree, rel):
            defs.setdefault(name, []).append((rel, line, kind))

    # Pass 2: all references across the WHOLE project.
    all_refs: set[str] = set()
    for p in _iter_py_files(base, max_files):
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        all_refs |= _collect_refs(tree)

    # A def is a dead candidate if its name never appears as a reference
    # anywhere AND it isn't whitelisted / a test / a dunder.
    candidates: list[tuple[str, str, int, str]] = []
    for name, sites in defs.items():
        if name in _DEAD_CODE_WHITELIST or name.startswith("__"):
            continue
        if name.startswith("test_"):
            continue  # pytest collects these by name
        if name in all_refs:
            continue
        for rel, line, kind in sites:
            candidates.append((name, rel, line, kind))

    candidates.sort(key=lambda c: (c[1], c[2]))
    header = (
        f"# Dead-code candidates — {def_scope.name}/\n"
        f"_{len(candidates)} top-level def(s) with no static reference "
        "anywhere in the repo._\n\n"
        "⚠️ CANDIDATES, not certainties. A static pass can't see dynamic "
        "use: getattr/string dispatch, skill/agent registries, decorators "
        "by name, entry points, reflection, or external callers. VERIFY "
        "(grep the name, check imports) before deleting anything.\n"
    )
    if not candidates:
        return header + "\n(nothing flagged — no obvious dead top-level defs)"
    lines = [header]
    for name, rel, line, kind in candidates:
        lines.append(f"- `{name}` ({kind}) — {rel}:{line}")
    return "\n".join(lines)


# ── cyclomatic complexity ────────────────────────────────────────────

_BRANCH_NODES = (
    ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler,
    ast.With, ast.AsyncWith, ast.Assert, ast.IfExp,
)


def _complexity(fn: ast.AST) -> int:
    """Cyclomatic complexity ≈ 1 + number of decision points."""
    score = 1
    for node in ast.walk(fn):
        if isinstance(node, _BRANCH_NODES):
            score += 1
        elif isinstance(node, ast.BoolOp):
            score += len(node.values) - 1  # each and/or adds a branch
        elif isinstance(node, (ast.comprehension,)):
            score += 1 + len(node.ifs)
        elif isinstance(node, getattr(ast, "match_case", ())):  # py3.10+
            score += 1
    return score


def _band(score: int) -> str:
    if score <= 5:
        return "Simple"
    if score <= 10:
        return "Moderate"
    if score <= 20:
        return "Complex"
    return "Very Complex"


def score_complexity(
    root: Optional[str | Path] = None,
    *,
    subdir: Optional[str] = None,
    top_n: int = 25,
    max_files: int = 400,
) -> str:
    """Rank functions by cyclomatic complexity (most complex first)."""
    base = Path(root).expanduser() if root else Path.cwd()
    scope = base / subdir if subdir else base
    if not scope.exists():
        return f"[error] no such path: {scope}"
    scored: list[tuple[int, str, int, str]] = []  # (score, rel, line, name)
    for p in _iter_py_files(scope, max_files):
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        rel = p.relative_to(base).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                scored.append((_complexity(node), rel, node.lineno, node.name))
    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[:top_n]
    header = (
        f"# Complexity ranking — {scope.name}/\n"
        f"_{len(scored)} functions scanned; top {len(top)} by cyclomatic "
        "complexity (higher = more branching = harder to test/maintain)._\n"
    )
    if not top:
        return header + "\n(no functions found)"
    lines = [header]
    for score, rel, line, name in top:
        lines.append(f"- {score:3d}  {_band(score):13s} `{name}`  {rel}:{line}")
    return "\n".join(lines)
