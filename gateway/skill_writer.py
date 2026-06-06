"""
skill_writer.py — turn user-supplied (or model-supplied) code into a
live Skill in the gateway registry.

The pattern is OpenClaw-style:
  skills/<skill_name>/
    SKILL.md      — markdown describing the skill (name, desc, usage)
    tools.py      — the actual Python function (sync or async)

When you `create_skill(...)`:
  1. Write the two files to a designated skills directory
  2. Syntax-check tools.py with ast.parse
  3. Import the module and find the function with the same name as the
     skill (the convention: function name = skill name)
  4. Detect the signature — if it takes a `ctx` kwarg, pass CallContext
  5. Register it on the gateway registry
  6. Write an entry to the mutation log

Rollback: if step 2-4 fail, the files are deleted.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import logging
import re
import shutil
import sys
import tempfile
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from core.security import validate_evolved_code


logger = logging.getLogger(__name__)


@dataclass
class SkillSpec:
    """The inputs to create_skill."""
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema dict
    tools_py: str               # the Python source for tools.py
    skill_md: str = ""          # optional markdown; auto-generated if empty
    required: list[str] | None = None
    category: str = "evolved"
    always_on: bool = False
    tags: list[str] | None = None


def _validate_name(name: str) -> str | None:
    """Skill names must be valid Python identifiers and filename-safe."""
    if not name:
        return "name is empty"
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        return f"name must be lowercase snake_case, got {name!r}"
    if name in ("skill", "tools", "_skill", "_tools"):
        return f"reserved name: {name!r}"
    return None


def _find_function(source: str) -> tuple[str | None, ast.FunctionDef | None]:
    """Return (function_name, FunctionDef) for the first top-level function
    defined in `source`.  Errors if zero or more than one function is found."""
    tree = ast.parse(source)
    fns = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if not fns:
        return None, None
    if len(fns) > 1:
        raise ValueError(f"tools.py must define exactly one function, found {len(fns)}")
    fn = fns[0]
    return fn.name, fn


def _function_takes_ctx(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Detect if the function takes a `ctx` keyword argument (with default
    None or no default — we always pass it)."""
    args = fn.args
    for arg in (*args.args, *args.kwonlyargs):
        if arg.arg == "ctx":
            return True
    return False


def _auto_skill_md(spec: SkillSpec, fn_signature: str) -> str:
    """Generate a basic SKILL.md if the caller didn't provide one."""
    required = spec.required or spec.parameters.get("required", [])
    props = spec.parameters.get("properties", {})
    lines = [
        f"# {spec.name}",
        "",
        spec.description.strip(),
        "",
        "## Parameters",
        "",
    ]
    for name, schema in props.items():
        t = schema.get("type", schema.get("anyOf", "?"))
        req = "required" if name in required else "optional"
        lines.append(f"- `{name}` ({t}, {req})")
    if not props:
        lines.append("- (no parameters)")
    lines += [
        "",
        "## Source",
        "",
        "```python",
        spec.tools_py.rstrip(),
        "```",
    ]
    return "\n".join(lines) + "\n"


def create_skill(
    spec: SkillSpec,
    *,
    skills_dir: Path,
    mutation_log: Any = None,
    registry: Any = None,
    actor: str = "agent",
) -> tuple[bool, str]:
    """Create a new skill on disk and register it on the gateway.

    Returns (ok, message).  On success, `message` is the description of
    the registered skill.  On failure, `message` is the error.
    """
    # 1. Validate name
    name_err = _validate_name(spec.name)
    if name_err:
        return False, f"invalid name: {name_err}"

    # 2. Security screen + syntax validation
    if not validate_evolved_code(spec.tools_py):
        return False, "code blocked by security policy (forbidden patterns or missing result variable)"
    try:
        fn_name, fn_node = _find_function(spec.tools_py)
    except SyntaxError as e:
        return False, f"syntax error in tools.py: {e}"
    if fn_name is None:
        return False, "tools.py defines no top-level function"
    if fn_name != spec.name:
        return False, f"function name {fn_name!r} must match skill name {spec.name!r}"
    takes_ctx = _function_takes_ctx(fn_node)
    if not takes_ctx:
        # Allow: agent might want a simple skill with no ctx
        pass

    # 3. Lay out the directory
    skill_path = skills_dir / spec.name
    if skill_path.exists():
        return False, f"skill directory already exists: {skill_path}"
    skill_path.mkdir(parents=True, exist_ok=False)
    tools_path = skill_path / "tools.py"
    md_path = skill_path / "SKILL.md"

    # 4. Write tools.py and SKILL.md
    try:
        tools_path.write_text(spec.tools_py, encoding="utf-8")
        md = spec.skill_md or _auto_skill_md(spec, ast.unparse(fn_node))
        md_path.write_text(md, encoding="utf-8")
    except Exception as e:
        shutil.rmtree(skill_path, ignore_errors=True)
        return False, f"write failed: {e}"

    # 5. Try to import the module
    try:
        module_name = f"_evolved_skill_{spec.name}"
        spec_obj = importlib.util.spec_from_file_location(
            module_name, str(tools_path),
        )
        if spec_obj is None or spec_obj.loader is None:
            shutil.rmtree(skill_path, ignore_errors=True)
            return False, f"could not load module from {tools_path}"
        module = importlib.util.module_from_spec(spec_obj)
        sys.modules[module_name] = module
        spec_obj.loader.exec_module(module)
    except Exception:
        shutil.rmtree(skill_path, ignore_errors=True)
        return False, f"import failed:\n{traceback.format_exc()}"

    # 6. Pull the function
    fn: Callable = getattr(module, spec.name, None)
    if fn is None:
        shutil.rmtree(skill_path, ignore_errors=True)
        return False, f"imported module has no function {spec.name!r}"

    # 7. Register on the registry (caller-provided)
    if registry is not None:
        try:
            from gateway.skill import Skill  # local import to avoid hard dep
            skill_obj = Skill(
                name=spec.name,
                description=spec.description,
                parameters=spec.parameters,
                fn=fn,
                required=spec.required or spec.parameters.get("required", []),
                category=spec.category,
                source=str(tools_path),
                always_on=spec.always_on,
                tags=spec.tags or [],
            )
            registry.add(skill_obj)
        except Exception as e:
            shutil.rmtree(skill_path, ignore_errors=True)
            return False, f"registry add failed: {e}"

    # 8. Mutation log
    if mutation_log is not None:
        try:
            mutation_log.append({
                "ts": _now(),
                "actor": actor,
                "kind": "create_skill",
                "name": spec.name,
                "path": str(skill_path),
                "summary": spec.description[:80],
            })
        except Exception:
            logger.exception("mutation log write failed (non-fatal)")

    return True, f"created skill {spec.name!r} at {skill_path}"


def _now() -> float:
    import time
    return time.time()


# ── rollback helper ────────────────────────────────────────────────────────

def remove_skill(
    name: str,
    *,
    skills_dir: Path,
    registry: Any = None,
    mutation_log: Any = None,
    actor: str = "agent",
) -> tuple[bool, str]:
    """Remove an evolved skill.  Reverses create_skill."""
    path = skills_dir / name
    if not path.exists():
        return False, f"no such skill directory: {path}"
    try:
        shutil.rmtree(path)
    except Exception as e:
        return False, f"rmtree failed: {e}"
    if registry is not None:
        try:
            registry.remove(name)
        except Exception:
            pass
    if mutation_log is not None:
        try:
            mutation_log.append({
                "ts": _now(),
                "actor": actor,
                "kind": "remove_skill",
                "name": name,
                "path": str(path),
            })
        except Exception:
            pass
    return True, f"removed skill {name!r}"
