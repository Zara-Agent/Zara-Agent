"""
tool_engine.py — Self-Healing Agentic Tool Engine for Zara
===========================================================
Gives Zara the ability to design, validate, self-correct, test,
and permanently register new Telegram tools from plain-English descriptions.

Drop next to agent.py + telegram_tools.py and add to agent.py:

    from tool_engine import register_tool_engine
    register_tool_engine(client, TOOLS, ollama_url=OLLAMA_URL, model=MODEL)

This REPLACES the basic create_tool / call_custom_tool from telegram_tools.py
with a much smarter version.
"""

import ast
import asyncio
import inspect
import json
import os
import textwrap
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import aiohttp
from telethon import TelegramClient

# ─────────────────────────────────────────────────────────────────────────────
# Storage
# ─────────────────────────────────────────────────────────────────────────────

_TOOLS_FILE   = Path(os.path.expanduser("~")) / ".zara_custom_tools.json"
_UPLOADS_DIR  = Path(os.path.expanduser("~")) / "zara_uploads"
_DOWNLOADS_DIR = Path(os.path.expanduser("~")) / "zara_downloads"
_UPLOADS_DIR.mkdir(exist_ok=True)
_DOWNLOADS_DIR.mkdir(exist_ok=True)

_RUNTIME_TOOLS: Dict[str, Dict] = {}   # name → {fn, description, code, schema}
_TOOL_REGISTRY_REF: Dict = {}          # reference to agent.py's main TOOLS dict


def _load_stored() -> Dict:
    if _TOOLS_FILE.exists():
        try:
            return json.loads(_TOOLS_FILE.read_text())
        except Exception:
            pass
    return {}


def _persist_stored(tools: Dict):
    _TOOLS_FILE.write_text(json.dumps(tools, indent=2))


# ─────────────────────────────────────────────────────────────────────────────
# Sandbox globals available to every generated tool
# ─────────────────────────────────────────────────────────────────────────────

def _build_sandbox(client: TelegramClient, registry: Dict) -> Dict:
    """
    Everything a generated tool might need, pre-imported.
    Also injects thin call_tool() wrapper so tools can call sibling tools.
    """
    import re, math, hashlib, base64, urllib.parse, itertools, collections

    async def call_tool(name: str, **kwargs) -> Dict:
        """Call any other registered tool by name."""
        if name not in registry:
            return {"status": "error", "message": f"Unknown tool: {name}"}
        return await registry[name]["fn"](kwargs)

    def _ok(data=None, msg="ok"):
        return {"status": "ok", "message": msg, **({"data": data} if data is not None else {})}

    def _err(msg):
        return {"status": "error", "message": str(msg)}

    async def _resolve(target: str):
        try:
            if str(target).lstrip("-").isdigit():
                return await client.get_entity(int(target))
            return await client.get_entity(target)
        except Exception as e:
            raise ValueError(f"Cannot resolve '{target}': {e}")

    return {
        # Helpers
        "_ok": _ok, "_err": _err, "_resolve": _resolve,
        "call_tool": call_tool,
        # Standard library
        "asyncio": asyncio, "json": json, "os": os, "re": re,
        "math": math, "hashlib": hashlib, "base64": base64,
        "urllib": urllib, "itertools": itertools,
        "collections": collections,
        "datetime": datetime, "timezone": timezone,
        "time": time, "Path": Path, "textwrap": textwrap,
        # Telethon client (direct access for advanced use)
        "client": client,
        # Directories
        "_UPLOADS_DIR": _UPLOADS_DIR,
        "_DOWNLOADS_DIR": _DOWNLOADS_DIR,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Code validation
# ─────────────────────────────────────────────────────────────────────────────

class ValidationError(Exception):
    pass


def _validate_code(name: str, code: str) -> str:
    """
    Returns the full function source if valid.
    Raises ValidationError with a detailed message otherwise.
    """
    fn_name = f"_tool_{name}"
    full_src = f"async def {fn_name}(client, params):\n"
    for line in code.splitlines():
        full_src += f"    {line}\n"
    if not code.strip():
        full_src += "    pass\n"

    # 1. Syntax check
    try:
        tree = ast.parse(full_src)
    except SyntaxError as e:
        raise ValidationError(f"SyntaxError on line {e.lineno}: {e.msg}\n  → {e.text}")

    # 2. Must be async
    fn_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.AsyncFunctionDef)]
    if not fn_nodes:
        raise ValidationError("Generated function must be 'async def'")

    # 3. Must have a return statement somewhere
    has_return = any(isinstance(n, ast.Return) for n in ast.walk(tree))
    if not has_return:
        raise ValidationError("Function must contain at least one 'return' statement")

    # 4. STRICT AST FIREWALL — a generated skill runs on a box holding Owner's
    # credentials, so this is deterministic (can't be talked around like the old
    # string match). Allowed: pure compute, json/math/re/hashlib/base64, urllib
    # fetch, Path() construction + reads of given paths, os.path joins. Blocked:
    # imports, eval/exec/compile/open, shell/process, env + secret access, file
    # writes/deletes, and dunder escapes (__class__/__globals__/__builtins__).
    _firewall_check(tree)
    return full_src, fn_name


# attribute names blocked anywhere they appear (so it doesn't matter how the
# object is reached): shell, process, env/secrets, file mutation, file reads.
_FW_ATTRS = {
    "system", "popen", "spawn", "spawnl", "spawnv", "fork", "forkpty",
    "environ", "putenv", "getenv", "unsetenv",
    "remove", "unlink", "rmdir", "removedirs", "rmtree", "rename", "renames",
    "replace", "chmod", "chown", "mkdir", "makedirs", "symlink", "link",
    "write_text", "write_bytes", "writelines", "truncate",
    "read_text", "read_bytes",   # block local reads → no secret-file exfil
    "kill", "killpg", "abort",
}
# bare names blocked (dangerous modules; also belt-and-suspenders w/ no-imports)
_FW_NAMES = {
    "subprocess", "sys", "shutil", "socket", "ctypes", "multiprocessing",
    "threading", "signal", "pty", "importlib", "pickle", "marshal", "builtins",
    "globals", "locals", "vars",
}
# called builtins blocked
_FW_CALLS = {
    "eval", "exec", "compile", "open", "input", "breakpoint", "__import__",
    "getattr", "setattr", "delattr", "memoryview", "globals", "locals", "vars",
    "help", "exit", "quit", "getenv",
}


def _firewall_check(tree) -> None:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValidationError("imports are not allowed in a skill — use the "
                                  "pre-provided helpers (json, math, re, urllib, Path…)")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr in _FW_ATTRS:
                raise ValidationError(f"firewall: attribute '{node.attr}' is not allowed")
        if isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id in _FW_NAMES:
                raise ValidationError(f"firewall: name '{node.id}' is not allowed")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in _FW_CALLS:
                raise ValidationError(f"firewall: call to '{node.func.id}' is not allowed")


def _compile_tool(name: str, code: str, sandbox: Dict):
    """Compile + exec a tool function into the sandbox. Returns the callable."""
    full_src, fn_name = _validate_code(name, code)
    globs = dict(sandbox)
    exec(compile(full_src, f"<tool:{name}>", "exec"), globs)
    return globs[fn_name]


# ─────────────────────────────────────────────────────────────────────────────
# Ollama code generation
# ─────────────────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
You are ZaraToolsmith — an expert Python developer writing async tools for a Telegram user-account agent.

RULES (non-negotiable):
1. Write ONLY the function BODY. No 'def' line. No imports. No markdown fences.
2. The function signature is: async def _tool_NAME(client, params) -> dict
   Write a CORRECTLY-INDENTED Python body: top-level statements at column 0, and
   indent the inside of EVERY block (try/except/if/for/while/with) by 4 MORE
   spaces — exactly like normal Python. The body is placed inside the function
   automatically. Mis-indented code (e.g. a flat try-block) is the #1 failure —
   double-check your indentation before finishing.
3. Use ONLY these pre-imported names — do NOT import anything:
   - _ok(data=None, msg="ok")  → success dict
   - _err(msg)                 → error dict
   - _resolve(target)          → async, resolves username/id to Telethon entity
   - call_tool(name, **kwargs) → async, calls any other registered tool by name
   - client                    → TelegramClient (direct Telethon access)
   - asyncio, json, os, re, math, hashlib, base64, datetime, timezone, time, Path
   - _UPLOADS_DIR, _DOWNLOADS_DIR (Path objects)
4. Always wrap everything in try/except and return _err(str(e)) on failure.
5. Always return a dict from _ok() or _err(). Never return None.
6. params is a plain dict — use params.get("key", default) safely.
7. Prefer calling call_tool("send_message", target=..., text=...) over raw client calls when a tool exists.

EXAMPLE (a tool that sends a daily reminder):
```
try:
    target = params.get("target", "me")
    text   = params.get("text", "Don't forget!")
    result = await call_tool("send_message", target=target, text=f"⏰ Reminder: {{text}}")
    return _ok(result, "Reminder sent")
except Exception as e:
    return _err(e)
```

AVAILABLE TOOLS (call via call_tool):
{tool_list}

Now write the body for the tool described below. Return ONLY the Python body, nothing else.
"""

_FIX_PROMPT = """\
The tool '{name}' failed with this error:

ERROR:
{error}

ORIGINAL CODE:
{code}

Fix the code. Return ONLY the corrected Python body (no def line, no imports, no markdown).
The same rules apply: use only pre-imported names, wrap in try/except, return _ok()/_err().
"""


async def _ollama_generate(
    ollama_url: str,
    model: str,
    prompt: str,
    system: str = "",
    temperature: float = 0.2,
) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "system": system,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": 1024},
    }
    async with aiohttp.ClientSession() as session:
        async with session.post(
            f"{ollama_url}/api/generate",
            json=payload,
            timeout=aiohttp.ClientTimeout(total=120),
        ) as resp:
            data = await resp.json()
            return data.get("response", "").strip()


def _clean_generated_code(raw: str) -> str:
    """Strip markdown fences and any wrapping `def` line.

    IMPORTANT: only dedent the body by one level when the model actually
    wrapped it in a `def`/`async def`. The old version stripped 4 spaces off
    EVERY indented line unconditionally, which flattened correctly-indented
    body-only output (the common case) into a broken flat `try:` block — the
    real cause of the 'expected an indented block' failures.
    """
    raw = raw.replace("```python", "").replace("```", "").strip()
    lines = raw.splitlines()
    has_def = any(l.strip().startswith(("async def ", "def ")) for l in lines)
    out = []
    for line in lines:
        s = line.strip()
        if s.startswith("async def ") or s.startswith("def "):
            continue  # drop the wrapper signature
        if has_def and line.startswith("    "):
            out.append(line[4:])   # dedent the body that was nested under def
        else:
            out.append(line)       # body-only: keep its indentation intact
    return "\n".join(out).strip()


def _tool_list_summary(registry: Dict) -> str:
    lines = []
    for name, meta in sorted(registry.items()):
        desc = (meta.get("description") or "").splitlines()[0][:80]
        lines.append(f"  - {name}: {desc}")
    return "\n".join(lines) if lines else "  (none yet)"


# ─────────────────────────────────────────────────────────────────────────────
# Self-healing generation loop
# ─────────────────────────────────────────────────────────────────────────────

async def _generate_and_heal(
    name: str,
    description: str,
    schema_hint: str,
    ollama_url: str,
    model: str,
    sandbox: Dict,
    registry: Dict,
    max_retries: int = 3,
) -> tuple:
    """
    Generate code via Ollama, validate, self-correct up to max_retries.
    Returns (compiled_fn, final_code) or raises RuntimeError.
    """
    system = _SYSTEM_PROMPT.format(tool_list=_tool_list_summary(registry))

    user_prompt = (
        f"Tool name: {name}\n"
        f"Description: {description}\n"
        f"Params schema hint: {schema_hint or 'infer from description'}\n\n"
        "Write the Python body:"
    )

    last_error = None
    code = None

    for attempt in range(1, max_retries + 1):
        if attempt == 1:
            raw = await _ollama_generate(ollama_url, model, user_prompt, system=system,
                                         temperature=0.2)  # deterministic code
        else:
            fix_prompt = _FIX_PROMPT.format(name=name, error=last_error, code=code)
            raw = await _ollama_generate(
                ollama_url, model, fix_prompt, system=system, temperature=0.4
            )

        code = _clean_generated_code(raw)

        try:
            fn = _compile_tool(name, code, sandbox)
            return fn, code
        except ValidationError as e:
            last_error = str(e)
        except Exception as e:
            last_error = f"{type(e).__name__}: {e}"

    raise RuntimeError(
        f"Failed after {max_retries} attempts. Last error:\n{last_error}\n\nLast code:\n{code}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Tool runner / registrar
# ─────────────────────────────────────────────────────────────────────────────

def _register_in_registry(name: str, fn, description: str, code: str, client: TelegramClient, registry: Dict):
    """Bind client into fn and register in the live registry."""
    async def _bound(params):
        return await fn(client, params)

    registry[name] = {"fn": _bound, "description": description}
    _RUNTIME_TOOLS[name] = {"fn": fn, "description": description, "code": code}


# ─────────────────────────────────────────────────────────────────────────────
# The engine tools themselves
# ─────────────────────────────────────────────────────────────────────────────

async def engine_design_tool(client, params, ollama_url, model, sandbox, registry):
    """
    Design, generate, validate and register a new tool from a plain-English description.

    params:
      name        (str)  — snake_case tool name
      description (str)  — what it should do, in plain English
      schema_hint (str)  — optional: list the params it should accept
      persist     (bool) — save to disk (default True)
      max_retries (int)  — self-healing attempts (default 3)

    Returns the registered tool name and the generated code on success.
    """
    try:
        name = params.get("name", "").strip()
        if not name or not name.replace("_", "").isalnum():
            return {"status": "error", "message": "Provide a valid snake_case tool name"}

        description  = params.get("description", "")
        schema_hint  = params.get("schema_hint", "")
        max_retries  = int(params.get("max_retries", 3))
        persist      = params.get("persist", True)

        if not description:
            return {"status": "error", "message": "'description' is required"}

        fn, code = await _generate_and_heal(
            name, description, schema_hint,
            ollama_url, model, sandbox, registry,
            max_retries=max_retries,
        )

        _register_in_registry(name, fn, description, code, client, registry)

        if persist:
            stored = _load_stored()
            stored[name] = {"description": description, "code": code}
            _persist_stored(stored)

        return {
            "status": "ok",
            "message": f"Tool '{name}' created and registered ✅",
            "data": {"name": name, "code": code},
        }

    except Exception as e:
        return {"status": "error", "message": str(e)}


async def engine_test_tool(client, params, sandbox, registry):
    """
    Run a registered tool with test params and return raw output.
    Safe — errors are caught and returned, not raised.

    params:
      name       (str)  — tool to test
      test_params (dict) — params to pass in
    """
    name = params.get("name", "")
    test_params = params.get("test_params", {})

    if name not in registry and name not in _RUNTIME_TOOLS:
        return {"status": "error", "message": f"Tool '{name}' not found"}

    try:
        if name in registry:
            result = await registry[name]["fn"](test_params)
        else:
            result = await _RUNTIME_TOOLS[name]["fn"](client, test_params)
        return {"status": "ok", "data": result}
    except Exception as e:
        return {
            "status": "error",
            "message": str(e),
            "traceback": traceback.format_exc(),
        }


async def engine_show_tool_code(client, params, registry):
    """
    Return the source code of a custom tool.
    params: name (str)
    """
    name = params.get("name", "")
    if name in _RUNTIME_TOOLS:
        return {"status": "ok", "data": {"name": name, "code": _RUNTIME_TOOLS[name]["code"]}}
    stored = _load_stored()
    if name in stored:
        return {"status": "ok", "data": {"name": name, "code": stored[name]["code"]}}
    return {"status": "error", "message": f"No custom tool named '{name}'"}


async def engine_fix_tool(client, params, ollama_url, model, sandbox, registry):
    """
    Re-generate a custom tool that isn't working correctly.
    Describe what's wrong and optionally provide new instructions.

    params:
      name           (str) — tool to fix
      problem        (str) — describe what's wrong
      new_description (str) — optional: updated description / goal
      persist        (bool) — overwrite saved version (default True)
    """
    name = params.get("name", "")
    if name not in _RUNTIME_TOOLS:
        return {"status": "error", "message": f"No live custom tool named '{name}'"}

    old_code = _RUNTIME_TOOLS[name]["code"]
    problem  = params.get("problem", "It doesn't work correctly")
    new_desc = params.get("new_description") or _RUNTIME_TOOLS[name]["description"]

    fix_prompt = (
        f"Tool name: {name}\n"
        f"Description: {new_desc}\n"
        f"Problem reported: {problem}\n\n"
        f"CURRENT (BROKEN) CODE:\n{old_code}\n\n"
        "Rewrite the body to fix the problem. Return ONLY the Python body:"
    )
    system = _SYSTEM_PROMPT.format(tool_list=_tool_list_summary(registry))

    last_error = None
    code = old_code

    for attempt in range(1, int(params.get("max_retries", 3)) + 1):
        if attempt == 1:
            raw = await _ollama_generate(ollama_url, model, fix_prompt, system=system, temperature=0.3)
        else:
            raw = await _ollama_generate(
                ollama_url, model,
                _FIX_PROMPT.format(name=name, error=last_error, code=code),
                system=system, temperature=0.5,
            )
        code = _clean_generated_code(raw)
        try:
            fn = _compile_tool(name, code, sandbox)
            _register_in_registry(name, fn, new_desc, code, client, registry)
            if params.get("persist", True):
                stored = _load_stored()
                stored[name] = {"description": new_desc, "code": code}
                _persist_stored(stored)
            return {
                "status": "ok",
                "message": f"Tool '{name}' fixed and re-registered ✅",
                "data": {"name": name, "code": code},
            }
        except (ValidationError, Exception) as e:
            last_error = str(e)

    return {
        "status": "error",
        "message": f"Could not fix '{name}' after {params.get('max_retries', 3)} attempts",
        "last_error": last_error,
        "last_code": code,
    }


async def engine_register_raw_tool(client, params, sandbox, registry):
    """
    Register a tool from hand-written code (skip LLM generation).
    Useful when you already know the exact code.

    params:
      name        (str)
      description (str)
      code        (str) — function body only, no def line
      persist     (bool, default True)
    """
    try:
        name        = params["name"].strip()
        description = params.get("description", "Custom tool")
        code        = params["code"]

        fn = _compile_tool(name, code, sandbox)
        _register_in_registry(name, fn, description, code, client, registry)

        if params.get("persist", True):
            stored = _load_stored()
            stored[name] = {"description": description, "code": code}
            _persist_stored(stored)

        return {"status": "ok", "message": f"Tool '{name}' registered", "data": {"name": name}}
    except ValidationError as e:
        return {"status": "error", "message": f"Validation failed: {e}"}
    except Exception as e:
        return {"status": "error", "message": str(e)}


async def engine_delete_tool(client, params, registry):
    """
    Delete a custom tool permanently.
    params: name (str)
    """
    name = params.get("name", "")
    removed = False
    if name in _RUNTIME_TOOLS:
        del _RUNTIME_TOOLS[name]
        removed = True
    if name in registry:
        del registry[name]
    stored = _load_stored()
    if name in stored:
        del stored[name]
        _persist_stored(stored)
        removed = True
    if removed:
        return {"status": "ok", "message": f"Tool '{name}' deleted"}
    return {"status": "error", "message": f"Tool '{name}' not found"}


async def engine_list_tools(client, params, registry):
    """
    List all tools: built-in and custom.
    params: filter? ('all'|'custom'|'builtin')
    """
    filt    = params.get("filter", "all")
    custom  = list(_RUNTIME_TOOLS.keys())
    builtin = [k for k in registry if k not in custom]

    result = {}
    if filt in ("all", "builtin"):
        result["builtin"] = [
            {"name": k, "description": (registry[k].get("description") or "").splitlines()[0][:100]}
            for k in sorted(builtin)
        ]
    if filt in ("all", "custom"):
        result["custom"] = [
            {"name": k, "description": (_RUNTIME_TOOLS[k].get("description") or "").splitlines()[0][:100]}
            for k in sorted(custom)
        ]
    result["total_builtin"] = len(builtin)
    result["total_custom"]  = len(custom)
    return {"status": "ok", "data": result}


async def engine_describe_tool(client, params, registry):
    """
    Get full description + code (if custom) for a specific tool.
    params: name (str)
    """
    name = params.get("name", "")
    if name not in registry:
        return {"status": "error", "message": f"Tool '{name}' not found"}
    desc = registry[name].get("description", "No description")
    code = _RUNTIME_TOOLS[name]["code"] if name in _RUNTIME_TOOLS else None
    return {"status": "ok", "data": {"name": name, "description": desc, "code": code}}


async def engine_batch_design_tools(client, params, ollama_url, model, sandbox, registry):
    """
    Design and register multiple tools in one call.

    params:
      tools (list of dicts, each with: name, description, schema_hint?)
      persist (bool, default True)

    Returns a summary of successes and failures.
    """
    results = []
    for spec in params.get("tools", []):
        r = await engine_design_tool(
            client,
            {
                "name": spec.get("name"),
                "description": spec.get("description"),
                "schema_hint": spec.get("schema_hint", ""),
                "persist": params.get("persist", True),
            },
            ollama_url, model, sandbox, registry,
        )
        results.append({"name": spec.get("name"), "result": r})
    ok_count  = sum(1 for r in results if r["result"].get("status") == "ok")
    err_count = len(results) - ok_count
    return {
        "status": "ok",
        "message": f"{ok_count} created, {err_count} failed",
        "data": results,
    }


async def engine_export_tools(client, params, registry):
    """
    Export all custom tools to a .py file (for backup / sharing).
    params: output_path? (str, default ~/zara_exports/tools_export.py)
    """
    output = Path(params.get("output_path", str(Path.home() / "zara_exports" / "tools_export.py")))
    output.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Zara Custom Tools Export",
        f"# Generated: {datetime.now().isoformat()}",
        "# Re-register with: engine_register_raw_tool for each entry\n",
        "TOOLS = [",
    ]
    for name, meta in _RUNTIME_TOOLS.items():
        entry = json.dumps({
            "name": name,
            "description": meta["description"],
            "code": meta["code"],
        }, indent=4)
        lines.append(f"    {entry},")
    lines.append("]")

    output.write_text("\n".join(lines))
    return {"status": "ok", "message": f"Exported {len(_RUNTIME_TOOLS)} tools", "data": {"path": str(output)}}


# ─────────────────────────────────────────────────────────────────────────────
# Bootstrap: restore persisted tools on startup
# ─────────────────────────────────────────────────────────────────────────────

def _restore_tools(client: TelegramClient, sandbox: Dict, registry: Dict):
    stored = _load_stored()
    ok = 0
    fail = 0
    for name, meta in stored.items():
        try:
            fn = _compile_tool(name, meta["code"], sandbox)
            _register_in_registry(name, fn, meta["description"], meta["code"], client, registry)
            ok += 1
        except Exception as e:
            fail += 1
            print(f"[tool_engine] ⚠️  Could not restore '{name}': {e}")
    if stored:
        print(f"[tool_engine] Restored {ok}/{ok+fail} custom tools from disk")


# ─────────────────────────────────────────────────────────────────────────────
# Public entry point
# ─────────────────────────────────────────────────────────────────────────────

def register_tool_engine(
    client: TelegramClient,
    registry: Dict,
    ollama_url: str,
    model: str,
):
    """
    Wire the tool engine into agent.py's registry.

    Call AFTER register_telegram_tools() so the engine can see all base tools.

    Usage:
        register_tool_engine(client, TOOLS, ollama_url=OLLAMA_URL, model=MODEL)
    """
    global _TOOL_REGISTRY_REF
    _TOOL_REGISTRY_REF = registry

    sandbox = _build_sandbox(client, registry)

    # Restore persisted custom tools first
    _restore_tools(client, sandbox, registry)

    # ── helper to bind all closures ──────────────────────────────────────────
    def _bind(coro_fn):
        """Wrap an engine coroutine so it fits the registry fn(params)->dict API."""
        async def _wrapper(params):
            return await coro_fn(params)
        return _wrapper

    # ── register engine tools ────────────────────────────────────────────────

    # Remove old basic versions if telegram_tools registered them
    for old in ("create_tool", "call_custom_tool", "list_tools", "delete_tool"):
        registry.pop(old, None)

    registry["design_tool"] = {
        "fn": lambda params: engine_design_tool(client, params, ollama_url, model, sandbox, registry),
        "description": (
            "design_tool: Generate, validate and register a new tool from a plain-English description.\n"
            "params: name (str), description (str), schema_hint? (str), persist? (bool), max_retries? (int)"
        ),
    }

    registry["batch_design_tools"] = {
        "fn": lambda params: engine_batch_design_tools(client, params, ollama_url, model, sandbox, registry),
        "description": (
            "batch_design_tools: Design and register multiple tools at once.\n"
            "params: tools (list of {name, description, schema_hint?}), persist? (bool)"
        ),
    }

    registry["fix_tool"] = {
        "fn": lambda params: engine_fix_tool(client, params, ollama_url, model, sandbox, registry),
        "description": (
            "fix_tool: Re-generate a broken custom tool with self-healing.\n"
            "params: name (str), problem (str), new_description? (str), persist? (bool)"
        ),
    }

    registry["register_raw_tool"] = {
        "fn": lambda params: engine_register_raw_tool(client, params, sandbox, registry),
        "description": (
            "register_raw_tool: Register a tool from hand-written Python body code (no LLM).\n"
            "params: name (str), description (str), code (str), persist? (bool)"
        ),
    }

    registry["test_tool"] = {
        "fn": lambda params: engine_test_tool(client, params, sandbox, registry),
        "description": (
            "test_tool: Run any tool with test params and see raw output.\n"
            "params: name (str), test_params (dict)"
        ),
    }

    registry["show_tool_code"] = {
        "fn": lambda params: engine_show_tool_code(client, params, registry),
        "description": "show_tool_code: Return the source code of a custom tool. params: name (str)",
    }

    registry["list_tools"] = {
        "fn": lambda params: engine_list_tools(client, params, registry),
        "description": (
            "list_tools: List all registered tools.\n"
            "params: filter? ('all'|'custom'|'builtin')"
        ),
    }

    registry["describe_tool"] = {
        "fn": lambda params: engine_describe_tool(client, params, registry),
        "description": "describe_tool: Get description + code for any tool. params: name (str)",
    }

    registry["delete_tool"] = {
        "fn": lambda params: engine_delete_tool(client, params, registry),
        "description": "delete_tool: Permanently delete a custom tool. params: name (str)",
    }

    registry["export_tools"] = {
        "fn": lambda params: engine_export_tools(client, params, registry),
        "description": (
            "export_tools: Export all custom tools to a .py backup file.\n"
            "params: output_path? (str)"
        ),
    }

    n_engine = 10
    n_custom = len(_RUNTIME_TOOLS)
    print(f"[tool_engine] ✅ Engine ready — {n_engine} engine tools + {n_custom} restored custom tools")
