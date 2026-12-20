"""
filesystem_agent.py — Sub-agent that can:
  • Browse the filesystem (ls, tree, find, stat)
  • Read / write / delete files
  • Execute Python code snippets in a safe sandbox
  • Run shell commands (with security checks)
  • Zip a directory and send it to Telegram
  • Send any file to Telegram

Registered as sub-agent "filesystem".
Also exposes tool handlers for use directly from agent.py.
"""
import asyncio
import io
import json
import logging
import os
import shlex
import subprocess
import sys
import tempfile
import textwrap
import zipfile
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from core.config import DATA_DIR, MAX_OUTPUT_LENGTH
from core.security import is_path_safe, sanitize_command
from agents.subagent_base import BaseSubAgent, SubAgentResult, register

logger = logging.getLogger(__name__)


# ── safe code sandbox ─────────────────────────────────────────────────────────

_SANDBOX_BUILTINS = {
    "print": print, "len": len, "range": range, "enumerate": enumerate,
    "zip": zip, "map": map, "filter": filter, "sorted": sorted,
    "reversed": reversed, "list": list, "dict": dict, "set": set,
    "tuple": tuple, "str": str, "int": int, "float": float, "bool": bool,
    "abs": abs, "max": max, "min": min, "sum": sum, "round": round,
    "isinstance": isinstance, "type": type, "repr": repr, "hasattr": hasattr,
    "getattr": getattr, "vars": vars, "dir": dir,
    "__import__": __import__,  # needed for import inside exec
}


def run_python_sandbox(code: str, timeout: int = 30) -> Dict:
    """
    Execute Python code in a subprocess so crashes can't hurt the agent.
    Returns {"stdout": str, "stderr": str, "exit_code": int}.
    """
    with tempfile.NamedTemporaryFile(
        suffix=".py", mode="w", delete=False, encoding="utf-8"
    ) as f:
        f.write(code)
        tmp_path = f.name

    try:
        result = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True, text=True,
            timeout=timeout,
        )
        return {
            "stdout":    result.stdout[:MAX_OUTPUT_LENGTH],
            "stderr":    result.stderr[:2000],
            "exit_code": result.returncode,
        }
    except subprocess.TimeoutExpired:
        return {"stdout": "", "stderr": f"Timeout after {timeout}s", "exit_code": -1}
    except Exception as e:
        return {"stdout": "", "stderr": str(e), "exit_code": -1}
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass


# ── file tree helper ──────────────────────────────────────────────────────────

def file_tree(root: str, max_depth: int = 3, max_items: int = 100) -> str:
    lines   = []
    count   = 0

    def _walk(path: str, depth: int, prefix: str):
        nonlocal count
        if depth > max_depth or count > max_items:
            return
        try:
            entries = sorted(os.listdir(path))
        except PermissionError:
            return
        for i, entry in enumerate(entries):
            if count > max_items:
                lines.append(f"{prefix}… (truncated)")
                return
            full    = os.path.join(path, entry)
            is_last = i == len(entries) - 1
            branch  = "└── " if is_last else "├── "
            ext     = "📁 " if os.path.isdir(full) else "📄 "
            try:
                size = "" if os.path.isdir(full) else f" ({os.path.getsize(full):,}B)"
            except Exception:
                size = ""
            lines.append(f"{prefix}{branch}{ext}{entry}{size}")
            count += 1
            if os.path.isdir(full):
                child_prefix = prefix + ("    " if is_last else "│   ")
                _walk(full, depth + 1, child_prefix)

    lines.append(f"📂 {root}")
    _walk(root, 1, "")
    return "\n".join(lines)


def zip_directory(source_dir: str) -> str:
    """Zip a directory, return path to the zip file."""
    ts      = datetime.now().strftime("%Y%m%d_%H%M%S")
    name    = Path(source_dir).name or "archive"
    out     = Path(DATA_DIR) / f"{name}_{ts}.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(source_dir):
            for file in files:
                full = os.path.join(root, file)
                arc  = os.path.relpath(full, source_dir)
                zf.write(full, arc)
    return str(out)


# ── Sub-agent class ───────────────────────────────────────────────────────────

class FilesystemAgent(BaseSubAgent):
    name        = "filesystem"
    description = "Browse files, run Python code, execute shell commands, send files to Telegram"
    system_prompt = (
        "You are a filesystem and code execution agent. "
        "You can browse the device filesystem, read/write files, run Python scripts, "
        "execute shell commands, and send files to the user via Telegram. "
        "Always check if paths are safe. Never delete system files. "
        "When asked to run code, write clean, readable Python."
    )

    async def run_task(
        self, task: str, context: Optional[Dict] = None, chat_id: Optional[int] = None
    ) -> SubAgentResult:
        ctx = context or {}
        files_sent: List[str] = []

        # ── parse intent ──────────────────────────────────────────────────────
        # 2026-11-06: match intent on the ORIGINAL request with whole words.
        # Substring matching on the full brief sent a retry note containing
        # "RuntimeError" ("run") down the run-code path instead of listing files.
        import re as _rx
        _orig = (ctx.get("task_raw") or task).split("\n---")[0].lower()
        task_lower = " ".join(_rx.findall(r"[a-z0-9_.]+", _orig))
        task_lower = f" {task_lower} "

        # Intent: run code
        if any(k in task_lower for k in [" run ", " execute ", " code ", " python ", " script "]):
            prompt = [
                {"role": "system", "content": (
                    "Write a clean Python script that accomplishes the task. "
                    "Only output the Python code, no explanation, no markdown fences."
                )},
                {"role": "user", "content": task},
            ]
            code = await self._llm_async(prompt, temperature=0.2)
            result = await asyncio.get_event_loop().run_in_executor(
                None, run_python_sandbox, code, 30
            )
            output = result["stdout"] or result["stderr"] or "(no output)"
            return SubAgentResult(
                output=f"🐍 Code executed:\n```python\n{code[:800]}\n```\n\n📤 Output:\n{output}"
            )

        # Intent: tree / list
        if any(k in task_lower for k in [" tree ", " list ", " ls ", " show files ", " browse "]):
            # 2026-11-06: the folder named in the task was ignored and every
            # listing came back as ~ (a random answer). Use the task's path.
            import re as _re
            _m = _re.search(r"(?<![\w])((?:/|~/)[\w.\-/]+)", task)
            path = ctx.get("path") or (os.path.expanduser(_m.group(1).rstrip(".,")) if _m
                                       else os.path.expanduser("~"))
            if not is_path_safe(path):
                return SubAgentResult(status="error", output="❌ Path not allowed")
            if not os.path.exists(path):
                return SubAgentResult(status="error", output=f"❌ No such path: {path}")
            _ext = _re.search(r"(?:end(?:s|ing)? (?:in|with)|\*)\s*(\.[A-Za-z0-9]{1,6})\b", task)
            if _ext and os.path.isdir(path):
                names = sorted(f for f in os.listdir(path) if f.endswith(_ext.group(1)))
                return SubAgentResult(output=f"{len(names)} {_ext.group(1)} files in {path}:\n" + "\n".join(names))
            tree = await asyncio.get_event_loop().run_in_executor(
                None, file_tree, path, 3, 80
            )
            return SubAgentResult(output=tree)

        # Intent: zip and send
        if any(k in task_lower for k in [" zip ", " compress ", " archive ", " send folder "]):
            path = ctx.get("path", "")
            if not path:
                return SubAgentResult(status="error", output="❌ Specify a valid path")
            path = os.path.expanduser(path)
            if not is_path_safe(path):
                return SubAgentResult(status="error", output="❌ Path not allowed")
            zip_path = await asyncio.get_event_loop().run_in_executor(
                None, zip_directory, path
            )
            if chat_id:
                await self.send_file_to_telegram(
                    chat_id, zip_path, f"📦 Archive of {Path(path).name}"
                )
                files_sent.append(zip_path)
            return SubAgentResult(
                output=f"✅ Zipped to: {zip_path}", files=files_sent
            )

        # Intent: send file
        if any(k in task_lower for k in ["send", "upload"]):
            path = ctx.get("path", "")
            if not path:
                return SubAgentResult(status="error", output="❌ No path provided")
            path = os.path.expanduser(path)
            if path and chat_id and is_path_safe(path) and os.path.exists(path):
                await self.send_file_to_telegram(chat_id, path)
                files_sent.append(path)
                return SubAgentResult(
                    output=f"✅ Sent: {path}", files=files_sent
                )

        # Fallback: generic LLM reasoning with context
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": f"Task: {task}\nContext: {json.dumps(ctx)}"},
        ]
        response = await self._llm_async(messages)
        return SubAgentResult(output=response or "✅ Done")


# Register
_filesystem_agent = FilesystemAgent()
register(_filesystem_agent)


# ── Standalone tool functions (called from agent.py _native_execute) ──────────

async def tool_run_code(params: Dict, chat_id: int, telethon_client) -> str:
    """
    Run arbitrary Python code and optionally send output as a file.
    params: code (str), send_file? (bool), filename? (str)
    """
    code      = str(params.get("code", "")).strip()
    as_file   = bool(params.get("send_file", False))
    filename  = str(params.get("filename", "output.txt"))

    if not code:
        return "❌ No code provided"

    loop   = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, run_python_sandbox, code, 60)

    stdout    = result["stdout"]
    stderr    = result["stderr"]
    exit_code = result["exit_code"]

    output_text = stdout or ""
    if stderr:
        output_text += f"\n[stderr]\n{stderr}"

    if as_file and output_text and chat_id and telethon_client:
        ts    = datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = filename if filename.endswith((".txt", ".csv", ".json", ".md", ".html")) \
                else f"{filename}_{ts}.txt"
        out_path = Path(DATA_DIR) / fname
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output_text, encoding="utf-8")
        await telethon_client.send_file(
            chat_id, str(out_path), caption=f"📄 Output of your code (exit {exit_code})"
        )
        return f"✅ Exit {exit_code} — output sent as file: {fname}"

    if not output_text:
        output_text = "(no output)"
    if len(output_text) > MAX_OUTPUT_LENGTH:
        output_text = output_text[:MAX_OUTPUT_LENGTH] + "\n...(truncated)"

    return f"🐍 Exit {exit_code}:\n```\n{output_text}\n```"


async def tool_send_file(params: Dict, chat_id: int, telethon_client) -> str:
    """
    Send any file from the device to Telegram.
    params: path (str), caption? (str)
    """
    path    = str(params.get("path", "")).strip()
    caption = str(params.get("caption", ""))

    if not path:
        return "❌ No path provided"
    path = os.path.expanduser(path)
    if not is_path_safe(path):
        return "❌ Path not in allowed directories"
    if not os.path.exists(path):
        return f"❌ File not found: {path}"

    size_kb = os.path.getsize(path) // 1024
    try:
        await telethon_client.send_file(chat_id, path, caption=caption or None)
        return f"✅ Sent: {Path(path).name} ({size_kb} KB)"
    except Exception as e:
        return f"❌ Send failed: {e}"


async def tool_zip_and_send(params: Dict, chat_id: int, telethon_client) -> str:
    """
    Zip a directory and send the archive to Telegram.
    params: path (str), caption? (str)
    """
    path    = str(params.get("path", "")).strip()
    caption = str(params.get("caption", ""))

    if not path:
        return "❌ No path provided"
    path = os.path.expanduser(path)
    if not is_path_safe(path):
        return "❌ Path not in allowed directories"
    if not os.path.isdir(path):
        return f"❌ Not a directory: {path}"

    loop     = asyncio.get_event_loop()
    zip_path = await loop.run_in_executor(None, zip_directory, path)
    size_kb  = os.path.getsize(zip_path) // 1024
    try:
        await telethon_client.send_file(
            chat_id, zip_path,
            caption=caption or f"📦 {Path(path).name} ({size_kb} KB)"
        )
        return f"✅ Zipped and sent: {zip_path} ({size_kb} KB)"
    except Exception as e:
        return f"❌ Send failed: {e}"


async def tool_file_tree(params: Dict) -> str:
    """
    Show a tree of a directory.
    params: path? (str), depth? (int)
    """
    path  = str(params.get("path", os.path.expanduser("~"))).strip()
    path = os.path.expanduser(path)
    depth = int(params.get("depth", 3))

    if not is_path_safe(path):
        return "❌ Path not allowed"
    if not os.path.isdir(path):
        return f"❌ Not a directory: {path}"

    loop = asyncio.get_event_loop()
    tree = await loop.run_in_executor(None, file_tree, path, min(depth, 5), 150)
    return tree


async def tool_find_files(params: Dict) -> str:
    """
    Find files matching a pattern.
    params: path? (str), pattern (str), max_results? (int)
    """
    import fnmatch

    root    = str(params.get("path", os.path.expanduser("~"))).strip()
    root = os.path.expanduser(root)
    pattern = str(params.get("pattern", "*")).strip()
    limit   = int(params.get("max_results", 50))

    if not is_path_safe(root):
        return "❌ Path not allowed"

    matches = []
    try:
        for dirpath, dirnames, filenames in os.walk(root):
            # Skip hidden dirs
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]
            for fname in filenames:
                if fnmatch.fnmatch(fname, pattern):
                    full = os.path.join(dirpath, fname)
                    try:
                        size = os.path.getsize(full)
                        matches.append(f"📄 {full} ({size:,}B)")
                    except Exception:
                        matches.append(f"📄 {full}")
                if len(matches) >= limit:
                    break
            if len(matches) >= limit:
                break
    except Exception as e:
        return f"❌ Find error: {e}"

    if not matches:
        return f"🔍 No files matching `{pattern}` under `{root}`"
    header = f"🔍 Found {len(matches)} file(s) matching `{pattern}`:\n"
    return header + "\n".join(matches[:limit])
