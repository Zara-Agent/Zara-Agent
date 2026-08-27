"""witr_skill.py — Zara gateway skill wrapping the local `witr` CLI.

witr ("Why is this running?") traces process ancestry: it explains WHY a
process or port is running by showing who started it, with what env/args,
and flags suspicious ancestry. This module exposes that as a single Zara
skill (`witr`) so the orchestrator can answer "why is X running / what's on
port N / who started this" about the Pi host.

Unlike tools/free_api.py (REST descriptor framework), witr is a LOCAL CLI,
so this is a focused subprocess-backed skill — one tool, not a copy-paste of
a REST spec. The binary is invoked at an ABSOLUTE path because the zara
systemd service PATH is /usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin
(it does NOT include ~/.local/bin, so a bare `witr` would not be found).

Security: NO `sudo` exposure. The skill runs witr only as the zara service
user (youruser). It can inspect youruser-owned processes (zara, ollama if owned
by youruser, etc.) without root; processes it can't read simply show less
detail. We deliberately do not give a Telegram-triggered tool the ability to
escalate to root. Owner can run `witr` manually with sudo if he needs to.

All output is captured with --no-color (it goes to a chat reply, not a TTY).
On any failure (missing binary, no target, timeout, non-zero exit, the TUI
no-TTY error) the skill returns a clean `❌ ...` string — never silent
success (see zara-silent-failure-pattern).
"""

from __future__ import annotations

import os
import shutil
import subprocess

from gateway.skill import Skill

WITR_BIN = os.environ.get("ZARA_WITR_BIN", "/home/user/.local/bin/witr")
_TIMEOUT = 10  # seconds; witr is fast locally

_PARAMETERS = {
    "type": "object",
    "properties": {
        "name": {
            "type": "string",
            "description": (
                "Process name to inspect (fuzzy match). Use this OR pid/port/"
                "file/container."
            ),
        },
        "pid": {"type": "integer", "description": "Inspect the process with this PID."},
        "port": {
            "type": "integer",
            "description": "Find the process listening on this port.",
        },
        "file": {
            "type": "string",
            "description": "Find the process holding this file open.",
        },
        "container": {"type": "string", "description": "Inspect a container by name."},
        "tree": {
            "type": "boolean",
            "default": False,
            "description": "Show the full process ancestry (who started whom).",
        },
        "warnings": {
            "type": "boolean",
            "default": False,
            "description": "Show only warnings (suspicious env, args, parents).",
        },
        "env": {
            "type": "boolean",
            "default": False,
            "description": "Show only the process's environment variables.",
        },
        "exact": {
            "type": "boolean",
            "default": False,
            "description": "Exact name match (no fuzzy).",
        },
        "short": {
            "type": "boolean",
            "default": False,
            "description": "Single-line summary (good for a quick reply).",
        },
    },
    "required": [],
}

_DESCRIPTION = (
    "Explain why a process or port is running on this host by tracing its "
    "ancestry — who started it, with what env/args, and any suspicious parent "
    "chain. Inspect by process name, PID, port, held file, or container. Use "
    "when the user asks 'why is X running', 'what started this', 'what's "
    "listening on port N', or 'who has this file open'. Returns a text report."
)


def _argv(args: dict) -> list[str]:
    """Build the witr argv from args. Raises ValueError if no target given."""
    argv: list[str] = [WITR_BIN]
    name = args.get("name")
    pid = args.get("pid")
    port = args.get("port")
    file_ = args.get("file")
    container = args.get("container")
    targets = sum(1 for v in (name, pid, port, file_, container) if v)
    if targets == 0:
        raise ValueError(
            "no target: give one of name/pid/port/file/container"
        )
    if targets > 1:
        raise ValueError("give exactly one of name/pid/port/file/container")
    if name:
        argv.append(str(name))
    if pid:
        argv += ["--pid", str(pid)]
    if port:
        argv += ["--port", str(port)]
    if file_:
        argv += ["--file", str(file_)]
    if container:
        argv += ["--container", str(container)]
    if args.get("exact"):
        argv.append("--exact")
    if args.get("tree"):
        argv.append("--tree")
    if args.get("warnings"):
        argv.append("--warnings")
    if args.get("env"):
        argv.append("--env")
    if args.get("short"):
        argv.append("--short")
    argv.append("--no-color")  # output goes to a chat reply, not a TTY
    return argv


def _witr_fn(args: dict, ctx=None) -> str:
    """Run witr and return its report. Always returns a string."""
    if not shutil.which(WITR_BIN) and not os.path.exists(WITR_BIN):
        return f"❌ witr not installed at {WITR_BIN}"
    try:
        argv = _argv(args)
    except ValueError as e:
        return f"❌ witr: {e}"
    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=_TIMEOUT,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return f"❌ witr: timed out after {_TIMEOUT}s"
    except FileNotFoundError:
        return f"❌ witr binary not found at {WITR_BIN}"
    except Exception as e:  # noqa: BLE001
        return f"❌ witr: {e}"
    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    # witr with no usable target opens a TUI → "could not open a new TTY".
    # We always pass a target, but guard anyway so it never surfaces as success.
    if not out and "could not open a new TTY" in (err + out):
        return "❌ witr: no target resolved (nothing matched that name/port/pid)"
    if proc.returncode != 0 and not out:
        return f"❌ witr (exit {proc.returncode}): {err or 'no output'}"
    # witr prints real findings to stdout even with a non-zero exit sometimes;
    # surface stdout when present, else the error.
    return out or f"❌ witr (exit {proc.returncode}): {err or 'no output'}"


def build_skill() -> Skill:
    """Return the registered `witr` Skill object."""
    return Skill(
        name="witr",
        description=_DESCRIPTION,
        parameters=_PARAMETERS,
        fn=_witr_fn,
        category="system",
        always_on=False,  # long-tail: only loaded when the model invokes it
        tags=["process", "debug", "port", "system", "witr", "why", "ancestry"],
    )