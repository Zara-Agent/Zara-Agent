"""
security.py — Security helpers: single-instance lock, command sanitization,
               path validation, evolved-code validation.
"""
import fcntl
import os
import re
import sys
import logging

logger = logging.getLogger(__name__)

# ── Dangerous shell patterns ──────────────────────────────────────────────────
DANGEROUS_PATTERNS = [
    r'rm\s+-[rf]\s*/\s*$', r':\(\)\s*\{', r'curl.*\|\s*sh',
    r'wget.*\|\s*sh', r'>?\s*/dev/sda', r'mkfs\.', r'dd\s+if=/dev/zero',
    r'__import__\s*\(', r'eval\s*\(', r'exec\s*\(', r'os\.system',
    r'subprocess', r'open\s*\([^)]*[\'\"]\s*[\'\"]', r'file\s*\(',
]


class SingleInstance:
    """Ensures only one agent process runs at a time via a lock file."""

    def __init__(self, lockfile: str):
        self.lockfile = lockfile
        self.fd = None

    def __enter__(self):
        try:
            self.fd = open(self.lockfile, "w")
            fcntl.lockf(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.fd.write(str(os.getpid()))
            self.fd.flush()
            return self
        except (IOError, OSError):
            print("Error: Another instance is already running!")
            sys.exit(1)

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.fd:
            fcntl.lockf(self.fd, fcntl.LOCK_UN)
            self.fd.close()
            try:
                os.remove(self.lockfile)
            except OSError:
                pass


def sanitize_command(command: str) -> bool:
    """Return True if the shell command looks safe to execute."""
    return not any(re.search(p, command, re.IGNORECASE) for p in DANGEROUS_PATTERNS)


def is_path_safe(filepath: str) -> bool:
    """Return True if the filepath is within allowed directories."""
    if not filepath:
        return False
    try:
        import tempfile
        resolved = os.path.abspath(os.path.expanduser(filepath))
        safe_prefixes = [
            os.path.expanduser("~"),
            "/sdcard",
            "/storage",
            "/data/data/com.termux",
            tempfile.gettempdir(),
            os.getcwd(),
        ]
        for prefix in safe_prefixes:
            if resolved.startswith(os.path.abspath(prefix)):
                return True
        if not resolved.startswith("/"):
            return True
        return False
    except Exception:
        return False


def validate_evolved_code(code: str) -> bool:
    """Security check for LLM-generated self-modified code."""
    forbidden = [
        r'__import__\s*\(', r'eval\s*\(', r'exec\s*\(',
        r'os\.system', r'open\s*\(.*[\'"]',
        r'import\s+sys',
        r'__builtins__', r'__class__', r'__bases__',
    ]
    for pattern in forbidden:
        if re.search(pattern, code, re.IGNORECASE):
            logger.warning(f"Evolved code blocked by pattern: {pattern}")
            return False
    # NOTE: a previous version required the literal word 'result' to appear
    # in the code. That was wrong — gateway skills are plain functions that
    # `return` a value (e.g. `async def f(args, *, ctx): return ...`), so the
    # check rejected every valid skill and silently broke self-evolution.
    # Removed. The forbidden-pattern screen above is the real guard.
    return True
