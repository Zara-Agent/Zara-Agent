"""A blank TELETHON_API_ID (as in .env.example) must not crash core.config."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_blank_api_id_imports():
    for value in ("", "  "):
        env = dict(os.environ, TELETHON_API_ID=value, PYTHONPATH=str(ROOT))
        p = subprocess.run(
            [sys.executable, "-c",
             "from core.config import TELETHON_API_ID as i; print(type(i).__name__)"],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
        assert p.returncode == 0, p.stderr
        assert p.stdout.strip() == "int"


def _run_all():
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok {name}")


if __name__ == "__main__":
    _run_all()
