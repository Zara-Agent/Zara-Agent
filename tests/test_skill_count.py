"""docs/SKILLS.md must match the registry the code really builds."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_skills_doc_is_current():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "count_skills.py"), "--check"],
        capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-4000:]
