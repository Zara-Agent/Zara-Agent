#!/usr/bin/env python3
"""Run the test files one at a time, each in its own throwaway environment.

    python scripts/ci_tests.py                 # every file
    python scripts/ci_tests.py --shard 2/4     # one quarter of them

Files listed in tests/ci_excluded.txt (they need the live internet or real
hardware) are not run; the list and the reasons are printed every time.
Script-style test files that pytest collects nothing from are run with python.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXCLUDED = ROOT / "tests" / "ci_excluded.txt"
TIMEOUT = 300


def excluded() -> dict[str, str]:
    out = {}
    for line in EXCLUDED.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            name, _, reason = line.partition(":")
            if not reason.strip():
                raise SystemExit(f"{EXCLUDED.name}: {name} has no reason")
            if not (ROOT / "tests" / name.strip()).exists():
                raise SystemExit(f"{EXCLUDED.name}: {name} does not exist")
            out[name.strip()] = reason.strip()
    return out


def run(path: Path) -> tuple[int, str]:
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("data", "memory", "tmp", "home/.agent_data"):
            (Path(tmp) / name).mkdir(parents=True)
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": f"{tmp}/home",
            "LANG": "C.UTF-8",
            "TMPDIR": f"{tmp}/tmp",
            "PYTHONPATH": str(ROOT),
            "AGENT_DATA_DIR": f"{tmp}/data",
            "AGENT_MEMORY_DIR": f"{tmp}/memory",
            "ZARA_DISABLE_AGENT_PUSH": "1",
        }
        # setup-python's interpreter on GitHub needs this to find libpython
        if "LD_LIBRARY_PATH" in os.environ:
            env["LD_LIBRARY_PATH"] = os.environ["LD_LIBRARY_PATH"]

        def call(*cmd):
            try:
                p = subprocess.run(
                    [sys.executable, *cmd], cwd=ROOT, env=env, timeout=TIMEOUT,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, errors="replace")
            except subprocess.TimeoutExpired:
                return 124, f"timed out after {TIMEOUT}s"
            return p.returncode, p.stdout

        rel = str(path.relative_to(ROOT))
        code, out = call("-m", "pytest", rel, "-q", "-rsx", "-p", "no:cacheprovider")
        if code == 5:  # no tests collected: a plain script
            code, out = call(rel)
        return code, out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="1/1", help="i/N, counting from 1")
    args = ap.parse_args()
    index, count = (int(x) for x in args.shard.split("/"))
    if not 1 <= index <= count:
        ap.error("--shard must be i/N with 1 <= i <= N")

    skip = excluded()
    print(f"Excluded from CI ({len(skip)}):")
    for name, reason in skip.items():
        print(f"  {name}: {reason}")

    files = [p for p in sorted((ROOT / "tests").glob("test_*.py"))
             if p.name not in skip][index - 1::count]
    failed = []
    for path in files:
        code, out = run(path)
        print(f"{'ok  ' if code == 0 else 'FAIL'} {path.name}", flush=True)
        # keep skip and xfail reasons visible in the log
        for line in out.splitlines():
            if line.startswith(("SKIPPED", "XFAIL")):
                print(f"     {line}")
        if code != 0:
            failed.append(path.name)
            print("\n".join(out.splitlines()[-40:]), flush=True)
    print(f"\nran {len(files)} files, {len(failed)} failed")
    for name in failed:
        print(f"  {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
