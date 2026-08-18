#!/usr/bin/env bash
# scripts/run_tests.sh — run the suite file-by-file, with a per-file timeout.
#
# `pytest tests/` cannot complete: some test FILE leaves state behind that
# makes a later file hang. Bisected 2026-08-19 — running the first 12 files
# (through tests/test_briefing_silentloss.py) makes tests/test_deep_research.py
# hang forever; the two files together pass fine, so it is an accumulation
# across the run, not a single bad pair. Two more hangs follow later at ~77%
# and ~90%. Every file passes on its own.
#
# Until that isolation bug is found, per-file is the only way to get a
# COMPLETE signal instead of a run that dies a fifth of the way in. It is
# also strictly more informative: one hung file no longer hides the other
# hundred.
#
# Usage:  scripts/run_tests.sh [-v]
# Exit:   0 = every file green, 1 = any file failed/hung/errored.
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 1

# The suite needs these; without them 12 files fail at COLLECTION with
# PermissionError: '/data' (core.config makedirs on the Termux-era default).
export AGENT_DATA_DIR="${AGENT_DATA_DIR:-$REPO/.agent_data}"
export AGENT_MEMORY_DIR="${AGENT_MEMORY_DIR:-$REPO/zara_memory}"

PY="$REPO/.venv/bin/python"
[ -x "$PY" ] || PY="python3"
# 90s was too tight: tests/test_briefing_window.py legitimately takes 86-89s
# (it exercises real time windows), so it tripped the timeout on maybe one run
# in two and was reported as a hang. A slow test misreported as hung is the
# same lie this script exists to remove.
PER_FILE_TIMEOUT="${PER_FILE_TIMEOUT:-180}"
VERBOSE=0
[ "${1:-}" = "-v" ] && VERBOSE=1

pass=0; fail=0; hang=0
failed_files=(); hung_files=()

for f in tests/test_*.py; do
  b="$(basename "$f")"
  out="$(timeout "$PER_FILE_TIMEOUT" "$PY" -m pytest "$f" -q -p no:cacheprovider 2>&1)"
  rc=$?
  # Exit 5 = "no tests collected". Several files in this repo are standalone
  # scripts with a _run_all() + __main__ block and no `def test_*`, so pytest
  # correctly finds nothing. Run those the way they are meant to be run
  # instead of scoring them as failures.
  if [ "$rc" -eq 5 ]; then
    out="$(timeout "$PER_FILE_TIMEOUT" "$PY" "$f" 2>&1)"
    rc=$?
    kind="script"
  else
    kind="pytest"
  fi
  if [ "$rc" -eq 124 ]; then
    hang=$((hang+1)); hung_files+=("$b")
    printf 'HANG  %-46s (>%ss)\n' "$b" "$PER_FILE_TIMEOUT"
  elif [ "$rc" -ne 0 ]; then
    fail=$((fail+1)); failed_files+=("$b")
    printf 'FAIL  %-46s [%s] %s\n' "$b" "$kind" \
      "$(printf '%s' "$out" | grep -oE '[0-9]+ failed[^,]*|[0-9]+ error[^,]*|FAIL +[a-z_]+' | tr '\n' ' ')"
    [ "$VERBOSE" -eq 1 ] && printf '%s\n' "$out" | grep -E '^(FAILED|ERROR)' | sed 's/^/        /'
  else
    pass=$((pass+1))
    [ "$VERBOSE" -eq 1 ] && printf 'ok    %-46s %s\n' "$b" \
      "$(printf '%s' "$out" | grep -oE '[0-9]+ passed')"
  fi
done

echo
echo "files: $pass ok, $fail failed, $hang hung"
[ "$fail" -gt 0 ] && printf '  failed: %s\n' "${failed_files[*]}"
[ "$hang" -gt 0 ] && printf '  hung:   %s\n' "${hung_files[*]}"
[ "$fail" -eq 0 ] && [ "$hang" -eq 0 ] && { echo "ALL GREEN"; exit 0; }
exit 1
