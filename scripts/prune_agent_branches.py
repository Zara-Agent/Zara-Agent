#!/usr/bin/env python3
"""Prune stale agent scratch branches (rhea/*, myra/*, ...) older than N days.

The eval's production check and the coder agent create one branch per run and
nothing ever removed them. A stale branch is deleted ONLY when it is disposable:
already merged into HEAD, or its whole change is the coder eval's scratch commit.
Anything else (real, unmerged work) is kept and listed. "Stale" = nothing touched
it for N days: neither a commit on it nor a reflog entry (so a branch created
just now from an old HEAD is NOT stale). Never touched: the checked-out branch,
any branch in a worktree, any branch named in the healer ledger or the pending
ask. Dry run by default; --apply deletes.
Usage: prune_agent_branches.py [--days 7] [--apply]
"""
import os
import re
import subprocess
import sys
import time

REPO = os.environ.get("ZARA_REPO", "/opt/zara")
PREFIXES = ("rhea/", "myra/", "zoya/", "sia/", "nova/")
LEDGER = os.environ.get("ZARA_HEALER_LEDGER", "/opt/zara-data/zara_healer_ledger.json")
DATA = os.environ.get("AGENT_DATA_DIR") or os.path.join(REPO, ".agent_data")
ASK = os.path.join(DATA, "heal_pending.json")
# the one file the coder eval's production check commits on its throwaway branch
SCRATCH_ONLY = {"tests/fixtures/coder_eval_bug.py"}


def git(*a):
    return subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True)


def last_touch(name: str, tip_ts: int) -> int:
    """Newest sign of life: the tip commit's date or the newest reflog entry (creation/update)."""
    r = git("reflog", "show", "--date=unix", "--format=%gd", "refs/heads/" + name)
    stamps = [int(m) for m in re.findall(r"@\{(\d+)\}", r.stdout)]
    return max([tip_ts] + stamps)


def disposable(name: str) -> bool:
    """Merged into HEAD, or nothing but the eval's scratch commit. Unknown = keep."""
    if git("merge-base", "--is-ancestor", name, "HEAD").returncode == 0:
        return True
    r = git("diff", "--name-only", "--no-renames", "HEAD..." + name, "--")
    files = [f for f in r.stdout.splitlines() if f.strip()]
    return r.returncode == 0 and bool(files) and all(f in SCRATCH_ONLY for f in files)


def main(argv):
    apply = "--apply" in argv
    days = int(argv[argv.index("--days") + 1]) if "--days" in argv else 7
    protected = {git("branch", "--show-current").stdout.strip()}
    for line in git("worktree", "list", "--porcelain").stdout.splitlines():
        if line.startswith("branch "):
            protected.add(line.split("refs/heads/", 1)[-1])
    mentioned = ""
    for f in (LEDGER, ASK):
        try:
            mentioned += open(f, encoding="utf-8").read()
        except OSError:
            pass
    cutoff = time.time() - days * 86400
    doomed, kept = [], []
    for line in git("for-each-ref", "--format=%(refname:short) %(committerdate:unix)",
                    "refs/heads").stdout.splitlines():
        name, _, ts = line.rpartition(" ")
        if (name.startswith(PREFIXES) and name not in protected and name not in mentioned
                and ts.isdigit() and last_touch(name, int(ts)) < cutoff):
            (doomed if disposable(name) else kept).append(name)
    print("%s %d branch(es) older than %d days (%s)" % (
        "deleting" if apply else "would delete", len(doomed), days, ", ".join(PREFIXES)))
    if kept:
        print("kept %d stale branch(es) with real unmerged work: %s" % (len(kept), ", ".join(kept[:5])))
    if apply:
        for i in range(0, len(doomed), 50):
            r = git("branch", "-D", *doomed[i:i + 50])
            if r.returncode:
                print(r.stderr.strip()[:200])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
