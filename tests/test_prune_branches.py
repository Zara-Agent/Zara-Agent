"""prune_agent_branches deletes only stale AND disposable branches (merged, or eval scratch only)."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import prune_agent_branches as prune  # noqa: E402

OLD = "2020-01-01T00:00:00"


def _g(repo, *a, date=None):
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t",
               GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
    if date:
        env["GIT_COMMITTER_DATE"] = env["GIT_AUTHOR_DATE"] = date
    r = subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    return r.stdout


def _commit(repo, rel, msg, date=None):
    p = Path(repo) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(msg)
    _g(repo, "add", ".")
    _g(repo, "commit", "-qm", msg, date=date)


def _heads(repo):
    return set(_g(repo, "for-each-ref", "--format=%(refname:short)", "refs/heads").split())


def _point(monkeypatch, repo, tmp_path):
    monkeypatch.setattr(prune, "REPO", str(repo))
    monkeypatch.setattr(prune, "LEDGER", str(tmp_path / "no-ledger.json"))
    monkeypatch.setattr(prune, "ASK", str(tmp_path / "no-ask.json"))


def test_prune_keeps_real_work_and_fresh_branches(tmp_path, monkeypatch):
    repo = tmp_path / "r"
    repo.mkdir()
    _g(repo, "init", "-q", "-b", "main")
    _commit(repo, "a.txt", "base", OLD)
    _g(repo, "branch", "rhea/merged-old", date=OLD)            # tip == base: merged into HEAD, stale
    _g(repo, "branch", "rhea/merged-just-created")             # same old tip, but created NOW
    _g(repo, "checkout", "-qb", "rhea/scratch-old", date=OLD)  # only the eval's scratch commit
    _commit(repo, "tests/fixtures/coder_eval_bug.py", "scratch", OLD)
    _g(repo, "checkout", "-q", "main")
    _g(repo, "checkout", "-qb", "rhea/real-old", date=OLD)     # real unmerged work, stale
    _commit(repo, "core.py", "real", OLD)
    _g(repo, "checkout", "-q", "main")
    _g(repo, "checkout", "-qb", "rhea/scratch-new")            # scratch but fresh
    _commit(repo, "tests/fixtures/coder_eval_bug.py", "scratch2")
    _g(repo, "checkout", "-q", "main")
    _commit(repo, "b.txt", "main moves on")
    _point(monkeypatch, repo, tmp_path)

    before = _heads(repo)
    assert prune.main(["x"]) == 0                              # dry run touches nothing
    assert _heads(repo) == before
    assert prune.main(["x", "--apply"]) == 0
    assert _heads(repo) == {"main", "rhea/real-old", "rhea/scratch-new", "rhea/merged-just-created"}


def test_prune_never_touches_the_current_or_a_named_branch(tmp_path, monkeypatch):
    repo = tmp_path / "r"
    repo.mkdir()
    _g(repo, "init", "-q", "-b", "rhea/current")
    _commit(repo, "a.txt", "base", OLD)
    _g(repo, "branch", "rhea/named-in-ledger", date=OLD)
    ledger = tmp_path / "ledger.json"
    ledger.write_text('{"reverts": [{"branch": "rhea/named-in-ledger"}]}')
    _point(monkeypatch, repo, tmp_path)
    monkeypatch.setattr(prune, "LEDGER", str(ledger))
    assert prune.main(["x", "--apply"]) == 0
    assert _heads(repo) == {"rhea/current", "rhea/named-in-ledger"}
