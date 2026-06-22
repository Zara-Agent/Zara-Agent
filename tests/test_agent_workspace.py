"""Per-agent sandboxes: each agent gets its own workspace dir, and every
run's result is auto-saved into <workspace>/results/.

Standalone test (repo convention — no pytest framework)."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import agent_workspace as aw


# Point the workspace root at a temp dir so we don't touch the repo.
aw.WORKSPACE_ROOT = Path(tempfile.mkdtemp(prefix="ws_root_"))


def test_workspace_created_with_subdirs():
    ws = aw.workspace_for("coder")
    assert ws.exists(), ws
    assert (ws / "results").is_dir(), ws
    assert (ws / "files").is_dir(), ws
    assert ws.name == "coder", ws


def test_pet_name_slugged_consistently():
    a = aw.workspace_for("Rhea")
    b = aw.workspace_for("rhea")
    assert a == b, (a, b)


def test_save_result_writes_markdown():
    p = aw.save_result(
        "reasoner", "weigh option A vs B",
        "A wins on latency, B on cost.", status="success")
    assert p is not None and p.exists(), p
    text = p.read_text(encoding="utf-8")
    assert "weigh option A vs B" in text
    assert "A wins on latency" in text
    assert "status: success" in text
    # landed in the agent's own results dir
    assert p.parent.name == "results"
    assert p.parent.parent.name == "reasoner"


def test_save_result_records_files_and_status():
    p = aw.save_result(
        "recruiter", "score candidate", "see report",
        status="partial", files=["recruiter_reports/x.md", "y.pdf"])
    text = p.read_text(encoding="utf-8")
    assert "status: partial" in text
    assert "recruiter_reports/x.md" in text
    assert "y.pdf" in text


def test_save_result_handles_empty_output():
    p = aw.save_result("researcher", "find sources", "", status="success")
    assert p is not None and p.exists()
    assert "(no output)" in p.read_text(encoding="utf-8")


def test_distinct_agents_distinct_sandboxes():
    c = aw.workspace_for("coder")
    r = aw.workspace_for("recruiter")
    assert c != r
    assert c.parent == r.parent  # same root


def test_rel_to_repo_is_string():
    # absolute path under temp root won't be repo-relative — must still
    # return a string, never raise
    s = aw.rel_to_repo(aw.workspace_for("coder") / "results" / "x.md")
    assert isinstance(s, str) and s


def _run_all():
    passed = failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
                passed += 1
            except Exception as e:
                print(f"FAIL {name}: {e}")
                failed += 1
    print(f"\n{passed} passed, {failed} failed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
