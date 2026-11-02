"""test_safe_exec.py — Stage D sandbox. The security tests that matter most.

Validates the allowlist + escape guards + scrubbing BEFORE anything runs.
A few tests actually execute safe commands (python/echo) to confirm the
happy path works.

Run:  python tests/test_safe_exec.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import safe_exec


def _rejected(cmd: str) -> str:
    argv, err = safe_exec.validate(cmd)
    assert argv is None, f"expected REJECT for {cmd!r}, got argv={argv!r}"
    assert err, "reject must carry a reason"
    return err


def _allowed(cmd: str) -> list:
    argv, err = safe_exec.validate(cmd)
    assert err is None, f"expected ALLOW for {cmd!r}, got error: {err}"
    return argv


# ---- allowlist ----

def test_allows_run_and_test_tools():
    _allowed("python script.py")
    _allowed("python3 -c print(1)")
    _allowed("pytest tests/test_x.py -q")
    _allowed("node app.js")
    _allowed("ls core")
    _allowed("cat README.md")
    _allowed("grep -n foo main_v2.py")


def test_blocks_destructive_and_privilege():
    for cmd in ("rm -rf .", "mv a b", "dd if=/dev/zero of=x",
                "sudo ls", "su root", "chmod 777 x", "kill -9 1"):
        _rejected(cmd)


def test_blocks_network():
    for cmd in ("curl http://evil.com", "wget http://x", "ssh host", "nc -l 1"):
        _rejected(cmd)


def test_blocks_installs_by_default():
    _rejected("pip install requests")
    _rejected("pip3 install x")
    _rejected("npm install left-pad")


def test_install_unlock_flag(monkeypatch=None):
    os.environ["ZARA_EXEC_ALLOW_INSTALL"] = "1"
    try:
        _allowed("pip install requests")
        _allowed("npm install left-pad")
    finally:
        del os.environ["ZARA_EXEC_ALLOW_INSTALL"]
    # back to blocked
    _rejected("pip install requests")


# ---- no shell ----

def test_blocks_shell_operators():
    for cmd in ("cat x | sh", "echo hi > /etc/passwd", "ls; rm -rf .",
                "echo $(whoami)", "cat `ls`", "a && b", "a < b"):
        err = _rejected(cmd)
        assert "operator" in err.lower() or "pipe" in err.lower() or "disallowed" in err.lower()


# ---- escape guard ----

def test_blocks_parent_traversal():
    _rejected("cat ../.agent_env")
    _rejected("cat ../../secret")
    _rejected("python ../evil.py")


def test_blocks_absolute_path_outside_project():
    # The real secrets path on the phone — must be rejected.
    _rejected("cat /data/data/com.termux/files/home/.agent_env")
    _rejected("cat /etc/passwd")


def test_allows_absolute_path_inside_project():
    inside = str(safe_exec.PROJECT_DIR / "README.md")
    _allowed(f"cat {inside}")


def test_git_read_always_allowed():
    _allowed("git status")
    _allowed("git diff")
    _allowed("git log")


def test_git_writes_blocked_by_default():
    _rejected("git add -A")
    _rejected("git commit -m x")
    _rejected("git checkout main")


def test_git_dangerous_always_blocked():
    # not in read or write sets — never allowed, even with the write flag
    os.environ["ZARA_EXEC_ALLOW_GIT_WRITE"] = "1"
    try:
        _rejected("git push")
        _rejected("git pull")
        _rejected("git reset --hard")
        _rejected("git rebase main")
        _rejected("git clean -fd")
    finally:
        del os.environ["ZARA_EXEC_ALLOW_GIT_WRITE"]


def test_git_writes_allowed_with_flag():
    os.environ["ZARA_EXEC_ALLOW_GIT_WRITE"] = "1"
    try:
        _allowed("git add -A")
        _allowed('git commit -m hello')
        _allowed("git branch feature-x")
        _allowed("git switch -c feature-x")
        # but discarding-changes checkout is still blocked
        _rejected("git checkout -- file.py")
    finally:
        del os.environ["ZARA_EXEC_ALLOW_GIT_WRITE"]
    # back to blocked once the flag is gone
    _rejected("git commit -m x")


# ---- env scrub ----

def test_env_scrub_removes_secrets():
    os.environ["TELETHON_API_HASH"] = "supersecret"
    os.environ["MY_API_KEY"] = "k"
    os.environ["AGENT_TOKEN"] = "t"
    os.environ["HARMLESS_VAR"] = "ok"
    try:
        env = safe_exec._safe_env()
        assert "TELETHON_API_HASH" not in env
        assert "MY_API_KEY" not in env
        assert "AGENT_TOKEN" not in env
        assert env.get("HARMLESS_VAR") == "ok"
    finally:
        for k in ("TELETHON_API_HASH", "MY_API_KEY", "AGENT_TOKEN", "HARMLESS_VAR"):
            os.environ.pop(k, None)


# ---- actual execution (happy path) ----

def test_run_echo_executes():
    r = safe_exec.run("echo hello")
    assert r["status"] == "ok", r
    assert "hello" in r["stdout"]
    assert r["exit_code"] == 0


def test_run_python_executes():
    r = safe_exec.run('python3 -c print(2+2)')
    assert r["status"] == "ok", r
    assert "4" in r["stdout"]


def test_run_rejected_returns_error_dict():
    r = safe_exec.run("rm -rf .")
    assert r["status"] == "error"
    assert "allow" in r["message"].lower() or "not allowed" in r["message"].lower()


def test_run_nonzero_exit_captured():
    # Running python on a missing file → nonzero exit, captured (not a crash).
    r = safe_exec.run("python3 nonexistent_file_xyz.py")
    assert r["status"] in ("nonzero_exit", "error")


def test_subprocess_env_has_no_secret():
    """End-to-end: a python child cannot see a scrubbed secret in its env.
    (No ; < > in the command — those are banned operators.)"""
    os.environ["TELETHON_API_HASH"] = "leakme"
    try:
        r = safe_exec.run(
            "python3 -c 'print(__import__(\"os\").environ.get(\"TELETHON_API_HASH\",\"MISSING\"))'"
        )
        assert r["status"] == "ok", r
        assert "leakme" not in r["stdout"]
        assert "MISSING" in r["stdout"]
    finally:
        os.environ.pop("TELETHON_API_HASH", None)


def _run_all() -> None:
    tests = sorted(
        (n, f) for n, f in globals().items()
        if n.startswith("test_") and callable(f)
    )
    failed = 0
    for n, f in tests:
        try:
            f()
        except Exception as exc:
            failed += 1
            print(f"FAIL  {n}: {type(exc).__name__}: {exc}")
        else:
            print(f"ok    {n}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed" + (f", {failed} failed" if failed else ""))
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    _run_all()


def test_systemctl_can_only_look():
    for ok in ("systemctl is-active zara-telegram", "systemctl --user list-timers", "df -h", "uptime"):
        argv, err = safe_exec.validate(ok)
        assert err is None, (ok, err)
    for bad in ("systemctl stop zara-telegram", "systemctl --user restart shorts-factory",
                "systemctl enable foo", "systemctl", "systemctl --user disable x"):
        argv, err = safe_exec.validate(bad)
        assert argv is None and err, bad
