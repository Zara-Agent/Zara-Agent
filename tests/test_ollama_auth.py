"""test_ollama_auth.py -- tests for the non-blocking Ollama re-auth helpers.

Monkeypatches subprocess.run / subprocess.Popen so nothing hits the network
or a real `ollama` binary. Run with the system python (the module is stdlib
only):  python3 /tmp/test_ollama_auth.py
"""
from __future__ import annotations
import os
import sys
import time

sys.path.insert(0, __file__.rsplit("/", 2)[0])
import ollama_auth as oa


# ---- fakes ---------------------------------------------------------------

class _FakeProc:
    """A fake Popen whose .stdout.readline() yields a scripted list of lines."""
    def __init__(self, lines):
        self._lines = list(lines)
        self.killed = False
        self.stdout = self  # readline() reads from self

    def readline(self):
        if self._lines:
            return self._lines.pop(0)
        return ""  # EOF

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self.killed = True


def _patch_popen(lines, capture_spawn=True):
    spawns = []

    def fake_popen(argv, **kw):
        spawns.append(list(argv))
        return _FakeProc(lines)

    oa.subprocess.Popen = fake_popen
    oa.threading.Thread = _FakeThread
    return spawns


class _FakeThread:
    """A Thread that runs the target synchronously (no real thread)."""
    def __init__(self, target=None, args=(), daemon=False):
        self._target = target
        self._args = args

    def start(self):
        # run the drain inline; _drain reads readline until "" then wait()
        if self._target:
            self._target(*self._args)


def _patch_run(returncode=0, raise_exc=None):
    from types import SimpleNamespace
    calls = []

    def fake_run(argv, **kw):
        calls.append(list(argv))
        if raise_exc is not None:
            raise raise_exc
        return SimpleNamespace(stdout="", stderr="", returncode=returncode)

    oa.subprocess.run = fake_run
    return calls


# ---- signout -------------------------------------------------------------

def test_signout_runs_ollama_signout():
    calls = _patch_run()
    assert oa.signout() is True
    assert calls and calls[0] == [oa.OLLAMA_BIN, "signout"], calls


def test_signout_timeout_returns_false():
    import subprocess
    _patch_run(raise_exc=subprocess.TimeoutExpired(cmd="x", timeout=20))
    assert oa.signout() is False


def test_signout_spawn_error_returns_false():
    _patch_run(raise_exc=OSError("no such binary"))
    assert oa.signout() is False


# ---- signin_capture_url --------------------------------------------------

def test_signin_extracts_connect_url_nonblocking():
    lines = [
        "To sign in, open this link in your browser:\n",
        "https://ollama.com/connect/abc123XYZ?expires=now\n",
        "Waiting for authorization...\n",
    ]
    spawns = _patch_popen(lines)
    t0 = time.time()
    url, already = oa.signin_capture_url()
    dt = time.time() - t0
    assert url == "https://ollama.com/connect/abc123XYZ?expires=now", url
    assert already is False
    assert dt < 5, f"must not block on the poll: {dt:.1f}s"
    assert spawns and spawns[0] == [oa.OLLAMA_BIN, "signin"], spawns


def test_signin_strips_trailing_punctuation():
    lines = ["open https://ollama.com/connect/AAABBB, then wait.\n"]
    _patch_popen(lines)
    url, _ = oa.signin_capture_url()
    assert url == "https://ollama.com/connect/AAABBB", url


def test_signin_already_signed_in_no_url():
    lines = ["You are already signed in as user 'owner'\n"]
    _patch_popen(lines)
    url, already = oa.signin_capture_url()
    assert url is None, url
    assert already is True


def test_signin_already_signed_in_takes_priority_over_no_url():
    # "signed in as" variant + no connect url anywhere
    lines = ["Signed in as owner -- nothing to do.\n", "\n"]
    _patch_popen(lines)
    url, already = oa.signin_capture_url()
    assert url is None
    assert already is True


def test_signin_spawn_failure_returns_none():
    def boom(argv, **kw):
        raise OSError("binary missing")
    oa.subprocess.Popen = boom
    oa.threading.Thread = _FakeThread
    url, already = oa.signin_capture_url()
    assert url is None and already is False


def test_signin_eof_no_url():
    # process exits immediately with no recognizable output
    _patch_popen(["some unrelated stderr line\n"])
    url, already = oa.signin_capture_url()
    assert url is None and already is False


def test_signin_does_not_kill_process_after_capture():
    # the detached drain must NOT kill the process -- killing would discard
    # the key write. The fake proc records if kill() was called.
    lines = ["https://ollama.com/connect/ZZZ\n"]
    proc = _FakeProc(lines)
    oa.subprocess.Popen = lambda argv, **kw: proc
    oa.threading.Thread = _FakeThread
    oa.signin_capture_url()
    assert proc.killed is False, "must NOT kill the signin process (key write!)"


# ---- runner --------------------------------------------------------------

def _run_all():
    g = globals()
    tests = [(n, g[n]) for n in sorted(g) if n.startswith("test_")]
    passed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
            passed += 1
        except AssertionError as e:
            print(f"  FAIL  {name}: {e}")
        except Exception as e:  # noqa: BLE001
            print(f"  ERR   {name}: {e!r}")
    print(f"\n{passed}/{len(tests)} passed")
    return passed == len(tests)


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)