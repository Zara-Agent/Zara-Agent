"""test_error_shapes.py — Gap B: _looks_like_error must recognize the
error shapes tools actually use, not a three-shape allowlist.

A tool returning {"ok": False} or a bare "Error: ..." string used to read
as success -> ok=True -> not added to _failed -> _enforce_failure_honesty
never ran -> the model was free to report success. This is the exact class
that bit on 2026-07-29 (the emoji prefixes were missing from the allowlist);
any new error convention would reopen it.

Pi-only companion to the desktop test_silent_success.py (Pi already has a
better Gap A fix inline, so the _empty_turn_default helper is not used there).

Run:  .venv/bin/python tests/test_error_shapes.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gateway.agent_loop import _looks_like_error as e


def test_dict_ok_false():
    assert e({"ok": False}) is True


def test_dict_success_false():
    assert e({"success": False}) is True


def test_dict_failed_true():
    assert e({"failed": True}) is True


def test_dict_status_failed():
    assert e({"status": "failed"}) is True


def test_bare_error_string():
    assert e("Error: something went wrong") is True


def test_bare_failed_string():
    assert e("Failed: could not connect") is True


def test_timeout_string():
    assert e("Timeout: request took too long") is True


def test_could_not_string():
    assert e("Could not reach the server") is True


def test_legit_text_not_error():
    assert e("Here are the files you asked for") is False


def test_empty_not_error():
    assert e("") is False


def test_none_not_error():
    assert e(None) is False


def test_existing_prefixes_still_work():
    assert e("❌ Notion API failed") is True
    assert e("[error] boom") is True


def test_dict_status_ok_not_error():
    assert e({"status": "ok", "result": "x"}) is False


def test_dict_ok_true_not_error():
    assert e({"ok": True}) is False


def _run_all():
    g = globals()
    tests = [(n, g[n]) for n in sorted(g) if n.startswith("test_")]
    passed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
            passed += 1
        except AssertionError as exc:
            print(f"  FAIL  {name}: {exc}")
        except Exception as exc:  # noqa: BLE001
            print(f"  ERR   {name}: {exc!r}")
    print(f"\n{passed}/{len(tests)} passed")
    return passed == len(tests)


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)