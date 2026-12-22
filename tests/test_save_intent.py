"""test_save_intent.py -- tests for the _is_save_intent helper.

Run with the system python (the function is pure stdlib):
    python3 test_save_intent.py

Tests import _is_save_intent directly from telegram_app/text_helpers.py. main_v2.py imports
heavy deps (telethon etc.) at module load, so we stub the heavy names in
sys.modules BEFORE importing, then assert the helper itself is callable.
"""
from __future__ import annotations
import sys
import types
import importlib.util
from pathlib import Path

MAIN_V2 = Path(__file__).resolve().parent.parent / "telegram_app" / "text_helpers.py"

# --- load _is_save_intent from telegram_app/text_helpers.py without executing the full module ---
# Strategy: read the source, extract just the _is_save_intent function def via
# exec on a trimmed source slice. Cheaper than stubbing the whole import graph.
_src = MAIN_V2.read_text(encoding="utf-8")
_start = _src.index("def _is_save_intent(")
# end = next "def " at column 0 after it
_end = _src.index("\ndef ", _start + 1)
_fn_src = _src[_start:_end]
_ns: dict = {}
exec(compile(_fn_src, str(MAIN_V2), "exec"), _ns)
_is_save_intent = _ns["_is_save_intent"]
assert callable(_is_save_intent), "could not load _is_save_intent"


def _t(name, expected, got):
    ok = bool(got) == bool(expected)
    print(f"  {'PASS' if ok else 'FAIL'}  {name} -> {got!r}")
    if not ok:
        raise AssertionError(f"{name}: expected {expected}, got {got}")


def main():
    # ---- true cases (EN + Hinglish) ----
    _t("save this video", True, _is_save_intent("save this video"))
    _t("i want you to save this video", True, _is_save_intent("i want you to save this video"))
    _t("save", True, _is_save_intent("save"))
    _t("save kar do", True, _is_save_intent("save kar do"))
    _t("save kardo", True, _is_save_intent("save kardo"))
    _t("save kar", True, _is_save_intent("save kar"))
    _t("save this", True, _is_save_intent("save this"))
    _t("rakh do", True, _is_save_intent("rakh do"))
    _t("rakh lo", True, _is_save_intent("rakh lo"))
    _t("rakh de", True, _is_save_intent("rakh de"))
    _t("ye rakh", True, _is_save_intent("ye rakh"))
    _t("keep this", True, _is_save_intent("keep this"))
    _t("keep it", True, _is_save_intent("keep it"))
    _t("store this clip", True, _is_save_intent("store this clip"))
    _t("download karke rakh", True, _is_save_intent("download karke rakh"))
    _t("please save the clip you sent", True, _is_save_intent("please save the clip you sent"))
    _t("case-insensitive SAVE THIS", True, _is_save_intent("SAVE THIS"))

    # ---- false cases (analysis / questions / non-media) ----
    _t("what's in this video", False, _is_save_intent("what's in this video"))
    _t("describe this", False, _is_save_intent("describe this"))
    _t("what's happening in this?", False, _is_save_intent("what's happening in this?"))
    _t("explain", False, _is_save_intent("explain"))
    _t("can you see this", False, _is_save_intent("can you see this"))
    _t("aur bata", False, _is_save_intent("aur bata"))
    _t("empty", False, _is_save_intent(""))
    _t("none", False, _is_save_intent(None))
    _t("save battery", False, _is_save_intent("save battery"))
    _t("save power", False, _is_save_intent("save power"))
    _t("save energy", False, _is_save_intent("save energy"))

    # ---- edge: keep without a companion noun is NOT save intent ----
    _t("keep talking", False, _is_save_intent("keep talking"))

    print("\nall passed")


if __name__ == "__main__":
    main()