"""test_autonomy.py — Zara's self-directed agency loop (bounded).

Covers the safety rails + intentions, NOT a live model call:
  - run_autonomy_tick is a no-op unless ZARA_AUTONOMY=1,
  - skips on quiet hours / no gateway,
  - cooldown gates a second tick within the window,
  - intentions read/append round-trips,
  - _looks_like_action distinguishes real actions from idle introspection.

Run:  python tests/test_autonomy.py
"""
from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import core.autonomy as autonomy


def _isolate(tmp: Path):
    """Point the intentions + stamp files at a tmp dir."""
    autonomy._INTENTIONS_PATH = tmp / "intentions.md"
    autonomy._STAMP_PATH = tmp / "stamp"
    autonomy._LOG_PATH = tmp / "autonomy_log.jsonl"
    # autonomy honours the proactive off-switch; tests that exercise the
    # tick need it ON regardless of the persisted live state on the box.
    try:
        import core.config as _cfg
        _cfg.PROACTIVE_ENABLED = True
    except Exception:
        pass


# ── intentions ──────────────────────────────────────────────────────


def test_intentions_roundtrip():
    _isolate(Path(tempfile.mkdtemp()))
    assert autonomy.read_intentions() == ""
    assert autonomy.add_intention("check the deploy on Thursday") is True
    got = autonomy.read_intentions()
    assert "check the deploy on Thursday" in got
    assert autonomy.add_intention("") is False  # empty ignored


# ── gating ──────────────────────────────────────────────────────────


def test_disabled_by_default():
    os.environ.pop("ZARA_AUTONOMY", None)
    out = asyncio.run(autonomy.run_autonomy_tick(MagicMock()))
    assert "disabled" in out


def test_skips_without_gateway():
    os.environ["ZARA_AUTONOMY"] = "1"
    try:
        out = asyncio.run(autonomy.run_autonomy_tick(None))
        assert "no gateway" in out
    finally:
        os.environ["ZARA_AUTONOMY"] = "0"


def test_cooldown_blocks_second_tick(monkeypatch=None):
    _isolate(Path(tempfile.mkdtemp()))
    os.environ["ZARA_AUTONOMY"] = "1"
    os.environ["ZARA_AUTONOMY_COOLDOWN_H"] = "3"

    # Force non-quiet hours by patching the helper.
    autonomy._is_quiet_hours = lambda: False

    # A fake gateway whose loop records calls. The first tick ACTS (a
    # send_message tool call) → it consumes the cooldown.
    gw = MagicMock()
    gw.session_for = MagicMock(return_value=_FakeSession())
    fake_result = MagicMock(assistant_text="checked in with Owner",
                            tool_calls=[{"name": "send_message", "status": "ok"}])
    gw.loop = MagicMock()
    gw.loop.run_turn = AsyncMock(return_value=fake_result)

    try:
        out1 = asyncio.run(autonomy.run_autonomy_tick(gw))
        assert out1.startswith("acted=True"), out1
        # second tick immediately → cooldown (the acting tick locked it)
        out2 = asyncio.run(autonomy.run_autonomy_tick(gw))
        assert "cooldown" in out2, out2
        assert gw.loop.run_turn.await_count == 1  # only the first ran
    finally:
        os.environ["ZARA_AUTONOMY"] = "0"


def test_idle_tick_does_not_burn_cooldown():
    """An idle reflection (no real action) must NOT consume the cooldown —
    she keeps getting fresh chances every tick until she actually acts."""
    _isolate(Path(tempfile.mkdtemp()))
    os.environ["ZARA_AUTONOMY"] = "1"
    os.environ["ZARA_AUTONOMY_COOLDOWN_H"] = "3"
    autonomy._is_quiet_hours = lambda: False

    gw = MagicMock()
    gw.session_for = MagicMock(return_value=_FakeSession())
    idle_result = MagicMock(assistant_text="staying idle, nothing pressing",
                            tool_calls=[])
    gw.loop = MagicMock()
    gw.loop.run_turn = AsyncMock(return_value=idle_result)

    try:
        out1 = asyncio.run(autonomy.run_autonomy_tick(gw))
        assert out1.startswith("acted=False"), out1
        # second tick should ALSO run (idle didn't lock her out)
        out2 = asyncio.run(autonomy.run_autonomy_tick(gw))
        assert out2.startswith("acted=False"), out2
        assert gw.loop.run_turn.await_count == 2  # both ran, no cooldown
    finally:
        os.environ["ZARA_AUTONOMY"] = "0"


class _FakeSession:
    def __init__(self):
        self.system_extras = {}
    def set_extra(self, k, v):
        self.system_extras[k] = v


# ── action detection ────────────────────────────────────────────────


def test_looks_like_action_true_on_send():
    r = MagicMock(tool_calls=[{"name": "send_message", "status": "ok"}])
    assert autonomy._looks_like_action(r) is True


def test_looks_like_action_false_on_pure_read():
    r = MagicMock(tool_calls=[{"name": "read_intentions"}, {"name": "recall_facts"}])
    assert autonomy._looks_like_action(r) is False


def test_looks_like_action_false_when_no_tools():
    r = MagicMock(tool_calls=[])
    assert autonomy._looks_like_action(r) is False


def _run_all():
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {e!r}")
    print(f"\n{'ALL GREEN' if fails == 0 else f'{fails} FAILURES'}")
    return fails


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)


def test_proactive_off_runs_quietly_with_no_sending_tools():
    """Proactive off silences her but keeps the work going, on tools that
    cannot reach anyone."""
    import core.config as _cfg
    tmp = Path(tempfile.mkdtemp())
    _isolate(tmp)
    _cfg.PROACTIVE_ENABLED = False
    os.environ["ZARA_AUTONOMY"] = "1"
    autonomy._is_quiet_hours = lambda: False
    gw = MagicMock()
    gw.loop = MagicMock()
    gw.loop.run_turn = AsyncMock(return_value=MagicMock(
        assistant_text="saved a report",
        tool_calls=[{"name": "save_report", "status": "ok"}]))
    try:
        out = asyncio.run(autonomy.run_autonomy_tick(gw))
        assert out.startswith("acted=True"), out
        ctx = gw.loop.run_turn.await_args.kwargs["ctx"]
        allowed = ctx.extras["tool_allowlist"]
        assert "save_report" in allowed
        assert "run_command" in allowed and "read_file" in allowed and "run_agent" in allowed
        for name in ("send_message", "write_file", "edit_file",
                     "set_proactive", "schedule_agent_task", "shorts_post"):
            assert name not in allowed
        assert (tmp / "autonomy_log.jsonl").exists()
        gw.session_for.assert_not_called()
    finally:
        _cfg.PROACTIVE_ENABLED = True
        os.environ["ZARA_AUTONOMY"] = "0"


def test_blocked_tool_never_runs():
    from gateway.agent_loop import AgentLoop
    from gateway.skill import CallContext
    called = []
    skill = MagicMock()
    skill.call = AsyncMock(side_effect=lambda *a: called.append(1))
    loop = AgentLoop.__new__(AgentLoop)
    loop.registry = MagicMock()
    loop.registry.get = MagicMock(return_value=skill)
    call = MagicMock()
    call.name = "send_message"
    ctx = CallContext(extras={"tool_allowlist": frozenset({"save_report"})})
    out = asyncio.run(loop._execute(call, ctx))
    assert out.startswith("[blocked]")
    assert called == []


def test_save_report_writes_to_the_vault_folder():
    tmp = Path(tempfile.mkdtemp())
    autonomy._REPORTS_DIR = tmp / "Zara"
    assert autonomy.save_report("", "x").startswith("[error]")
    out = autonomy.save_report("LinkedIn / watch!", "body")
    files = list((tmp / "Zara").glob("*linkedin-watch.md"))
    assert len(files) == 1 and "body" in files[0].read_text()
    assert files[0].name in out


# ── save_report: unattended placeholder vs real-run gating ──────────────

def _save_report(tmp, title="Daily Defence Brief", body="Report body with enough meaningful content here — over fifty characters now.",
                 tools_ok=0, report_saved=False, evidence=""):
    """Build the extras dict an unattended run passes to save_report."""
    autonomy._REPORTS_DIR = tmp / "Zara"
    extras = {
        "tool_allowlist": frozenset({"reach_search", "reach_read", "save_report"}),
        "tools_ok": tools_ok,
        "report_saved": report_saved,
        "evidence": evidence,
        "failed_args": [],
    }
    return autonomy.save_report(title, body, extras), extras


def test_first_save_report_is_accepted_without_tools_ok():
    """The first placeholder save_report (no tool results yet) must be
    accepted — that's the whole point of saving early."""
    tmp = Path(tempfile.mkdtemp())
    out, extras = _save_report(tmp, tools_ok=0, report_saved=False)
    assert out.startswith("saved to vault:"), out
    files = list((tmp / "Zara").glob("*.md"))
    assert len(files) == 1
    assert "Report body with enough meaningful content" in files[0].read_text()
    # extras gets report_saved set so the real save_report can overwrite it
    assert extras.get("report_saved") is True
    assert list((tmp / "Zara").glob("*.md"))[0].exists()


def test_second_save_report_without_tools_ok_is_refused():
    """After the placeholder is saved, another save_report with no tool
    results must be refused — you can't just keep saving placeholders."""
    tmp = Path(tempfile.mkdtemp())
    out1, extras = _save_report(tmp, tools_ok=0, report_saved=False)
    assert out1.startswith("saved to vault:"), out1
    # Reuse the SAME extras dict — that's how it works in the real run
    out2 = autonomy.save_report("Daily Defence Brief", "Still nothing real yet — over fifty characters now.",
                                {**extras, "tools_ok": 0, "report_saved": True})
    assert out2.startswith("[refused]"), out2
    assert "no tool returned anything" in out2


def test_save_report_with_tools_ok_passes():
    """A save_report after a real tool result is accepted (placeholder body
    still passes since evidence check is lenient for placeholder-ish content)."""
    tmp = Path(tempfile.mkdtemp())
    out = _save_report(tmp, tools_ok=1, report_saved=False,
                       evidence="fetching news headlines... Report body with enough meaningful content here — over fifty characters now.")[0]
    assert out.startswith("saved to vault:"), out


def test_placeholder_placeholder_below_min_body_is_refused():
    """Even the first placeholder save_report needs >= 50 meaningful chars."""
    tmp = Path(tempfile.mkdtemp())
    out = _save_report(tmp, body="too short")[0]
    assert out.startswith("[refused]"), out


def test_self_fix_is_limited_to_one_a_day():
    import json as _json
    import time as _time
    tmp = Path(tempfile.mkdtemp())
    autonomy._LOG_PATH = tmp / "log.jsonl"
    assert autonomy._self_fix_used_today() is False
    autonomy._LOG_PATH.write_text(_json.dumps({"at": int(_time.time()), "tools": ["self_fix"]}) + "\n")
    assert autonomy._self_fix_used_today() is True
    autonomy._LOG_PATH.write_text(_json.dumps({"at": 1000, "tools": ["self_fix"]}) + "\n")
    assert autonomy._self_fix_used_today() is False


def test_autonomy_model_override_default():
    src = open(__file__.replace("tests/test_autonomy.py", "core/autonomy.py")).read()
    assert "ZARA_AUTONOMY_MODEL" in src and "session.model_override" in src
