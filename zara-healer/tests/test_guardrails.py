"""guardrails + ledger — the refusals that make unattended writing survivable.

Every test here is a thing the healer must NOT do. They are cheap and there
are a lot of them on purpose: this is the only layer standing between a
model's proposal and Owner's live bot.
"""
import time

import pytest

import guardrails as G
from ledger import Ledger


@pytest.fixture
def led(tmp_path):
    return Ledger(str(tmp_path / "ledger.json"))


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ("ZARA_HEALER", "ZARA_HEALER_MODE", "ZARA_HEALER_MAX_PER_DAY",
              "ZARA_HEALER_QUIET_START", "ZARA_HEALER_QUIET_END"):
        monkeypatch.delenv(k, raising=False)


# ── paths it may never write ──────────────────────────────────────────────
@pytest.mark.parametrize("p", [
    ".agent_env",                       # every secret, and gitignored
    "files/.agent_env",
    "zara-healer/guardrails.py",        # itself
    "tests/conftest.py",                # its own side-effect rails
    ".git/config",
    ".venv/lib/x.py",
    "gateway/gateway.py.bak-outcomes-20260824",
    "../../etc/passwd",
])
def test_forbidden_paths_are_refused(p):
    ok, why = G.path_allowed(p)
    assert not ok, p
    assert why


@pytest.mark.parametrize("p", [
    "gateway/gateway.py", "agents/subagent_base.py",
    "cron/reminders.py", "tests/test_outcomes.py",
])
def test_ordinary_source_paths_are_allowed(p):
    ok, why = G.path_allowed(p)
    assert ok, why


def test_absolute_paths_outside_the_repo_are_refused():
    ok, _ = G.path_allowed("/etc/passwd")
    assert not ok


def test_empty_path_is_refused():
    assert not G.path_allowed("")[0]


# ── separation of powers ──────────────────────────────────────────────────
def test_the_fixer_may_not_edit_the_reproduction():
    """The cheapest path to a green test is editing the test. self_fix.py's
    prompt already says not to; a prompt is the weakest layer, so it is
    enforced here."""
    ok, why = G.reproduction_path_allowed(
        "tests/test_healer_repro_empty_briefing.py",
        "tests/test_healer_repro_empty_briefing.py")
    assert not ok and "reproduction" in why


def test_the_fixer_may_edit_other_tests():
    assert G.reproduction_path_allowed(
        "tests/test_outcomes.py", "tests/test_repro_x.py")[0]


# ── branches ──────────────────────────────────────────────────────────────
@pytest.mark.parametrize("b", ["main", "master", "pi-sync-2026-08-18", "", None,
                               "selfheal/../main"])
def test_only_selfheal_branches_are_allowed(b):
    assert not G.branch_allowed(b)[0]


def test_a_selfheal_branch_is_allowed():
    assert G.branch_allowed("selfheal/20260825-empty_briefing")[0]


# ── the kill switch outranks everything ───────────────────────────────────
def test_disabled_by_default(led):
    assert not G.can_apply(led, "sig", now_hour=3)[0]


def test_kill_switch_beats_every_other_condition(monkeypatch, led):
    monkeypatch.setenv("ZARA_HEALER", "0")
    monkeypatch.setenv("ZARA_HEALER_MODE", "apply")
    ok, why = G.can_apply(led, "sig", now_hour=3)
    assert not ok and "off" in why


def test_shadow_mode_never_writes(monkeypatch, led):
    monkeypatch.setenv("ZARA_HEALER", "1")          # on, but shadow
    ok, why = G.can_apply(led, "sig", now_hour=3)
    assert not ok and "shadow" in why


def test_mode_defaults_to_shadow_even_if_garbage(monkeypatch):
    monkeypatch.setenv("ZARA_HEALER_MODE", "yolo")
    assert G.mode() == "shadow"


# ── rate limits and the breaker ───────────────────────────────────────────
@pytest.fixture
def armed(monkeypatch):
    monkeypatch.setenv("ZARA_HEALER", "1")
    monkeypatch.setenv("ZARA_HEALER_MODE", "apply")


def test_applies_when_everything_is_clear(armed, led):
    ok, why = G.can_apply(led, "sig", now_hour=3)
    assert ok, why


def test_one_fix_in_flight(armed, led):
    led.start("other")
    ok, why = G.can_apply(led, "sig", now_hour=3)
    assert not ok and "in flight" in why


def test_daily_cap(armed, led, monkeypatch):
    monkeypatch.setenv("ZARA_HEALER_MAX_PER_DAY", "2")
    led.note_apply("a", "selfheal/a")
    led.note_apply("b", "selfheal/b")
    ok, why = G.can_apply(led, "c", now_hour=3)
    assert not ok and "daily cap" in why


def test_one_fix_per_signature_per_day(armed, led):
    led.note_apply("sig", "selfheal/sig")
    led.finish()
    ok, why = G.can_apply(led, "sig", now_hour=3)
    assert not ok and "already had a fix" in why


def test_circuit_breaker_trips_on_the_second_revert(armed, led):
    led.note_revert("sig", "smoke turn failed")
    assert G.can_apply(led, "other", now_hour=3)[0], "one revert must not stop it"
    led.note_revert("sig2", "suite went red")
    ok, why = G.can_apply(led, "other", now_hour=3)
    assert not ok and "circuit breaker" in why


def test_the_breaker_survives_a_healer_restart(armed, tmp_path):
    """Otherwise 'restart it and see' quietly defeats the safety net."""
    p = str(tmp_path / "l.json")
    a = Ledger(p)
    a.note_revert("x", "why")
    a.note_revert("y", "why")
    assert Ledger(p).tripped()


def test_a_corrupt_ledger_degrades_to_empty_not_to_crash(tmp_path):
    p = tmp_path / "l.json"
    p.write_text("{not json at all", encoding="utf-8")
    led = Ledger(str(p))
    assert led.applies_today() == 0
    assert led.tripped() is False


# ── quiet hours ───────────────────────────────────────────────────────────
def test_quiet_window_wraps_midnight():
    # default 09:00 -> 01:00
    assert G.quiet_now(10) and G.quiet_now(23) and G.quiet_now(0)
    assert not G.quiet_now(3) and not G.quiet_now(6)


def test_restarts_are_refused_during_quiet_hours(armed, led):
    ok, why = G.can_apply(led, "sig", now_hour=14)
    assert not ok and "quiet" in why


# ── escalation ────────────────────────────────────────────────────────────
def test_recurrence_after_a_fix_triggers_escalation(led):
    led.note_detection("sig")
    led.note_apply("sig", "selfheal/sig")
    assert not led.should_escalate("sig"), "no recurrence yet"
    time.sleep(0.01)
    led.note_detection("sig")                       # fired again AFTER the fix
    assert led.should_escalate("sig")


def test_escalation_happens_once(led):
    led.note_detection("sig")
    led.note_apply("sig", "selfheal/sig")
    time.sleep(0.01)
    led.note_detection("sig")
    led.mark_escalated("sig")
    assert not led.should_escalate("sig")


def test_a_signature_never_fixed_does_not_escalate(led):
    for _ in range(5):
        led.note_detection("sig")
    assert not led.should_escalate("sig")


# ── digest ────────────────────────────────────────────────────────────────
def test_digest_names_applies_reverts_and_the_breaker(led):
    led.note_apply("empty_briefing", "selfheal/eb")
    led.note_revert("work_turn_no_tools", "smoke turn returned tools=0")
    led.note_revert("x", "suite red")
    d = led.digest()
    assert "empty_briefing" in d and "selfheal/eb" in d
    assert "smoke turn" in d
    assert "TRIPPED" in d
