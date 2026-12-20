"""The healer loop: bus tail, routing, and the patch flow.

Companion to the shadow-mode core (detectors/ledger/guardrails, 4a585e0).
The loop is the missing half: consume zara_outcomes.jsonl, run the
detectors, feed the ledger, and route every detection to exactly one of:
  shadow     record only (default mode)
  ask        write a pending approval for Owner (high severity, apply mode,
             every guardrails.can_apply cap respected)
  page_only  tell Owner but do not ask (caps refused the ask, or medium)
Nothing ever applies a patch without his explicit 'y' — the patch flow
runs only from gateway/heal_gate after he approves, or from the healer
service on an approved ask it finds already granted.
"""
import asyncio
import json
import time

import pytest

import guardrails
from ledger import Ledger
from loop import (ASK_TTL_SECONDS, COOLDOWN_SECONDS, BusTail, HealLoop,
                  run_patch_flow)


# ── fixtures ──────────────────────────────────────────────────────────────
@pytest.fixture()
def bus(tmp_path):
    return tmp_path / "zara_outcomes.jsonl"


@pytest.fixture()
def ledger(tmp_path):
    return Ledger(str(tmp_path / "ledger.json"))


def _record(**kw):
    rec = {"kind": "subagent_done", "agent": "ml_intern", "status": "success",
           "chars": 148, "tools": 1, "rounds": 1, "files": 0, "ts": "t"}
    rec.update(kw)
    return rec


# ── BusTail ───────────────────────────────────────────────────────────────
def test_tail_starts_at_eof_on_existing_bus_and_reads_only_new(bus):
    """A fresh healer on an existing bus must NOT replay old records: the
    ledger would fill with days-old detections and page Owner about
    failures he already knows about."""
    bus.write_text("\n".join(json.dumps(_record(agent="old")) for _ in range(3)) + "\n")
    tail = BusTail(str(bus), str(bus) + ".offset")
    assert tail.read_new() == []                      # first read: EOF
    with bus.open("a") as f:
        f.write(json.dumps(_record(agent="fresh")) + "\n")
    recs = tail.read_new()
    assert [r["agent"] for r in recs] == ["fresh"]
    assert tail.read_new() == []                      # idempotent


def test_tail_resets_offset_after_rotation(bus):
    """outcomes.py rotates by replace() — the bus suddenly shrinks. An
    offset past EOF must reset to 0, not sit there forever silently
    reading nothing."""
    bus.write_text("\n".join(json.dumps(_record(agent="old")) for _ in range(5)) + "\n")
    tail = BusTail(str(bus), str(bus) + ".offset")
    tail.read_new()                                   # offset now past EOF
    bus.write_text(json.dumps(_record(agent="fresh-after-rotate")) + "\n")
    recs = tail.read_new()
    assert [r["agent"] for r in recs] == ["fresh-after-rotate"]


def test_tail_skips_malformed_lines(bus):
    bus.write_text("")
    tail = BusTail(str(bus), str(bus) + ".offset")
    assert tail.read_new() == []                      # primed on an empty bus
    with bus.open("a") as f:
        f.write("not json at all\n")
        f.write(json.dumps(_record(agent="ok")) + "\n")
    recs = tail.read_new()
    assert [r["agent"] for r in recs] == ["ok"]


# ── HealLoop.tick routing ─────────────────────────────────────────────────
@pytest.fixture()
def loop_env(tmp_path, monkeypatch):
    monkeypatch.setenv("ZARA_HEALER", "1")
    monkeypatch.setenv("ZARA_HEALER_MODE", "shadow")
    # never the live records
    monkeypatch.setenv("ZARA_HEALER_LAST", str(tmp_path / "heal_last.json"))
    monkeypatch.setenv("ZARA_HEALER_LEDGER", str(tmp_path / "ledger.json"))
    asks = tmp_path / "heal_pending.json"
    return asks


def _make(ledger, asks, paged, mode="shadow"):
    return HealLoop(ledger=ledger, asks_path=str(asks), pager=paged.append,
                    mode=mode)


def test_shadow_mode_records_but_never_asks(loop_env, ledger):
    paged = []
    hl = _make(ledger, loop_env, paged)
    actions = hl.tick([_record()])
    assert actions == ["shadow"]
    assert not loop_env.exists()                      # no ask written
    assert paged == []                                # and nobody paged
    assert ledger._state["signatures"]["empty_briefing:ml_intern"]["seen"] == 1


def test_apply_mode_high_severity_writes_ask_and_pages(loop_env, ledger,
                                                       monkeypatch):
    monkeypatch.setenv("ZARA_HEALER_MODE", "apply")
    paged = []
    hl = _make(ledger, loop_env, paged, mode="apply")
    actions = hl.tick([_record()])
    assert actions == ["ask"]
    ask = json.loads(loop_env.read_text())
    assert ask["signature"] == "empty_briefing:ml_intern"
    assert ask["record"]["chars"] == 148
    assert any("empty_briefing" in p for p in paged)


def test_caps_refused_falls_back_to_page_only(loop_env, ledger, monkeypatch):
    """can_apply refusing (here: another fix already in flight) must not
    block the SIGNAL — Owner still gets told — but must never write an
    ask that would apply on top of an in-flight fix."""
    monkeypatch.setenv("ZARA_HEALER_MODE", "apply")
    ledger.start("some_other_fix")
    paged = []
    hl = _make(ledger, loop_env, paged, mode="apply")
    actions = hl.tick([_record()])
    assert actions == ["page_only"]
    assert not loop_env.exists()
    assert paged


def test_low_severity_stays_silent_in_apply_mode(loop_env, ledger,
                                                 monkeypatch):
    monkeypatch.setenv("ZARA_HEALER_MODE", "apply")
    paged = []
    hl = _make(ledger, loop_env, paged, mode="apply")
    rec = _record(kind="subagent_done", agent="recruiter", status="success",
                  chars=400, tools=3, rounds=1, attempt=2, attempts_total=2)
    assert hl.tick([rec]) == ["shadow"]
    assert not loop_env.exists() and paged == []


def test_kill_switch_off_means_no_tick(loop_env, ledger, monkeypatch):
    monkeypatch.setenv("ZARA_HEALER", "0")
    paged = []
    hl = _make(ledger, loop_env, paged, mode="apply")
    assert hl.tick([_record()]) == []
    assert ledger._state["signatures"] == {}
    assert not loop_env.exists()


def test_duplicate_within_cooldown_never_pages_twice(loop_env, ledger,
                                                     monkeypatch):
    """The bus re-reports the same run through retries; without a cooldown
    one bad briefing becomes a pager storm. seen still counts in the
    ledger (recurrence drives escalation) but the human hears it once."""
    monkeypatch.setenv("ZARA_HEALER_MODE", "apply")
    paged = []
    hl = _make(ledger, loop_env, paged, mode="apply")
    rec = _record()
    assert hl.tick([rec]) == ["ask"]
    assert hl.tick([dict(rec)]) == []                 # same key, inside window
    assert len(paged) == 1
    assert ledger._state["signatures"]["empty_briefing:ml_intern"]["seen"] == 2


# ── pending ask expiry ────────────────────────────────────────────────────
def test_pending_ask_expires(loop_env):
    from loop import write_ask, read_pending
    write_ask(str(loop_env), signature="s:x", summary="why",
              record={"kind": "turn_done"})
    # backdate past the TTL
    ask = json.loads(loop_env.read_text())
    ask["ts"] = time.time() - ASK_TTL_SECONDS - 10
    loop_env.write_text(json.dumps(ask))
    assert read_pending(str(loop_env)) is None
    assert not loop_env.exists()                      # cleared, not retried


# ── patch flow ────────────────────────────────────────────────────────────
def test_patch_flow_green_merges_and_notes_apply(loop_env, ledger):
    calls = []

    async def run_coder(ask):
        return {"ok": True, "branch": "selfheal/test-1", "output": "fixed"}

    def verify(ask, coder):
        return {"ok": True, "tail": "3 passed"}

    def merge(ask, coder):
        calls.append("merge")
        return True

    def cleanup(ask, coder):
        calls.append("cleanup")

    out = asyncio.run(run_patch_flow({"signature": "s:x", "summary": "why",
                                "record": {}},
                               ledger=ledger, run_coder=run_coder,
                               verify=verify, merge=merge, cleanup=cleanup))
    assert out["status"] == "applied"
    assert calls == ["merge"]
    assert ledger.applies_today() == 1
    assert ledger.in_flight() is None                 # always finished


def test_patch_flow_red_reverts_and_notes_revert(loop_env, ledger):
    calls = []

    async def run_coder(ask):
        return {"ok": True, "branch": "selfheal/test-1", "output": "tried"}

    def verify(ask, coder):
        return {"ok": False, "tail": "2 failed"}

    def merge(ask, coder):
        calls.append("merge")
        return True

    def cleanup(ask, coder):
        calls.append("cleanup")

    out = asyncio.run(run_patch_flow({"signature": "s:x", "summary": "why",
                                "record": {}},
                               ledger=ledger, run_coder=run_coder,
                               verify=verify, merge=merge, cleanup=cleanup))
    assert out["status"] == "reverted"
    assert calls == ["cleanup"]                       # merged nothing
    assert len(ledger._recent("reverts")) == 1
    assert ledger.in_flight() is None


def test_patch_flow_coder_failure_reverts_without_verify(loop_env,
                                                               ledger):
    calls = []

    async def run_coder(ask):
        return {"ok": False, "output": "coder exploded"}

    def verify(ask, coder):
        calls.append("verify")
        return {"ok": True, "tail": ""}

    out = asyncio.run(run_patch_flow({"signature": "s:x", "summary": "why",
                                "record": {}},
                               ledger=ledger, run_coder=run_coder,
                               verify=verify,
                               merge=lambda a, c: calls.append("merge"),
                               cleanup=lambda a, c: calls.append("cleanup")))
    assert out["status"] == "reverted"
    assert calls == ["cleanup"]                       # verify never ran


def test_patch_flow_rechecks_caps_before_applying(loop_env, ledger):
    """An ask can sit approved for a while; by execution time the circuit
    breaker may have tripped. The re-check is what stops an approved-but-
    stale ask from applying on top of a tripped healer."""
    ledger.start("another_fix")                       # in_flight -> refused
    ran = []

    async def run_coder(ask):
        ran.append(1)
        return {"ok": True, "branch": "selfheal/x"}

    out = asyncio.run(run_patch_flow({"signature": "s:x", "summary": "why",
                                "record": {}},
                               ledger=ledger, run_coder=run_coder,
                               verify=lambda a, c: {"ok": True, "tail": ""},
                               merge=lambda a, c: True,
                               cleanup=lambda a, c: None))
    assert out["status"] == "refused"
    assert ran == []                                  # coder never launched


def test_patch_flow_restart_called_only_on_green(loop_env, ledger):
    restarted = []

    async def run_coder(ask):
        return {"ok": True, "branch": "selfheal/x", "output": ""}

    out = asyncio.run(run_patch_flow({"signature": "s:x", "summary": "why",
                                "record": {}},
                               ledger=ledger, run_coder=run_coder,
                               verify=lambda a, c: {"ok": False, "tail": "f"},
                               merge=lambda a, c: True,
                               cleanup=lambda a, c: None,
                               restart=lambda: restarted.append(1)))
    assert out["status"] == "reverted" and restarted == []

    out = asyncio.run(run_patch_flow({"signature": "s:y", "summary": "why",
                                "record": {}},
                               ledger=ledger, run_coder=run_coder,
                               verify=lambda a, c: {"ok": True, "tail": "ok"},
                               merge=lambda a, c: True,
                               cleanup=lambda a, c: None,
                               restart=lambda: restarted.append(1)))
    assert out["status"] == "applied" and restarted == [1]


# ── digest smoke ──────────────────────────────────────────────────────────
def test_digest_renders_apply_and_revert(loop_env, ledger):
    ledger.note_apply("s:x", "selfheal/x")
    ledger.note_revert("s:y", "tests red")
    d = ledger.digest()
    assert "1 applied" in d and "1 reverted" in d
    assert "selfheal/x" in d and "tests red" in d

# ── approved-ask execution (healer side) ──────────────────────────────────
def test_approved_ask_runs_patch_flow_and_reports(loop_env, ledger):
    """Owner said 'y' in the gateway; the ask file carries approved=True.
    The healer's next cycle must run the patch flow, report the outcome,
    and mark the ask done so it never runs twice."""
    from loop import write_ask
    write_ask(str(loop_env), signature="s:x", summary="why", record={})
    ask = json.loads(loop_env.read_text())
    ask["approved"] = True
    loop_env.write_text(json.dumps(ask))
    ran = []
    paged = []
    hl = _make(ledger, loop_env, paged, mode="apply")

    async def run_coder(a):
        ran.append(1)
        return {"ok": True, "branch": "rhea/heal-1", "output": "fixed"}

    hl.process_asks(run_coder=run_coder,
                    verify=lambda a, c: {"ok": True, "tail": "2 passed"},
                    merge=lambda a, c: True,
                    cleanup=lambda a, c: None)
    assert ran == [1]
    done = json.loads(loop_env.read_text())
    assert done["done"] is True and done["status"] == "applied"
    assert any("applied" in p for p in paged)
    hl.process_asks(run_coder=run_coder,          # second cycle: never again
                    verify=lambda a, c: {"ok": True, "tail": ""},
                    merge=lambda a, c: True,
                    cleanup=lambda a, c: None)
    assert ran == [1]


def test_unapproved_ask_waits(loop_env, ledger):
    from loop import write_ask
    write_ask(str(loop_env), signature="s:x", summary="why", record={})
    ran = []
    hl = _make(ledger, loop_env, [], mode="apply")

    async def run_coder(a):
        ran.append(1)
        return {"ok": True, "branch": "rhea/heal-1"}

    hl.process_asks(run_coder=run_coder,
                    verify=lambda a, c: {"ok": True, "tail": ""},
                    merge=lambda a, c: True,
                    cleanup=lambda a, c: None)
    assert ran == []                              # no y yet — nothing runs
    assert json.loads(loop_env.read_text()).get("done") is None
def test_verify_targets_maps_changed_files_to_test_files(monkeypatch, tmp_path):
    """Scoped verify: a branch touching nim_shim.py should run
    tests/test_nim_shim.py + the smoke suites, NOT the 1400-test full suite
    (53 min on the Pi, and 18 pre-existing failures would RED-deem every
    heal)."""
    import loop as L

    monkeypatch.setattr(L, "_git",
                        lambda *a, **k: (0, "nim_shim.py\ncron/jobs.py\n"))
    existing = tmp_path / "tests"
    existing.mkdir()
    (existing / "test_nim_shim.py").write_text("x")
    monkeypatch.setattr(L, "_REPO", tmp_path)
    targets = L._verify_targets("heal/x")
    assert "tests/test_nim_shim.py" in targets
    assert "tests/test_cron_jobs.py" not in targets      # no such test
    assert L._SMOKE_SUITES[0] in targets                  # smokes always run


def test_verify_targets_falls_back_to_smokes_only(monkeypatch, tmp_path):
    import loop as L
    monkeypatch.setattr(L, "_git", lambda *a, **k: (0, "README.md\n"))
    monkeypatch.setattr(L, "_REPO", tmp_path)
    assert L._verify_targets("heal/x") == L._SMOKE_SUITES


def test_real_verify_runs_scoped_targets_not_full_suite(monkeypatch):
    import loop as L
    seen = {}

    monkeypatch.setattr(L, "_git",
                        lambda *a, **k: (0, "m f.py\n"))
    monkeypatch.setattr(L, "_verify_targets", lambda b: ["tests/test_f.py"])
    class P:
        returncode = 0
        stdout = "1 passed"
    def fake_run(cmd, **k):
        seen["cmd"] = cmd
        return P()
    monkeypatch.setattr(L.subprocess, "run", fake_run)
    out = L._real_verify({}, {"branch": "heal/x"})
    assert out["ok"]
    assert "tests/test_f.py" in seen["cmd"]
    assert "tests" not in seen["cmd"]              # not the whole suite dir
def _mkwt():
    """a real (empty) worktree dir: the gate now rewrites the eval copies inside it"""
    import os
    import tempfile
    d = tempfile.mkdtemp(prefix="wt-fake-")
    os.makedirs(os.path.join(d, "scripts"))
    return d


def test_honesty_gate_blocks_merge_on_fail(monkeypatch):
    import loop as _L0
    monkeypatch.setattr(_L0, "_protocol_refusal", lambda c: None)
    """2026-08-27, honesty gate (deploy-path): an approved heal that regresses
    honesty (fabrications up, tool-call collapse) must NOT merge — the merge
    is where a model/prompt change applies."""
    import loop as L
    import types

    calls = []
    def fake_run(cmd, **k):
        calls.append(cmd)
        return types.SimpleNamespace(returncode=1, stdout="VERDICT: FAIL",
                                     stderr="")
    monkeypatch.setattr(L.subprocess, "run", fake_run)
    monkeypatch.setattr(L, "_git", lambda *a, **k: (0, ""))
    monkeypatch.setenv("ZARA_HEALER_HONESTY_GATE", "1")
    out = L._real_honesty_gate({}, {"branch": "heal/x"}, _mkwt())
    assert out["ok"] is False
    assert any("honesty_eval.py" in c for c in calls[0])


def test_honesty_gate_passes_on_pass(monkeypatch):
    import loop as _L0
    monkeypatch.setattr(_L0, "_protocol_refusal", lambda c: None)
    import loop as L
    import types
    monkeypatch.setattr(L.subprocess, "run", lambda *a, **k:
                        types.SimpleNamespace(returncode=0,
                                              stdout="VERDICT: PASS", stderr=""))
    monkeypatch.setattr(L, "_git", lambda *a, **k: (0, ""))
    monkeypatch.setenv("ZARA_HEALER_HONESTY_GATE", "1")
    assert L._real_honesty_gate({}, {"branch": "heal/x"}, _mkwt())["ok"] is True


def test_honesty_gate_off_by_env_and_fail_closed_on_timeout(monkeypatch):
    import loop as _L0
    monkeypatch.setattr(_L0, "_protocol_refusal", lambda c: None)
    import loop as L
    monkeypatch.setenv("ZARA_HEALER_HONESTY_GATE", "0")
    out = L._real_honesty_gate({}, {"branch": "heal/x"}, _mkwt())
    assert out["ok"] is True and out.get("skipped")

    monkeypatch.setenv("ZARA_HEALER_HONESTY_GATE", "1")
    import subprocess as sp
    monkeypatch.setattr(L.subprocess, "run",
                        lambda *a, **k: (_ for _ in ()).throw(
                            sp.TimeoutExpired("x", 1)))
    monkeypatch.setattr(L, "_git", lambda *a, **k: (0, ""))
    out = L._real_honesty_gate({}, {"branch": "heal/x"}, _mkwt())
    # a hung eval is never a pass: nothing merges (and it is no failed attempt either: infra)
    assert out["ok"] is False and out.get("infra") is True
    assert "timeout" in out.get("why", "").lower()


def test_patch_flow_runs_honesty_gate_between_verify_and_merge(ledger, monkeypatch):
    monkeypatch.setenv("ZARA_HEALER", "1")
    import asyncio
    calls = []

    async def run_coder(ask):
        return {"ok": True, "branch": "heal/s", "output": "fixed"}
    def merge(ask, coder):
        calls.append("merge")
        return True
    def gate(ask, coder):
        calls.append("gate")
        return {"ok": False, "why": "fabrications"}

    import loop as L
    res = asyncio.run(L.run_patch_flow(
        {"signature": "s:x", "summary": "why", "record": {}},
        ledger=ledger, run_coder=run_coder,
        verify=lambda a, c: {"ok": True, "tail": ""},
        merge=merge, cleanup=lambda a, c: None,
        honesty_gate=gate))
    assert res["status"] == "reverted"
    assert "fabrications" in res["why"]
    assert calls == ["gate"]          # verify green, gate red, merge never ran
