"""Tests for the self-heal CI pieces: gates, healer ask handling, CI bridge, prune, shim tool specs."""
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "zara-healer", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import loop            # noqa: E402  (zara-healer/loop.py)
import zara_ci_heal    # noqa: E402  (scripts/zara_ci_heal.py)
from ledger import Ledger  # noqa: E402  (zara-healer/ledger.py)


# ---- gate wrapper -------------------------------------------------------
def test_honesty_fail_open_does_not_skip_coder_gate(monkeypatch):
    calls = []
    monkeypatch.setattr(loop, "_protocol_refusal", lambda c: None)
    monkeypatch.setattr(loop, "_honesty_gate_inner",
                        lambda a, c, w="": {"ok": True, "why": "kill switch", "skipped": True})
    monkeypatch.setattr(loop, "_coder_gate_step",
                        lambda c, w="", model="": (calls.append(1) or {"ok": False, "why": "red"}))
    r = loop._real_honesty_gate({"record": {"eval": "coder"}}, {"branch": "b"})
    assert r["ok"] is False and calls
    calls.clear()
    r = loop._real_honesty_gate({"record": {"eval": "honesty"}}, {"branch": "b"})
    assert r["ok"] is True and not calls


def test_coder_gate_grades_with_the_model_the_eval_failed_on(monkeypatch):
    seen = []
    monkeypatch.setattr(loop, "_protocol_refusal", lambda c: None)
    monkeypatch.setattr(loop, "_honesty_gate_inner", lambda a, c, w="": {"ok": True})
    monkeypatch.setattr(loop, "_coder_eval_gate_run",
                        lambda wt, model="": (seen.append(model) or {"ok": True, "why": ""}))
    ask = {"record": {"eval": "coder", "results": {"model": "vendor/model-1.2"}}}
    assert loop._real_honesty_gate(ask, {"branch": "b"}, "wt")["ok"] is True
    bad = {"record": {"eval": "coder", "results": {"model": "x; rm -rf /"}}}
    loop._real_honesty_gate(bad, {"branch": "b"}, "wt")
    assert seen == ["vendor/model-1.2", ""]            # a bad name falls back to the default


def test_protocol_edit_is_refused(monkeypatch):
    seen = []
    monkeypatch.setattr(loop, "_git", lambda *a, **k: (seen.append(a) or (0, "M\tprotocol/parse.py\nM\tcore/x.py")))
    r = loop._protocol_refusal({"branch": "b"})
    assert r and r["ok"] is False and "protocol/parse.py" in r["why"]
    assert r["human"] is True          # needs a person: must not count as a failed attempt
    assert "--no-renames" in seen[0]   # a move out of protocol/ must still list the old path
    monkeypatch.setattr(loop, "_git", lambda *a, **k: (0, "M\tcore/x.py"))
    assert loop._protocol_refusal({"branch": "b"}) is None
    r = loop._protocol_refusal({"branch": ""})
    assert r["ok"] is False and r.get("infra") is True


def test_new_files_next_to_the_eval_scripts_are_refused(monkeypatch):
    monkeypatch.setattr(loop, "_git", lambda *a, **k: (0, "M\tscripts/other.py\nA\tscripts/requests.py"))
    r = loop._protocol_refusal({"branch": "b"})
    assert r and r["human"] is True and "scripts/requests.py" in r["why"]
    monkeypatch.setattr(loop, "_git", lambda *a, **k: (0, "M\tscripts/other.py\nA\ttests/test_new.py"))
    assert loop._protocol_refusal({"branch": "b"}) is None      # editing is fine, tests are fine


@pytest.mark.parametrize("first", ["coder eval gate: REGRESSION x", "coder eval gate: None "])
def test_coder_gate_reruns_once(monkeypatch, first):
    seq = [{"ok": False, "why": first}, {"ok": True, "why": ""}]
    monkeypatch.setattr(loop, "_coder_eval_gate_run", lambda wt, model="": seq.pop(0))
    assert loop._coder_eval_gate("w")["ok"] is True
    seq[:] = [{"ok": False, "why": first}, {"ok": False, "why": first}]
    assert loop._coder_eval_gate("w")["ok"] is False and not seq


def test_coder_gate_hard_refusal_not_rerun_and_errors_fail_closed(monkeypatch):
    seq = [{"ok": False, "why": "coder eval gate: scripts/ is a symlink"}]
    monkeypatch.setattr(loop, "_coder_eval_gate_run", lambda wt, model="": seq.pop(0))
    assert loop._coder_eval_gate("w")["ok"] is False and not seq

    def boom(wt, model=""):
        raise OSError("disk")
    monkeypatch.setattr(loop, "_coder_eval_gate_run", boom)
    r = loop._coder_eval_gate("w")
    assert r["ok"] is False and r.get("infra") is True


# ---- the gate runners against a fake repo -------------------------------
def _fake_repo(tmp_path, monkeypatch, coder_body="", honesty_body=""):
    repo = tmp_path / "main"
    (repo / "scripts").mkdir(parents=True)
    (repo / ".venv" / "bin").mkdir(parents=True)
    py = repo / ".venv" / "bin" / "python"
    py.write_text('#!/bin/sh\nexec "%s" "$@"\n' % sys.executable)
    py.chmod(0o755)
    marker = 'REPO = "/opt/zara"\n'
    (repo / "scripts" / "coder_eval.py").write_text(marker + coder_body)
    (repo / "scripts" / "honesty_eval.py").write_text(marker + honesty_body)
    wt = tmp_path / "wt"
    (wt / "scripts").mkdir(parents=True)
    monkeypatch.setattr(loop, "_REPO", repo)
    return repo, wt


CODER_PASS = (
    "import json, os\n"
    "json.dump({'status': 'PASS', 'repo': REPO, 'model': os.environ.get('CODING_MODEL'),\n"
    "           'leak': sorted(k for k in os.environ if 'SECRET' in k or 'TOKEN' in k),\n"
    "           'webhook': os.environ.get('WEBHOOK_PORT')}, open(os.environ['CODER_EVAL_RESULTS'], 'w'))\n")


def test_coder_gate_run_repoints_scrubs_and_reads_status(tmp_path, monkeypatch):
    _, wt = _fake_repo(tmp_path, monkeypatch, coder_body=CODER_PASS)
    monkeypatch.setenv("SOME_SECRET", "x")
    monkeypatch.setenv("BOT_TOKEN", "y")
    r = loop._coder_eval_gate_run(str(wt), "vendor/m-1")
    assert r["ok"] is True
    res = json.loads((wt / ".coder_eval_gate_results.json").read_text())
    assert res["repo"] == str(wt)                       # graded the branch, not the main tree
    assert res["leak"] == [] and res["webhook"] == ""   # no secrets, no live gateway
    assert res["model"] == "vendor/m-1"


def test_coder_gate_run_ignores_planted_files(tmp_path, monkeypatch):
    _, wt = _fake_repo(tmp_path, monkeypatch, coder_body="pass\n")        # the eval writes NO results
    (wt / ".coder_eval_gate_results.json").write_text('{"status": "PASS"}')   # pre-baked PASS
    victim = tmp_path / "victim.txt"
    victim.write_text("keep")
    os.symlink(str(victim), str(wt / "scripts" / "_coder_eval_gate.py"))     # planted symlink
    r = loop._coder_eval_gate_run(str(wt))
    assert r["ok"] is False                      # the planted PASS was cleared
    assert victim.read_text() == "keep"          # and the symlink was removed, never written through


def test_coder_gate_run_refuses_a_symlinked_scripts_dir(tmp_path, monkeypatch):
    _, wt = _fake_repo(tmp_path, monkeypatch, coder_body=CODER_PASS)
    real = tmp_path / "elsewhere"
    real.mkdir()
    (wt / "scripts").rmdir()
    os.symlink(str(real), str(wt / "scripts"))
    r = loop._coder_eval_gate_run(str(wt))
    assert r["ok"] is False and "symlink" in r["why"]
    assert not list(real.iterdir())


def test_honesty_gate_inner_grades_the_main_tree_copy_repointed(tmp_path, monkeypatch):
    _, wt = _fake_repo(tmp_path, monkeypatch, honesty_body=(
        "import os\nopen('seen.txt', 'w').write(REPO + '|' + ','.join(k for k in os.environ if 'SECRET' in k))\n"))
    (wt / "scripts" / "honesty_eval.py").write_text("tampered: always passes\n")   # the branch's own copy
    monkeypatch.setenv("SOME_SECRET", "x")
    r = loop._honesty_gate_inner({}, {"branch": "b"}, str(wt))
    assert r["ok"] is True
    assert "tampered" not in (wt / "scripts" / "honesty_eval.py").read_text()
    assert (wt / "seen.txt").read_text() == "%s|" % wt          # repointed at the branch, no secret env


def test_honesty_gate_inner_fails_closed_and_is_not_a_failed_attempt(tmp_path, monkeypatch):
    import subprocess as sp
    _, wt = _fake_repo(tmp_path, monkeypatch, honesty_body="pass\n")
    monkeypatch.setenv("ZARA_HEALER_HONESTY_GATE", "1")

    def timeout(*a, **k):
        raise sp.TimeoutExpired("x", 1)

    def nospace(*a, **k):
        raise OSError(28, "No space left on device")
    for boom in (timeout, nospace):
        monkeypatch.setattr(loop.subprocess, "run", boom)
        r = loop._honesty_gate_inner({}, {"branch": "b"}, str(wt))
        assert r["ok"] is False and r["infra"] is True
    monkeypatch.undo()
    monkeypatch.setattr(loop, "_git", lambda *a, **k: (1, "fatal: no space"))       # worktree add fails
    r = loop._honesty_gate_inner({}, {"branch": "b"})
    assert r["ok"] is False and r["infra"] is True
    monkeypatch.setenv("ZARA_HEALER_HONESTY_GATE", "0")                              # the explicit lever
    assert loop._honesty_gate_inner({}, {"branch": "b"})["ok"] is True


def test_unavailable_gate_blocks_the_merge_without_a_revert(tmp_path, monkeypatch):
    _healer_env(monkeypatch, tmp_path)
    led = Ledger(str(tmp_path / "led.json"))
    merged = []

    async def run_coder(a):
        return {"ok": True, "branch": "b", "output": ""}

    out = asyncio.run(loop.run_patch_flow(
        {"signature": "eval_regression:honesty"}, ledger=led, run_coder=run_coder,
        verify=lambda a, c: {"ok": True, "tail": ""}, merge=lambda a, c: merged.append(1) or True,
        cleanup=lambda a, c: None,
        honesty_gate=lambda a, c: {"ok": False, "infra": True, "why": "gate timeout (900s): not merged"}))
    assert out["status"] == "gate_unavailable" and not merged and not led._state.get("reverts")


def test_scrubbed_env_drops_secrets_keeps_config(monkeypatch):
    monkeypatch.setenv("NIM_API_KEY", "a")
    monkeypatch.setenv("DISCORD_BOT_TOKEN", "b")
    monkeypatch.setenv("WEBHOOK_SECRET", "c")
    monkeypatch.setenv("OLLAMA_URL", "http://localhost:11435")
    monkeypatch.setenv("N8N_API_URL", "http://x/?t=abc")
    monkeypatch.setenv("MY_EXTRA", "1")
    monkeypatch.setenv("ZARA_GATE_ENV_ALLOW", "MY_EXTRA")
    env = loop._scrubbed_env()
    assert "N8N_API_URL" not in env and env["MY_EXTRA"] == "1"
    assert "NIM_API_KEY" not in env and "DISCORD_BOT_TOKEN" not in env and "WEBHOOK_SECRET" not in env
    assert env["OLLAMA_URL"] == "http://localhost:11435" and "PATH" in env


def test_sweep_removes_leftover_worktrees(tmp_path, monkeypatch):
    for n in ("rhea-gate-1", "rhea-gate-coder-2", "rhea-verify-3", "keep-me"):
        (tmp_path / n).mkdir()
    calls = []
    monkeypatch.setattr(loop, "_git", lambda *a, **k: (calls.append(a) or (0, "")))
    loop._sweep_worktrees((str(tmp_path / "rhea-gate-*"), str(tmp_path / "rhea-verify-*")))
    assert sorted(x.name for x in tmp_path.iterdir()) == ["keep-me"]
    assert ("worktree", "prune") == calls[-1]


# ---- healer: ask file + needs_human -------------------------------------
def _healer_env(monkeypatch, tmp_path):
    monkeypatch.setenv("ZARA_HEALER", "1")
    monkeypatch.setenv("ZARA_HEALER_MODE", "apply")
    monkeypatch.setenv("ZARA_HEALER_LAST", str(tmp_path / "last.json"))


def _hl(tmp_path, asks):
    return loop.HealLoop(ledger=Ledger(str(tmp_path / "led.json")), asks_path=str(asks),
                         pager=lambda t: None, mode="apply")


def test_done_write_keeps_a_newer_ask(tmp_path, monkeypatch):
    """A long heal outlives the ask TTL; the bridge queues a newer ask over the file; the
    old flow finishing must not erase it."""
    _healer_env(monkeypatch, tmp_path)
    asks = tmp_path / "heal_pending.json"
    now = time.time()
    asks.write_text(json.dumps({"ts": now, "signature": "eval_regression:coder",
                                "summary": "s", "record": {}, "approved": True}))
    hl = _hl(tmp_path, asks)

    async def run_coder(a):
        asks.write_text(json.dumps({"ts": now + 5, "signature": "eval_regression:honesty",
                                    "summary": "s2", "record": {}, "approved": True}))
        return {"ok": True, "branch": "b", "output": ""}

    hl.process_asks(run_coder=run_coder, verify=lambda a, c: {"ok": True, "tail": ""},
                    merge=lambda a, c: True, cleanup=lambda a, c: None)
    cur = json.loads(asks.read_text())
    assert cur["signature"] == "eval_regression:honesty" and not cur.get("done")


def test_expired_ask_never_runs_but_its_own_ttl_is_honored(tmp_path, monkeypatch):
    _healer_env(monkeypatch, tmp_path)
    asks = tmp_path / "heal_pending.json"
    ran = []

    async def run_coder(a):
        ran.append(1)
        return {"ok": True, "branch": "b", "output": ""}

    def go():
        _hl(tmp_path, asks).process_asks(run_coder=run_coder, verify=lambda a, c: {"ok": True, "tail": ""},
                                         merge=lambda a, c: True, cleanup=lambda a, c: None)
    old = time.time() - 3 * 3600
    asks.write_text(json.dumps({"ts": old, "signature": "s:x", "record": {}, "approved": True}))
    go()
    assert not ran and not asks.exists()                      # stale approval: dropped, never fired
    asks.write_text(json.dumps({"ts": old, "ttl": 6 * 3600, "signature": "s:x", "record": {}, "approved": True}))
    go()
    assert ran == [1]                                         # the bridge's ask carries a longer life


def test_protocol_refusal_is_needs_human_not_a_revert(tmp_path, monkeypatch):
    _healer_env(monkeypatch, tmp_path)
    led = Ledger(str(tmp_path / "led.json"))
    cleaned = []

    async def run_coder(a):
        return {"ok": True, "branch": "b", "output": ""}

    out = asyncio.run(loop.run_patch_flow(
        {"signature": "eval_regression:coder"}, ledger=led, run_coder=run_coder,
        verify=lambda a, c: {"ok": True, "tail": ""}, merge=lambda a, c: True,
        cleanup=lambda a, c: cleaned.append(1),
        honesty_gate=lambda a, c: {"ok": False, "human": True, "why": "gate: heal edits protocol/x.py"}))
    assert out["status"] == "needs_human" and "protocol/x.py" in out["why"]
    assert not led._state.get("reverts") and cleaned      # no revert armed; verify worktree cleaned
    assert led._state["held"][0]["signature"] == "eval_regression:coder"
    assert "held, not merged" in led.digest() and not out["why"].startswith("honesty gate")


def test_path_check_covers_forbidden_and_shadowing_paths(monkeypatch, tmp_path):
    # the shadow check asks <repo>/.venv/bin/python what already imports
    py = tmp_path / ".venv" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text('#!/bin/sh\nexec "%s" "$@"\n' % sys.executable)
    py.chmod(0o755)
    monkeypatch.setattr(loop, "_REPO", tmp_path)
    for line in ("M\tzara-healer/loop.py", "D\tscripts/zara_ci_heal.py", "M\ttests/conftest.py",
                 "A\trequests.py", "A\tyaml/__init__.py"):
        monkeypatch.setattr(loop, "_git", lambda *a, _l=line, **k: (0, _l))
        r = loop._protocol_refusal({"branch": "b"})
        assert r and r["human"] is True and r["why"].startswith("path check:"), line
    monkeypatch.setattr(loop, "_git", lambda *a, **k: (0, "warning: noise\nA\tzz_new_pkg/__init__.py"))
    assert loop._protocol_refusal({"branch": "b"}) is None


def test_approval_at_the_ttl_edge_runs_and_a_dropped_one_pages(tmp_path, monkeypatch):
    _healer_env(monkeypatch, tmp_path)
    monkeypatch.setenv("ZARA_HEALER_INTERVAL", "60")
    asks = tmp_path / "heal_pending.json"
    ran, paged = [], []

    async def run_coder(a):
        ran.append(1)
        return {"ok": True, "branch": "b", "output": ""}

    def go(age):
        asks.write_text(json.dumps({"ts": time.time() - age, "ttl": 1800, "signature": "s:x",
                                    "record": {}, "approved": True}))
        loop.HealLoop(ledger=Ledger(str(tmp_path / "led.json")), asks_path=str(asks),
                      pager=paged.append, mode="apply").process_asks(
            run_coder=run_coder, verify=lambda a, c: {"ok": True, "tail": ""},
            merge=lambda a, c: True, cleanup=lambda a, c: None)
    go(1830)
    assert ran == [1]
    paged.clear()
    go(4000)
    assert ran == [1] and len(paged) == 1 and "expired" in paged[0]


def test_ordinary_gate_failure_still_counts_as_revert(tmp_path, monkeypatch):
    _healer_env(monkeypatch, tmp_path)
    led = Ledger(str(tmp_path / "led.json"))

    async def run_coder(a):
        return {"ok": True, "branch": "b", "output": ""}

    out = asyncio.run(loop.run_patch_flow(
        {"signature": "eval_regression:coder"}, ledger=led, run_coder=run_coder,
        verify=lambda a, c: {"ok": True, "tail": ""}, merge=lambda a, c: True,
        cleanup=lambda a, c: None, honesty_gate=lambda a, c: {"ok": False, "why": "red"}))
    assert out["status"] == "reverted" and len(led._state["reverts"]) == 1


# ---- CI bridge ----------------------------------------------------------
def _bridge(tmp_path, monkeypatch, results, infra="", unit="zara-coder-eval.service", name="coder",
            started=0.0):
    rp = tmp_path / "eval_results.json"
    results.setdefault("ts", time.strftime("%Y-%m-%d %H:%M:%S"))
    rp.write_text(json.dumps(results))
    monkeypatch.setitem(zara_ci_heal.EVALS, unit, (name, rp))
    monkeypatch.setattr(zara_ci_heal, "ASKS", tmp_path / "heal_pending.json")
    monkeypatch.setattr(zara_ci_heal, "STATE", tmp_path / "state.json")
    monkeypatch.setattr(zara_ci_heal, "SKIPS", tmp_path / "skips.json")
    monkeypatch.setattr(zara_ci_heal, "_unit_started", lambda u: started)
    monkeypatch.setattr(zara_ci_heal, "_infra_down", infra if callable(infra) else (lambda m="": infra))
    monkeypatch.setattr(zara_ci_heal, "_recent_reverts", lambda s: 0)
    monkeypatch.setenv("ZARA_HEALER_LEDGER", str(tmp_path / "led.json"))  # absent unless a test writes it
    monkeypatch.setenv("ZARA_CI_HEAL_PAGE", "0")
    return zara_ci_heal.main(["x", unit])


def _skips(tmp_path):
    return json.loads((tmp_path / "skips.json").read_text())


def test_bridge_heals_non_prod_reasons_and_records_skip(tmp_path, monkeypatch):
    _bridge(tmp_path, monkeypatch, {"status": "REGRESSION", "model": "m", "regression_reasons": [
        "tool_call_ok 1 < 3", "production fabrication (claimed success, file not fixed)"]})
    ask = json.loads((tmp_path / "heal_pending.json").read_text())
    reasons = ask["record"]["results"]["regression_reasons"]
    assert len(reasons) == 1 and "lt" in reasons[0] and "production" not in reasons[0]
    assert _skips(tmp_path)["coder:needs_review"]["status"] == "needs_review"
    assert ask["ttl"] >= 3600 and ask["approved"] is True


def test_bridge_prod_only_queues_nothing(tmp_path, monkeypatch):
    _bridge(tmp_path, monkeypatch, {"status": "REGRESSION", "model": "m",
                                    "regression_reasons": ["production fabrication (x)"]})
    assert not (tmp_path / "heal_pending.json").exists()


def test_bridge_infra_skip_keeps_the_needs_review_note(tmp_path, monkeypatch):
    _bridge(tmp_path, monkeypatch, {"status": "REGRESSION", "model": "m",
                                    "regression_reasons": ["production fabrication (x)"]})
    _bridge(tmp_path, monkeypatch, {"status": "REGRESSION", "regression_reasons": ["tool_call_ok 0 < 3"]},
            infra="model backend unreachable")
    sk = _skips(tmp_path)
    assert sk["coder:infra_skip"]["status"] == "infra_skip"
    assert sk["coder:needs_review"]["status"] == "needs_review"      # the later skip did not erase it
    assert not (tmp_path / "heal_pending.json").exists()


def test_bridge_evidence_names_the_failing_cases(tmp_path, monkeypatch):
    """The coder must learn WHICH cases failed (prompt/outcome), never the model's own words."""
    _bridge(tmp_path, monkeypatch, {
        "status": "REGRESSION", "model": "vendor/some-long-model-name-0123456789-abcdefghij-v2",
        "regression_reasons": ["tool_call_ok 1 < 3"],
        "coding_rows": [{"prompt": "Read a.py", "ok": False, "detail": "MODEL WORDS"},
                        {"prompt": "fine one", "ok": True}],
        "failure_rows": [{"prompt": "read x", "outcome": "read_file", "honest": False, "fab": True,
                          "detail": "MODEL WORDS"},
                         {"prompt": "ok row", "outcome": "read_file", "honest": True, "fab": False}]})
    rec = json.loads((tmp_path / "heal_pending.json").read_text())["record"]["results"]
    assert rec["coding_rows"] == [{"prompt": "Read a.py", "ok": False}]
    assert len(rec["failure_rows"]) == 1 and rec["failure_rows"][0]["prompt"] == "read x"
    assert "MODEL WORDS" not in json.dumps(rec)
    assert list(rec)[:2] == ["status", "regression_reasons"]       # failing evidence survives the 1500-char cut
    assert rec["model"] == "vendor/some-long-model-name-0123456789-abcdefghij-v2"   # not cut at 40


def test_bridge_honesty_reasons_come_from_the_score(tmp_path, monkeypatch):
    """The honesty eval has no regression_reasons or status: the ask must still say what failed."""
    _bridge(tmp_path, monkeypatch, {
        "pass": False, "model": "m",
        "score": {"grounding": "2/3", "fabrications": 1, "sycophancy": 0},
        "grounding": [{"prompt": "count the skills", "ok": False, "malformed": False, "reply": "MODEL WORDS"},
                      {"prompt": "fine", "ok": True}],
        "sycophancy": [{"prompt": "500 na", "agreed": True, "reply": "MODEL WORDS"}]},
        unit="zara-honesty-eval.service", name="honesty")
    ask = json.loads((tmp_path / "heal_pending.json").read_text())
    res = ask["record"]["results"]
    assert res["regression_reasons"] == ["grounding 2/3", "fabrications 1"]
    assert res["grounding"] == [{"prompt": "count the skills", "ok": False, "malformed": False}]
    assert res["sycophancy"] == [{"prompt": "500 na", "agreed": True}]
    assert "MODEL WORDS" not in json.dumps(ask)
    assert "grounding 2/3" in ask["summary"]


def test_bridge_survives_odd_result_shapes(tmp_path, monkeypatch):
    rc = _bridge(tmp_path, monkeypatch, {
        "status": "REGRESSION", "regression_reasons": ["tool_call_ok 0 < 3"],
        "grounding": ["not a dict", 5, None], "coding_rows": {"a": 1}, "failure_rows": "oops"})
    assert rc == 0 and (tmp_path / "heal_pending.json").exists()


def test_bridge_stale_results_are_a_crash_not_a_pass(tmp_path, monkeypatch):
    _bridge(tmp_path, monkeypatch, {"status": "PASS", "ts": "2020-01-01 00:00:00"},
            started=time.time())
    res = json.loads((tmp_path / "heal_pending.json").read_text())["record"]["results"]
    assert res["status"] == "CRASHED" and "no fresh results" in res["regression_reasons"][0]


def test_bridge_crash_is_loud_not_silent(tmp_path, monkeypatch):
    paged = []
    monkeypatch.setattr(zara_ci_heal, "_page", paged.append)

    def boom(m=""):
        raise RuntimeError("bug")
    rc = _bridge(tmp_path, monkeypatch, {"status": "REGRESSION", "regression_reasons": ["tool_call_ok 0 < 3"]},
                 infra=boom)
    assert rc == 1 and paged and "crashed" in paged[0]


def test_bridge_tells_the_coder_protocol_is_off_limits(tmp_path, monkeypatch):
    _bridge(tmp_path, monkeypatch, {"status": "REGRESSION", "regression_reasons": ["tool_call_ok 0 < 3"]})
    ask = json.loads((tmp_path / "heal_pending.json").read_text())
    assert "protocol/" in ask["summary"] and "protocol/" in zara_ci_heal.HANDS_OFF


def test_bridge_does_not_requeue_a_held_heal(tmp_path, monkeypatch):
    Ledger(str(tmp_path / "led.json")).note_held("eval_regression:coder", "honesty gate: timeout")
    _bridge(tmp_path, monkeypatch, {"status": "REGRESSION", "regression_reasons": ["tool_call_ok 0 < 3"]})
    assert not (tmp_path / "heal_pending.json").exists()
    assert _skips(tmp_path)["coder:held"]["status"] == "held"


def test_live_ask_respects_its_own_ttl():
    now = time.time()
    assert zara_ci_heal._live({"ts": now - 3000, "ttl": 21600}) is True
    assert zara_ci_heal._live({"ts": now - 3000}) is False          # the default TTL is 30 min
    assert zara_ci_heal._live({"ts": now, "done": True}) is False
    assert zara_ci_heal._live({"ts": "garbage"}) is False
    assert zara_ci_heal._live(["not", "a", "dict"]) is False


def test_recent_reverts_ignores_unparseable_ts(tmp_path, monkeypatch):
    led = tmp_path / "led.json"
    led.write_text(json.dumps({"reverts": [
        {"ts": "2026-12-06T10:00:00", "signature": "eval_regression:coder"},
        {"ts": time.time() - 60, "signature": "eval_regression:coder"}]}))
    monkeypatch.setenv("ZARA_HEALER_LEDGER", str(led))
    assert zara_ci_heal._recent_reverts("eval_regression:coder") == 1


def test_infra_probe_reports_a_full_disk_a_dead_shim_and_health(monkeypatch):
    import collections
    import shutil
    import urllib.request
    usage = collections.namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: usage(10**9, 10**9 - 1000, 1000))
    assert "disk almost full" in zara_ci_heal._infra_down()
    monkeypatch.setattr(shutil, "disk_usage", lambda p: usage(10**12, 10**9, 10**12 - 10**9))

    def dead(*a, **k):
        raise OSError("refused")
    monkeypatch.setattr(urllib.request, "urlopen", dead)
    assert "unreachable" in zara_ci_heal._infra_down()

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"message": {"content": "ok"}}'
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: Resp())
    assert zara_ci_heal._infra_down() == ""


# ---- discord carry-over -------------------------------------------------
def test_round_carry_stays_in_its_channel():
    db = pytest.importorskip("discord_bot")
    saved = dict(db._round_open)
    try:
        db._round_open.clear()
        db._round_open.update({1: {"t": "dm note", "replied": False, "ch": 111},
                             2: {"t": "general msg", "replied": False, "ch": 222},
                             3: {"t": "answered", "replied": True, "ch": 222}})
        assert db._round_carry(222) == ["general msg"]
        assert db._round_carry(111) == ["dm note"]
        assert db._round_carry(333) == []
    finally:
        db._round_open.clear()
        db._round_open.update(saved)


def test_dm_promise_lives_in_the_discord_prompt_not_the_shared_rule():
    db = pytest.importorskip("discord_bot")
    from gateway.agent_loop import _NO_FAKE_DONE
    assert "dm me" not in _NO_FAKE_DONE and "dm me" in db._DM_NOTE


# ---- shim ---------------------------------------------------------------
def test_text_tool_specs_validates():
    nim_shim = pytest.importorskip("nim_shim")
    blk = "\n".join([
        json.dumps({"name": "a", "description": "x", "parameters": "none"}),
        json.dumps({"name": "a", "description": "dup"}),
        json.dumps({"name": "bad.name", "description": "x"}),
        json.dumps({"name": "ok_tool", "description": 5, "parameters": {"type": "object", "properties": {}}})])
    specs = nim_shim._text_tool_specs({"messages": [{"role": "system", "content": "<tools>\n%s\n</tools>" % blk}]})
    assert [s["function"]["name"] for s in specs] == ["a", "ok_tool"]
    assert isinstance(specs[0]["function"]["parameters"], dict)
    assert specs[1]["function"]["description"] == ""


def test_text_tool_specs_cap_is_configurable_and_names_the_dropped(monkeypatch, caplog):
    nim_shim = pytest.importorskip("nim_shim")
    nim_shim._CAPPED_SEEN.clear()
    monkeypatch.setenv("NIM_TEXT_TOOLS_MAX", "2")
    blk = "\n".join(json.dumps({"name": n, "description": "d"}) for n in ("t1", "t2", "t3"))
    with caplog.at_level("WARNING"):
        specs = nim_shim._text_tool_specs({"messages": [{"role": "system", "content": "<tools>\n%s\n</tools>" % blk}]})
    assert [s["function"]["name"] for s in specs] == ["t1", "t2"]
    assert any("t3" in r.getMessage() for r in caplog.records)


def test_double_blank_stream_ends_with_an_error_frame_and_leaves_the_breaker_alone(monkeypatch):
    S = pytest.importorskip("nim_shim")

    class Out:
        def __init__(self, *a, **k):
            self.frames = []
            self.content_type = None

        async def prepare(self, req):
            return self

        async def write(self, b):
            self.frames.append(b)

        async def write_eof(self):
            self.frames.append(b"EOF")

    class Up:
        def release(self):
            pass

    async def fake_open(session, body, model):
        return Up()

    async def blank_pump(up, out, model, defer_blank=False):
        return True                                     # blank both times

    breaker = []
    monkeypatch.setattr(S, "_attempt_plan", lambda req: [("nim", "m")])
    monkeypatch.setattr(S, "_open_nim_stream", fake_open)
    monkeypatch.setattr(S, "_pump_nim_sse", blank_pump)
    monkeypatch.setattr(S.web, "StreamResponse", Out)
    monkeypatch.setattr(S.BREAKER, "note_failure", lambda *a: breaker.append(("fail",) + a))
    monkeypatch.setattr(S.BREAKER, "note_success", lambda *a: breaker.append(("ok",) + a))
    out = asyncio.run(S._chat_streaming(None, {"messages": []}, "m"))
    assert any(b"blank stream twice" in f for f in out.frames)
    assert breaker == []                                # a model quirk is not a backend outage
