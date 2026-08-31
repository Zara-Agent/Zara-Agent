"""zara-healer detectors, replayed against real records from 2026-08-23/25.

Every "must fire" case below is a failure that actually reached Owner.
Every "must not fire" case is real healthy traffic, including two that look
like failures and are not — those are the ones that decide whether this is
usable or just noisy.
"""
import pytest

from detectors import RULES, scan


def sigs(rec):
    return {d.signature for d in scan(rec)}


# ── real failures: these reached Owner ────────────────────────────────────
def test_novas_permission_stall_is_caught():
    """2026-08-23 10:02 — 148 chars, delivered as her ML briefing.

    "I need to use the WebSearch tool to find recent ML/AI research news...
     Please grant me permission to proceed with web searches."
    """
    rec = {"kind": "subagent_done", "agent": "ml_intern", "status": "success",
           "chars": 148, "tools": 0, "rounds": 1, "files": 0}
    assert "empty_briefing" in sigs(rec)
    assert "subagent_ran_dry" in sigs(rec)


def test_the_93_char_stub_is_caught():
    """2026-08-23 22:17 — qwen3:0.6b answered the last tool result (a 404).

    "The page is a 404 error — the requested content is unavailable.
     Let me know if you need help!"   status=success, delivered as the brief.
    """
    rec = {"kind": "subagent_done", "agent": "ml_intern", "status": "success",
           "chars": 93, "tools": 9, "rounds": 10, "files": 0,
           "model": "gpt-oss:120b-cloud", "attempt": 2, "attempts_total": 2}
    assert "empty_briefing" in sigs(rec)
    assert "retry_ladder_exhausted" in sigs(rec)


def test_the_delegation_misses_are_caught():
    """2026-08-23 21:09 and 21:16 — rounds=1 tools=0 on a work request.

    "rhea ko bolke ek mast portfolio generate kara na" answered inline;
    legacy_guards had to force the delegation after she had already replied.
    """
    rec = {"kind": "turn_done", "chat_id": 123456789, "rounds": 1,
           "tools": 0, "chars": 32, "dur_ms": 32096, "work_shaped": True}
    assert "work_turn_no_tools" in sigs(rec)


def test_nemotron_burning_the_whole_budget_is_caught():
    """2026-08-23 22:10 — rounds=24 tools=24, ten minutes, and the final
    assistant text was a raw <tool_call> blob."""
    rec = {"kind": "subagent_done", "agent": "ml_intern", "status": "partial",
           "chars": 180, "tools": 24, "rounds": 24, "files": 0}
    assert "burned_round_budget" in sigs(rec)


# ── real healthy traffic: these must stay silent ──────────────────────────
def test_a_good_briefing_is_not_flagged():
    """The 11,362-char cited report after the deep_research fix."""
    rec = {"kind": "subagent_done", "agent": "researcher", "status": "success",
           "chars": 11362, "tools": 6, "rounds": 4, "files": 1,
           "attempt": 1, "attempts_total": 3}
    assert sigs(rec) == set()


def test_novas_recovered_briefing_is_not_flagged():
    """The real 1208-char briefing Nova produced once she was on NIM."""
    rec = {"kind": "subagent_done", "agent": "ml_intern", "status": "success",
           "chars": 1208, "tools": 1, "rounds": 2, "files": 0,
           "attempt": 1, "attempts_total": 2}
    assert sigs(rec) == set()


def test_chitchat_turn_is_not_flagged():
    """"a chat message" — 0 tools is correct here; work_shaped is False."""
    rec = {"kind": "turn_done", "chat_id": 123456789, "rounds": 1,
           "tools": 0, "chars": 63, "dur_ms": 2894, "work_shaped": False}
    assert sigs(rec) == set()


# ── the two that look like failures and are not ───────────────────────────
def test_a_short_reply_that_correctly_used_no_tools_is_not_flagged():
    """The FIRST live recruiter record, 2026-08-25 07:26.

    status=success, tools=0, chars=8 ("PLUMB-OK") — and entirely correct,
    because the task said "do not use any tools". A rule keying on tools==0
    alone would have fired on the very first healthy record it ever saw.

    It IS caught by empty_briefing on length, which is the honest outcome:
    an 8-char sub-agent result is worth reproducing even if benign, and the
    reproduce stage will find nothing to fix and stop. That is the false
    positive dying mechanically instead of by judgment.
    """
    rec = {"kind": "subagent_done", "agent": "recruiter", "status": "success",
           "chars": 8, "tools": 0, "rounds": 1, "files": 0,
           "attempt": 1, "attempts_total": 2}
    assert "subagent_ran_dry" in sigs(rec), (
        "documents current behaviour: short+no-tools is indistinguishable "
        "from a stub at the record level; the reproduce stage is the filter")


def test_claude_code_backed_runs_are_never_flagged_for_missing_tools():
    """The reasoner on the Claude Code backend reports no tool count at all.

    The CLI runs its own loop, so `tools` is genuinely unknown — not zero.
    Reading absent as 0 would fire on every reasoner and coder run forever.
    """
    rec = {"kind": "subagent_done", "agent": "reasoner", "status": "success",
           "chars": 9, "rounds": 0, "files": 0,
           "attempt": 1, "attempts_total": 3}          # no "tools" key
    fired = sigs(rec)
    assert "subagent_ran_dry" not in fired
    assert "work_turn_no_tools" not in fired


# ── robustness ────────────────────────────────────────────────────────────
@pytest.mark.parametrize("junk", [{}, {"kind": "turn_done"}, {"kind": None},
                                  {"kind": "subagent_done", "chars": None},
                                  {"kind": "subagent_done", "status": "success",
                                   "chars": "not-a-number"}])
def test_malformed_records_never_raise(junk):
    scan(junk)  # must not raise


def test_a_broken_rule_does_not_stop_the_others(monkeypatch):
    import detectors

    def boom(_r):
        raise RuntimeError("rule exploded")

    patched = [(n, s, boom if n == "empty_briefing" else p, w)
               for n, s, p, w in detectors.RULES]
    monkeypatch.setattr(detectors, "RULES", patched)
    rec = {"kind": "turn_done", "tools": 0, "work_shaped": True}
    assert "work_turn_no_tools" in {d.signature for d in detectors.scan(rec)}


def test_every_rule_has_a_human_readable_why():
    for name, severity, _pred, why in RULES:
        assert severity in ("low", "medium", "high"), name
        assert len(why) > 30 and not why.startswith(name), name


def test_detection_key_is_stable_per_signature_and_agent():
    rec = {"kind": "subagent_done", "agent": "ml_intern",
           "status": "success", "chars": 93, "tools": 0}
    keys = {d.key() for d in scan(rec)}
    assert "empty_briefing:ml_intern" in keys


def test_the_daily_coder_eval_summary_is_not_flagged():
    """2026-08-26..31, every day 04:17-04:19 - zara-coder-eval.timer runs
    its PRODUCTION CHECK: a buggy file is planted, Rhea fix-and-verifies it
    against the LIVE gateway via POST /agent/run, changes one file on a
    rhea/* branch, and answers in ~250 chars. That is the correct reply for
    "I fixed it, verified", not a stub - the work is receipt-backed by
    branch+files. This paged empty_briefing every single day; Owner ignored
    it, correctly. Receipts now outrank reply length.
    """
    rec = {"kind": "subagent_done", "agent": "coder", "status": "success",
           "chars": 267, "rounds": 0, "files": 0,
           "branch": "rhea/20260831-041733-2b1dac",
           "model": "nvidia/nemotron-3-ultra-550b-a55b",
           "attempt": 1, "attempts_total": 3}
    fired = sigs(rec)
    assert "empty_briefing" not in fired


def test_short_no_receipt_result_is_still_flagged():
    """The exemption must not swallow the class it was carved from: a stub
    WITHOUT receipts (no files, no branch) stays a page. Nova's 148-char
    permission stall had no branch either - still caught."""
    rec = {"kind": "subagent_done", "agent": "ml_intern", "status": "success",
           "chars": 148, "tools": 0, "rounds": 1, "files": 0}
    assert "empty_briefing" in sigs(rec)
