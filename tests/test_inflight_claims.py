"""tests/test_inflight_claims.py — catch "it's coming" when nothing is.

2026-08-18 23:27. Owner: "send <path to the 180MB CBZ>".
Zara: "sending the CBZ file now — it's ~180 MB, may take a moment"
      turn rounds=1 tools=0
23:41 Owner: "where's that it's 11:41"
Zara: "uploading now — large file takes a minute. it's coming."
      turn rounds=1 tools=0

No upload was ever started. _ACTION_CLAIM is past-tense only, so the
grounding guard never fired. The file sent fine when actually attempted
(188MB, ~3.5 min) — this was never a size problem.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gateway.agent_loop import AgentLoop  # noqa: E402

L = AgentLoop


class _GW:
    def __init__(self, inflight=None):
        self._agent_inflight = inflight or {}


class _Ctx:
    def __init__(self, gw=None):
        self.gateway = gw


# ── the two real replies ───────────────────────────────────────────────────

def test_the_two_replies_that_started_this():
    for txt in ("sending the CBZ file now — it's ~180 MB, may take a moment",
                "uploading now — large file takes a minute on this "
                "connection. it's coming."):
        assert L._claim_kind(L, txt) == "inflight", txt


def test_more_inflight_shapes():
    for txt in ("downloading it right now",
                "fetching the repo page now",
                "it's on its way",
                "that's coming",
                "the file is uploading",
                "will land here in a minute",
                "almost done",
                "any moment now",
                "bhej rahi hu",
                "abhi bhejti hu",
                "bana rahi hu",
                "aa raha hai"):
        assert L._claim_kind(L, txt) == "inflight", txt


def test_completed_claims_still_win():
    for txt in ("bhej di baby", "i just checked the file",
                "the file says 42", "maine dekha"):
        assert L._claim_kind(L, txt) == "done", txt


def test_done_beats_inflight_when_both_present():
    assert L._claim_kind(L, "bhej di, aur baaki aa raha hai") == "done"


# ── must NOT fire ──────────────────────────────────────────────────────────

def test_offers_and_questions_are_untouched():
    """An offer is not a claim. Over-firing rewrites ordinary conversation."""
    for txt in ("want me to send it?",
                "i'll send it if you want",
                "should i download it now?",
                "do you want the CBZ or a PDF?",
                "haan bol, bhej dun?",
                "that file is 180 MB — too big for telegram?",
                "kaise ho",
                "😄",
                ""):
        assert L._claim_kind(L, txt) is None, txt


def test_past_narration_of_someone_else_is_not_an_inflight_claim():
    for txt in ("rhea finished the download yesterday",
                "the build took a minute"):
        assert L._claim_kind(L, txt) is None, txt


# ── the in-flight exemption ────────────────────────────────────────────────

def test_inflight_claim_is_honest_while_an_agent_really_runs():
    ctx = _Ctx(_GW({("coder", 123456789): 1234.0}))
    assert L._has_inflight_agent(ctx, 123456789) is True


def test_no_exemption_when_nothing_is_running():
    assert L._has_inflight_agent(_Ctx(_GW({})), 123456789) is False


def test_exemption_is_per_chat():
    ctx = _Ctx(_GW({("coder", 111): 1.0}))
    assert L._has_inflight_agent(ctx, 123456789) is False


def test_exemption_matches_any_agent_for_the_chat():
    ctx = _Ctx(_GW({("researcher", 123456789): 1.0}))
    assert L._has_inflight_agent(ctx, 123456789) is True


def test_exemption_fails_closed_on_junk():
    """Rather check an honest claim than let a false one through."""
    for ctx, cid in ((None, 123456789),
                     (_Ctx(None), 123456789),
                     (_Ctx(_GW()), None),
                     (_Ctx(_GW()), "not-an-int"),
                     (object(), 123456789)):
        assert L._has_inflight_agent(ctx, cid) is False


def test_string_chat_id_still_matches():
    ctx = _Ctx(_GW({("coder", 123456789): 1.0}))
    assert L._has_inflight_agent(ctx, "123456789") is True


def _run_all():
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    ok = 0
    for name, fn in fns:
        try:
            fn(); print(f"ok    {name}"); ok += 1
        except Exception as e:
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{ok}/{len(fns)} tests passed")
    return ok == len(fns)


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)
