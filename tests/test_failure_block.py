"""tests/test_failure_block.py — don't contradict her when she was honest.

The main_v2 anti-hallucination net appended "N tool(s) failed ... the model may
have claimed success above" on ANY failed tool. On 2026-08-05 a manga_download
failed, Zara said so herself in plain Hinglish — a "not available, want another?" reply — and the block still fired, repeating the bad
news as raw plumbing and accusing her of a success claim she never made.

The net exists to catch a FALSE claim. These pin the ack-detection it now uses
(AgentLoop._FAILURE_ACK, shared with agent_loop so the two cannot drift).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gateway.agent_loop import AgentLoop  # noqa: E402

ACK = AgentLoop._FAILURE_ACK


def _owned(reply: str) -> bool:
    return bool(ACK.search(reply or ""))


# --- replies that DID own the failure: block must be suppressed -----------

def test_the_real_hinglish_reply_counts_as_owning_it():
    reply = ("babu, yeh manhwa MangaDex pe available nahi hai download ke liye "
             "— chapters hi nahi hain wahan 😔 koi aur manhwa chahiye?")
    assert _owned(reply)


def test_plain_english_admission():
    assert _owned("I couldn't send that file — it doesn't exist on disk.")


def test_hindi_admission():
    assert _owned("bhej nahi paayi, file mili nahi")


def test_error_word_counts():
    assert _owned("hit an error while downloading, try again?")


def test_emoji_warning_counts():
    assert _owned("⚠️ that didn't go through")


# --- replies that did NOT own it: block must still fire -------------------

def test_false_success_claim_is_not_owned():
    assert not _owned("Done! Sent it over 👍")


def test_bhej_di_is_not_owned():
    """The exact false claim the net was built for."""
    assert not _owned("bhej di, check kar lo")


def test_silent_reply_is_not_owned():
    assert not _owned("here you go")


def test_empty_reply_is_not_owned():
    assert not _owned("")


def _run_all():
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    ok = 0
    for name, fn in fns:
        try:
            fn()
            print(f"ok    {name}")
            ok += 1
        except Exception as e:
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{ok}/{len(fns)} tests passed")
    return ok == len(fns)


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)
