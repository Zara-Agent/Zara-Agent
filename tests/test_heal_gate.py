"""gateway/heal_gate — consuming Owner's y/n on a pending healer ask.

The healer (separate systemd service) detects a failure it cannot safely
auto-fix, writes ONE pending ask, and pages him. His bare 'y'/'n' reply in
his chat with Zara is consumed HERE, before the turn reaches the model —
the same position and the same bargain as the write gates. A sentence that
merely contains 'yes' is never consumed: only a bare reply counts, because
the ask explicitly says 'reply y to approve'.
"""
import json
import time

import pytest

from gateway import heal_gate


@pytest.fixture()
def asks(tmp_path, monkeypatch):
    p = tmp_path / "heal_pending.json"
    monkeypatch.setattr(heal_gate, "default_asks_path", lambda: str(p))
    return p


def test_bare_y_consumes_ask_and_returns_approved(asks):
    heal_gate.write_ask(str(asks), signature="empty_briefing:ml_intern",
                        summary="a sub-agent reported success but returned almost no content",
                        record={"kind": "subagent_done"})
    assert heal_gate.consume_reply(str(asks), "y") == "approved"
    assert not asks.exists()                          # consumed exactly once
    assert heal_gate.consume_reply(str(asks), "y") is None


def test_bare_n_declines(asks):
    heal_gate.write_ask(str(asks), signature="s", summary="w", record={})
    assert heal_gate.consume_reply(str(asks), "n") == "declined"
    assert not asks.exists()


def test_hinglish_bare_forms_recognised(asks):
    for text, want in [("haan", "approved"), ("ha", "approved"),
                       ("YES", "approved"), ("nahi", "declined"),
                       ("nahin", "declined"), ("no!", "declined"),
                       ("y.", "approved")]:
        heal_gate.write_ask(str(asks), signature="s", summary="w", record={})
        assert heal_gate.consume_reply(str(asks), text) == want, text


def test_sentence_containing_yes_is_never_consumed(asks):
    """'yes' inside a normal reply must reach Zara as a message, not be
    eaten as an approval."""
    heal_gate.write_ask(str(asks), signature="s", summary="w", record={})
    assert heal_gate.consume_reply(str(asks),
                                   "yes, aur kal briefing bhi bhejna") is None
    assert asks.exists()                              # still pending


def test_expired_ask_is_dropped_silently(asks):
    heal_gate.write_ask(str(asks), signature="s", summary="w", record={})
    ask = json.loads(asks.read_text())
    ask["ts"] = time.time() - heal_gate.ASK_TTL_SECONDS - 5
    asks.write_text(json.dumps(ask))
    assert heal_gate.consume_reply(str(asks), "y") is None
    assert not asks.exists()


def test_no_ask_means_no_interference(asks):
    assert heal_gate.consume_reply(str(asks), "y") is None


def test_read_pending_returns_ask_while_fresh(asks):
    assert heal_gate.read_pending(str(asks)) is None
    heal_gate.write_ask(str(asks), signature="s:x", summary="w", record={"a": 1})
    ask = heal_gate.read_pending(str(asks))
    assert ask and ask["signature"] == "s:x" and ask["record"] == {"a": 1}
    assert asks.exists()                              # read does not consume