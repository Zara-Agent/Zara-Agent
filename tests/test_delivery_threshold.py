"""test_delivery_threshold.py — verify long results go inline up to ~4000
chars, and only >4000-char results become a .md file attachment.

Owner's call 2026-08-12: raise the file-delivery threshold 1500 -> 4000 so
most results (incl. research roundups) read inline in chat; reserve the file
attachment for truly huge briefs. (Supersedes the 2026-06-15 1500 threshold.)
"""
import os, sys, asyncio
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import agents.subagent_base as sab


class FakeClient:
    def __init__(self):
        self.files = []      # (path, caption)
        self.messages = []   # text
    async def send_file(self, chat_id, path, caption=None):
        self.files.append((path, caption))
    async def send_message(self, chat_id, text):
        self.messages.append(text)


def _disable_discord():
    import core.discord_ping as dp
    async def _noop(*a, **k):
        return None
    dp.post = _noop


def test_threshold_is_4000():
    assert sab._FILE_DELIVERY_THRESHOLD == 4000, \
        f"threshold should be 4000, got {sab._FILE_DELIVERY_THRESHOLD}"


def test_mid_result_goes_inline():
    """A result under the threshold -> inline messages, NOT a file."""
    _disable_discord()
    c = FakeClient()
    body = "Python 3.13.5 is the latest stable release. " * 60  # ~2640 chars
    assert 1500 < len(body) <= 4000, f"setup wrong: {len(body)}"
    asyncio.run(sab.deliver_agent_result(c, 1, "coder", body, "success"))
    assert c.messages, "should have sent inline messages"
    assert not c.files, f"should NOT have sent a file for {len(body)}-char result"


def test_researcher_brief_over_600_chars_is_also_attached():
    """The researcher is the exception: TL;DR inline, full report as a file."""
    _disable_discord()
    c = FakeClient()
    body = "Python 3.13.5 is the latest stable release. " * 60
    asyncio.run(sab.deliver_agent_result(c, 1, "researcher", body, "success"))
    assert c.messages and c.files


def test_huge_result_sends_tldr_inline_and_file():
    """4500-char result -> inline TL;DR + .md file attachment (option 3,
    2026-08-12: the answer always shows in chat; the file carries the
    full detail + sources). Supersedes the old file-only assertion."""
    _disable_discord()
    c = FakeClient()
    body = "A very long research brief. " * 180  # ~4500 chars
    assert len(body) > 4000, f"setup wrong: {len(body)}"
    asyncio.run(sab.deliver_agent_result(c, 1, "researcher", body, "success"))
    assert c.files, f"should have sent a file for {len(body)}-char result"
    assert c.messages, "huge result should also send an inline TL;DR"
    assert any("Full report attached" in m for m in c.messages), \
        "inline TL;DR should point to the attached file"
    _path, caption = c.files[0]
    assert caption and "📄" in caption, f"file caption should be friendly: {caption!r}"


def test_error_always_inline():
    _disable_discord()
    c = FakeClient()
    body = "x" * 5000  # huge, but error -> inline honest one-liner
    asyncio.run(sab.deliver_agent_result(c, 1, "researcher", body, "error"))
    assert c.messages, "errors must go inline (honest), never a file"
    assert not c.files
    assert "snag" in c.messages[0] or "⚠" in c.messages[0]


def test_short_result_inline_one_message():
    _disable_discord()
    c = FakeClient()
    body = "Python 3.13.5, released Aug 2026."
    asyncio.run(sab.deliver_agent_result(c, 1, "researcher", body, "success"))
    assert len(c.messages) == 1
    assert not c.files


if __name__ == "__main__":
    test_threshold_is_4000()
    test_mid_result_goes_inline()
    test_huge_result_sends_tldr_inline_and_file()
    test_error_always_inline()
    test_short_result_inline_one_message()
    print("ALL 5 delivery-threshold tests PASS")