"""test_delivery_tldr.py — option 3: inline TL;DR + file for long results.

Covers _tldr extraction (Executive Summary section, fallback first-prose,
capping, citation stripping, empty) and the deliver_agent_result routing
(long -> TL;DR inline + file; short -> inline; error -> inline).
"""
import os, sys, asyncio
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import agents.subagent_base as sab
from agents.subagent_base import _tldr


PY_REPORT = """# Python Version Status Report

**Date:** 12 August 2026
**Researcher:** Zoya

## Executive Summary
As of today, Python 3.14.7 is the latest stable production release, while Python 3.15 remains in pre-release status (Release Candidate 1) with its final stable version scheduled for 1 October 2026 [2][3]. The most recent maintenance update, Python 3.14.7, was released earlier this month, containing approximately 499 bugfixes and build improvements [2][3]. Development on Python 3.15 has reached the candidate phase, meaning no new features are being added, and the focus is entirely on stability testing before the final October rollout [1][4].

## Key Findings
* Current Stable Version: Python 3.14.7 [2][3]
* Final Release Date: 1 October 2026 [1]

## Sources
[1] PEP 790
[2] Python.org
"""


class FakeClient:
    def __init__(self):
        self.files = []
        self.messages = []
    async def send_file(self, chat_id, path, caption=None):
        self.files.append((path, caption))
    async def send_message(self, chat_id, text):
        self.messages.append(text)


def _disable_discord():
    import core.discord_ping as dp
    async def _noop(*a, **k):
        return None
    dp.post = _noop


def test_tldr_extracts_executive_summary():
    t = _tldr(PY_REPORT)
    assert "Python 3.14.7" in t
    assert "1 October 2026" in t
    assert "Executive Summary" not in t, "section header must be stripped"
    assert "[2]" not in t and "[1]" not in t, "citations must be stripped"
    assert "## Key Findings" not in t, "must not bleed into the next section"


def test_tldr_no_summary_falls_back_to_first_prose():
    body = "# Some Title\n\nThis is the first real paragraph. It has two sentences. Done.\n\n## Next\nmore"
    t = _tldr(body)
    assert "first real paragraph" in t
    assert "## Next" not in t
    assert "Some Title" not in t


def test_tldr_strips_citations():
    assert _tldr("foo [1][2] bar [3]") == "foo bar"


def test_tldr_caps_long_with_ellipsis():
    para = "This is a sentence. " * 60  # ~1200 chars
    t = _tldr(para)
    assert len(t) <= 710
    assert t.endswith("…")
    # should end on a sentence boundary (period before ellipsis)
    assert "…. …" in t or t.rstrip("…").endswith(".")


def test_tldr_empty():
    assert _tldr("") == ""
    assert _tldr("   ") == ""
    assert _tldr(None) == ""


def test_long_result_sends_tldr_inline_then_file():
    _disable_discord()
    c = FakeClient()
    asyncio.run(sab.deliver_agent_result(c, 1, "researcher", PY_REPORT + "x" * 5000,
                                         "success"))
    # inline TL;DR sent
    assert c.messages, "TL;DR should be sent inline"
    assert any("Full report attached" in m for m in c.messages)
    assert any("Python 3.14.7" in m for m in c.messages), "answer must be inline"
    # file also sent
    assert c.files, "full report file should also be sent"
    _path, caption = c.files[0]
    assert caption and "full report" in caption.lower()


def test_short_result_inline_no_file():
    _disable_discord()
    c = FakeClient()
    asyncio.run(sab.deliver_agent_result(c, 1, "researcher",
                                         "Python 3.14.7, released Aug 2026.",
                                         "success"))
    assert len(c.messages) == 1
    assert not c.files
    assert "Python 3.14.7" in c.messages[0]


def test_error_inline_no_file():
    _disable_discord()
    c = FakeClient()
    asyncio.run(sab.deliver_agent_result(c, 1, "researcher", "x" * 6000, "error"))
    assert c.messages
    assert not c.files
    assert "snag" in c.messages[0] or "⚠" in c.messages[0]


if __name__ == "__main__":
    test_tldr_extracts_executive_summary()
    test_tldr_no_summary_falls_back_to_first_prose()
    test_tldr_strips_citations()
    test_tldr_caps_long_with_ellipsis()
    test_tldr_empty()
    test_long_result_sends_tldr_inline_then_file()
    test_short_result_inline_no_file()
    test_error_inline_no_file()
    print("ALL 8 delivery-tldr tests PASS")