"""test_hiring_agent.py — recruiter sub-agent wiring.

Covers wiring, not a live model call (same scope as
test_ml_intern_agent.py):
  - registers as "recruiter" with model = REASONING_MODEL
  - run_task without a gateway returns a clean error (not a crash)
  - toolset is read/research/write only — no shell exec, no telegram
    sends, no tokens

Run:  python tests/test_hiring_agent.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def test_registers_as_recruiter():
    import agents.hiring_agent  # noqa: F401 — registers on import
    from agents.subagent_base import _AGENT_REGISTRY
    assert "recruiter" in _AGENT_REGISTRY, sorted(_AGENT_REGISTRY)
    agent = _AGENT_REGISTRY["recruiter"]
    from core.config import REASONING_MODEL
    assert agent.model == REASONING_MODEL, agent.model


def test_no_gateway_clean_error():
    from agents.hiring_agent import HiringAgent
    r = asyncio.run(HiringAgent().run_task("score this resume"))
    assert r.status == "error", r.status
    assert "gateway" in r.output, r.output


def test_toolset_is_read_research_write_only():
    from agents.hiring_agent import _RECRUITER_TOOLS
    # the resume pipeline: read the PDF, enrich via web, write the report
    assert "read_pdf" in _RECRUITER_TOOLS
    assert "web_fetch" in _RECRUITER_TOOLS
    assert "write_file" in _RECRUITER_TOOLS
    # no shell exec, no telegram sends
    for forbidden in ("run_command", "send_message", "send_file", "upload_file"):
        assert forbidden not in _RECRUITER_TOOLS, forbidden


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
