"""test_ml_intern_agent.py — ml_intern sub-agent wiring.

Covers the wiring, not a live model call (same scope as
test_coding_agent.py):
  - registers as "ml_intern" with model = CODING_MODEL
  - run_task without a gateway returns a clean error (not a crash)
  - tool list is research + code, no telegram sends, no shipping

Run:  python tests/test_ml_intern_agent.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def test_registers_as_ml_intern():
    import agents.ml_intern_agent  # noqa: F401 — registers on import
    from agents.subagent_base import _AGENT_REGISTRY
    assert "ml_intern" in _AGENT_REGISTRY, sorted(_AGENT_REGISTRY)
    agent = _AGENT_REGISTRY["ml_intern"]
    from core.config import CODING_MODEL
    assert agent.model == CODING_MODEL, agent.model


def test_no_gateway_clean_error():
    from agents.ml_intern_agent import MLInternAgent
    r = asyncio.run(MLInternAgent().run_task("explain LoRA"))
    assert r.status == "error", r.status
    assert "gateway" in r.output, r.output


def test_toolset_is_research_plus_code_only():
    from agents.ml_intern_agent import _ML_TOOLS
    # research + files + sandboxed exec — and nothing that sends or ships
    assert "web_search" in _ML_TOOLS and "web_fetch" in _ML_TOOLS
    assert "write_file" in _ML_TOOLS and "run_command" in _ML_TOOLS
    for forbidden in ("send_message", "send_file", "upload_file"):
        assert forbidden not in _ML_TOOLS, forbidden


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
