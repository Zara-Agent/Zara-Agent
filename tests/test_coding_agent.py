"""test_coding_agent.py — Stage B' coding sub-agent wiring.

Covers the wiring, not a live model call:
  - per-agent model override in BaseSubAgent (_llm_async uses self.model)
  - CodingAgent registers as "coder" with model = CODING_MODEL
  - run_task without a gateway returns a clean error (not a crash)

The full agentic loop (read→edit→verify on qwen3-coder) is verified
live on the VPS, not here.

Run:  python tests/test_coding_agent.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def test_base_subagent_model_override():
    """_llm_async should POST self.model when set, MODEL otherwise."""
    from agents import subagent_base
    from agents.subagent_base import BaseSubAgent

    captured = {}

    class _FakeResp:
        status_code = 200
        def json(self):
            return {"message": {"content": "ok"}}

    def _fake_post(url, json=None, timeout=None):
        captured["model"] = json["model"]
        return _FakeResp()

    # monkeypatch requests.post used inside the module
    orig_post = subagent_base.requests.post
    subagent_base.requests.post = _fake_post
    try:
        class A(BaseSubAgent):
            name = "a"
            model = "my-coding-model:cloud"
        asyncio.run(A()._llm_async("hi"))
        assert captured["model"] == "my-coding-model:cloud", captured

        class B(BaseSubAgent):
            name = "b"  # no model override → central MODEL
        asyncio.run(B()._llm_async("hi"))
        from core.config import MODEL
        assert captured["model"] == MODEL, captured
    finally:
        subagent_base.requests.post = orig_post


def test_coding_agent_registers_as_coder():
    import agents.coding_agent  # noqa: F401 — registers on import
    from agents.subagent_base import _AGENT_REGISTRY
    from core.config import CODING_MODEL
    assert "coder" in _AGENT_REGISTRY
    coder = _AGENT_REGISTRY["coder"]
    assert coder.model == CODING_MODEL
    assert "coding" in coder.description.lower()


def test_coding_agent_requires_gateway():
    """run_task with no gateway returns an error result, not a crash."""
    from agents.coding_agent import CodingAgent
    # ZARA_CODER_BACKEND=claude_code bypasses the gateway check; unset for this test
    import os
    old = os.environ.pop("ZARA_CODER_BACKEND", None)
    try:
        res = asyncio.run(CodingAgent().run_task("fix the bug", context={}, chat_id=1))
        assert res.status == "error"
        assert "gateway" in res.output.lower()
    finally:
        if old is not None:
            os.environ["ZARA_CODER_BACKEND"] = old


def test_reasoning_agent_registers_as_reasoner():
    import agents.reasoning_agent  # noqa: F401 — registers on import
    from agents.subagent_base import _AGENT_REGISTRY
    from core.config import REASONING_MODEL
    assert "reasoner" in _AGENT_REGISTRY
    r = _AGENT_REGISTRY["reasoner"]
    assert r.model == REASONING_MODEL
    assert "reasoning" in r.description.lower()


def test_reasoning_agent_requires_gateway():
    from agents.reasoning_agent import ReasoningAgent
    # ZARA_REASONER_BACKEND=claude_code bypasses the gateway check; unset for this test
    import os
    old = os.environ.pop("ZARA_REASONER_BACKEND", None)
    try:
        res = asyncio.run(ReasoningAgent().run_task("think about X", context={}, chat_id=1))
        assert res.status == "error"
        assert "gateway" in res.output.lower()
    finally:
        if old is not None:
            os.environ["ZARA_REASONER_BACKEND"] = old


def _run_all() -> None:
    tests = sorted(
        (n, f) for n, f in globals().items()
        if n.startswith("test_") and callable(f)
    )
    failed = 0
    for n, f in tests:
        try:
            f()
        except Exception as exc:
            failed += 1
            print(f"FAIL  {n}: {type(exc).__name__}: {exc}")
        else:
            print(f"ok    {n}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed" + (f", {failed} failed" if failed else ""))
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    _run_all()
