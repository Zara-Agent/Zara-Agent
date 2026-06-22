"""Sub-agents identify as themselves, not Zara.

The Hermes system template used to hardcode "You are Zara …" at the top
of EVERY prompt — so a sub-agent was told it's Zara and then contradicted
by its persona ("You are Rhea …"). The opening identity line is now
overridable; the main orchestrator still defaults to Zara, sub-agents
pass their own name.

Standalone test (repo convention — no pytest framework)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from protocol.messages import build_hermes_system_prompt
from protocol import tools_to_block
from gateway import SkillRegistry, Session, AgentLoop, LLMResponse


def _tools():
    return tools_to_block([{
        "name": "ping", "description": "ping",
        "parameters": {"type": "object", "properties": {}, "required": []},
    }])


def test_default_identity_is_zara():
    p = build_hermes_system_prompt(_tools(), extra="", owner="Owner")
    assert "You are Zara, a personal AI agent for Owner." in p, p


def test_identity_override_replaces_zara_line():
    p = build_hermes_system_prompt(
        _tools(), extra="", owner="Owner",
        identity="You are Rhea, Owner's coding specialist — NOT Zara.")
    assert "You are Rhea" in p, p
    # the hardcoded Zara identity line must be gone
    assert "You are Zara, a personal AI agent" not in p, p


async def _mock_llm(req):
    return LLMResponse(content="ok", tool_calls_raw=[], model=req.model)


def test_agent_loop_default_keeps_zara():
    loop = AgentLoop(
        SkillRegistry(), _mock_llm, model="x", max_tool_rounds=1,
        owner="Owner", persona="some persona")
    sys_msg = loop._build_system_message(Session(chat_id=1))
    assert "You are Zara, a personal AI agent for Owner." in sys_msg.content


def test_agent_loop_identity_threads_through():
    loop = AgentLoop(
        SkillRegistry(), _mock_llm, model="x", max_tool_rounds=1,
        owner="Owner",
        persona="You are Rhea, Owner's coding specialist. Work the task.",
        identity="You are Rhea, Owner's coding specialist — NOT Zara.")
    sys_msg = loop._build_system_message(Session(chat_id=1))
    c = sys_msg.content
    assert "You are Rhea" in c, c
    assert "You are Zara, a personal AI agent" not in c, c
    # persona still present
    assert "Work the task." in c, c


def test_each_agent_prompt_self_identifies():
    """The four named sub-agents + ml_intern declare their own name and
    explicitly say they are NOT Zara, in their module system prompts."""
    import agents.coding_agent as ca
    import agents.reasoning_agent as ra
    import agents.hiring_agent as ha
    import agents.ml_intern_agent as ma
    import agents.researcher_agent as re_
    checks = [
        (ca._CODING_SYSTEM_PROMPT, "Rhea"),
        (ra._REASONING_SYSTEM_PROMPT, "Sia"),
        (ha._RECRUITER_SYSTEM_PROMPT, "Myra"),
        (ma._ML_SYSTEM_PROMPT, "Nova"),
        (re_.ResearcherAgent.system_prompt, "Zoya"),
    ]
    for prompt, name in checks:
        assert f"You are {name}" in prompt, (name, prompt[:80])
        assert "NOT Zara" in prompt or "never as Zara" in prompt or "not as Zara" in prompt, name


def _run_all():
    import asyncio
    passed = failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                if asyncio.iscoroutinefunction(fn):
                    asyncio.run(fn())
                else:
                    fn()
                print(f"PASS {name}")
                passed += 1
            except Exception as e:
                print(f"FAIL {name}: {e}")
                failed += 1
    print(f"\n{passed} passed, {failed} failed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
