"""Delegation guard: when gemma NARRATES a hand-off ("Sia's on it…")
without actually calling run_agent, the gateway fires the delegation so
the agent really runs and delivers — fixing "the reasoner isn't doing
its job" (it was never being invoked).

Standalone test (repo convention — needs requests/full Gateway → phone)."""
import asyncio
import os
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ── isolation: this test must not write into the LIVE agent workspace ──────
# Firing the guard calls the real run_agent, which saves a result file and
# records agent status. Unisolated, every run dropped fabricated
# "[coder] handled: ..." entries into agent_workspaces/coder/results/ and into
# the agent-status feed the PWA renders. On 2026-08-05 those fakes were
# mistaken for Rhea genuinely working — the test polluted the very system
# built to answer "is she making this up?".
#
# AGENT_WORKSPACE_ROOT is read at IMPORT time by core.agent_workspace, so it
# has to be set before the project imports below.
_TMP_ROOT = tempfile.mkdtemp(prefix="zara-test-delegation-")
os.environ["AGENT_WORKSPACE_ROOT"] = str(Path(_TMP_ROOT) / "agent_workspaces")
# THIRD side effect: run_agent pushes "Rhea finished" to the PWA, which
# forwards it to Owner's PHONE. Isolating the workspace and the status file
# did not stop that — 18 pushes quoting these fixtures stacked on his lock
# screen on 2026-08-05. A test must never notify a human.
os.environ["ZARA_DISABLE_AGENT_PUSH"] = "1"

from gateway import Gateway, GatewayConfig, CallContext, Session

# agent_status resolves DATA_DIR at call time, so redirect it here rather than
# via env — keeps the real .agent_data (jobs.db, cron.db) untouched.
from core import agent_status as _agent_status
_agent_status._path = lambda: str(Path(_TMP_ROOT) / "agent_status.json")
from gateway.agent_loop import LLMResponse


class FakeClient:
    def __init__(self):
        self.messages = []

    async def send_message(self, chat_id, text):
        self.messages.append((chat_id, text))

    async def send_file(self, chat_id, path, caption=None):
        pass


class FakeResult:
    def __init__(self, text, tool_calls=None):
        self.assistant_text = text
        self.tool_calls = tool_calls or []


def _install_fake_subagents():
    prior = sys.modules.get("agents.subagent_base")
    fake = types.ModuleType("agents.subagent_base")

    class SubAgentResult:
        def __init__(self, output, status="success", files=None):
            self.output = output
            self.status = status
            self.files = files or []

    class SubAgentRunner:
        @staticmethod
        async def run(name, task, context=None, chat_id=None):
            return SubAgentResult(f"[{name}] handled: {task}")

    aliases = {"sia": "reasoner", "rhea": "coder", "zoya": "researcher",
               "myra": "recruiter", "nova": "ml_intern"}

    def pet_name(canonical):
        rev = {v: k for k, v in aliases.items()}
        return rev.get(canonical, canonical).replace("_", " ").title()

    def format_agent_delivery(canonical, output, status="success"):
        pet = pet_name(canonical)
        body = (output or "").strip() or "(no output)"
        if status == "success":
            return f"{pet}'s done 👇\n\n{body}"
        return f"⚠️ {pet} hit a snag:\n\n{body}"

    fake.SubAgentResult = SubAgentResult
    fake.SubAgentRunner = SubAgentRunner
    fake._AGENT_ALIASES = aliases
    fake.pet_name = pet_name
    fake.format_agent_delivery = format_agent_delivery

    # The gateway delivers through sab.deliver_agent_result(...), which the
    # real module grew during the async-delegation work. This fake never
    # gained it, so every delivery raised AttributeError inside the
    # background task, telethon_client.messages stayed empty, and FIVE tests
    # in this file went red — including test_work_guard_fires_on_inline_answer,
    # which is a test for the exact branch that had been dropped from
    # enforce_work_delegation. A suite red for long enough stops being read,
    # and that is how the regression survived. Keep this in step with
    # agents.subagent_base.deliver_agent_result.
    async def deliver_agent_result(client, chat_id, canonical, output,
                                   status="success", **_kw):
        if client is None or not chat_id:
            return
        await client.send_message(
            int(chat_id), format_agent_delivery(canonical, output, status))

    fake.deliver_agent_result = deliver_agent_result
    fake.telethon_client = FakeClient()
    sys.modules["agents.subagent_base"] = fake
    return fake, prior


def _restore(prior):
    if prior is not None:
        sys.modules["agents.subagent_base"] = prior
    else:
        sys.modules.pop("agents.subagent_base", None)


def _gw():
    async def llm(req):
        return LLMResponse(content="ok", tool_calls_raw=[], model=req.model)
    return Gateway(GatewayConfig(model="x", max_tool_rounds=1), llm)


async def _drain(gw):
    for _ in range(200):
        tasks = [t for t in gw._agent_tasks if not t.done()]
        if not tasks:
            return
        await asyncio.gather(*tasks, return_exceptions=True)


def test_fake_handoff_fires_real_delegation():
    async def go():
        fake, prior = _install_fake_subagents()
        try:
            gw = _gw()
            ctx = CallContext(gateway=gw, session=Session(chat_id=55), chat_id=55)
            res = FakeResult("Sia's on it — I'll bring back her recommendation soon.")
            await gw._enforce_claimed_delegation(res, "should I use a vector DB?", ctx, 55)
            await _drain(gw)
            msgs = fake.telethon_client.messages
            # the reasoner actually ran and delivered
            assert any("reasoner" in m and "vector DB" in m for _, m in msgs), msgs
        finally:
            _restore(prior)
    asyncio.run(go())


def test_real_run_agent_call_not_doubled():
    async def go():
        fake, prior = _install_fake_subagents()
        try:
            gw = _gw()
            ctx = CallContext(gateway=gw, session=Session(chat_id=7), chat_id=7)
            # this turn DID call run_agent → guard must not fire again
            res = FakeResult("Sia's on it!", tool_calls=[{"name": "run_agent"}])
            await gw._enforce_claimed_delegation(res, "task", ctx, 7)
            await _drain(gw)
            assert fake.telethon_client.messages == [], fake.telethon_client.messages
        finally:
            _restore(prior)
    asyncio.run(go())


def test_no_claim_no_fire():
    async def go():
        fake, prior = _install_fake_subagents()
        try:
            gw = _gw()
            ctx = CallContext(gateway=gw, session=Session(chat_id=8), chat_id=8)
            res = FakeResult("The answer is 42. Here's why: ...")
            await gw._enforce_claimed_delegation(res, "task", ctx, 8)
            await _drain(gw)
            assert fake.telethon_client.messages == [], fake.telethon_client.messages
        finally:
            _restore(prior)
    asyncio.run(go())


def test_claim_without_named_agent_does_not_fire():
    async def go():
        fake, prior = _install_fake_subagents()
        try:
            gw = _gw()
            ctx = CallContext(gateway=gw, session=Session(chat_id=9), chat_id=9)
            # hand-off phrase, no named agent, AND a task with no signal to
            # infer from → must stay unrouted.
            res = FakeResult("I'll get back to you on that shortly.")
            await gw._enforce_claimed_delegation(res, "task", ctx, 9)
            await _drain(gw)
            assert fake.telethon_client.messages == [], fake.telethon_client.messages
        finally:
            _restore(prior)
    asyncio.run(go())


def test_inferred_agent_routes_when_unnamed():
    """Hand-off phrase + no named agent, but the TASK is clearly coding →
    infer 'coder' and fire it (the previously-open gap)."""
    async def go():
        fake, prior = _install_fake_subagents()
        try:
            gw = _gw()
            ctx = CallContext(gateway=gw, session=Session(chat_id=21), chat_id=21)
            res = FakeResult("I'll look into it.")
            await gw._enforce_claimed_delegation(
                res, "fix the bug in the recall function and add a test", ctx, 21)
            await _drain(gw)
            assert any("coder" in m for _, m in fake.telethon_client.messages), \
                fake.telethon_client.messages
        finally:
            _restore(prior)
    asyncio.run(go())


def test_infer_agent_from_task_picks_specialist():
    from gateway.gateway import _infer_agent_from_task
    assert _infer_agent_from_task("debug this traceback in module foo") == "coder"
    assert _infer_agent_from_task("should i use a vector db, pros and cons") == "reasoner"
    assert _infer_agent_from_task("look up the latest news on llama") == "researcher"
    assert _infer_agent_from_task("screen this candidate's resume") == "recruiter"
    assert _infer_agent_from_task("write a qlora fine-tune training script") == "ml_intern"
    assert _infer_agent_from_task("hello how are you") is None


def test_canonical_name_also_routes():
    async def go():
        fake, prior = _install_fake_subagents()
        try:
            gw = _gw()
            ctx = CallContext(gateway=gw, session=Session(chat_id=11), chat_id=11)
            res = FakeResult("I've asked the reasoner to work on it.")
            await gw._enforce_claimed_delegation(res, "deep question", ctx, 11)
            await _drain(gw)
            assert any("reasoner" in m for _, m in fake.telethon_client.messages)
        finally:
            _restore(prior)
    asyncio.run(go())


def test_work_guard_fires_when_gemma_builds_it_itself():
    """gemma did the work with its OWN builder tool (write_file) and never
    delegated → the work guard routes it to the specialist."""
    async def go():
        fake, prior = _install_fake_subagents()
        try:
            gw = _gw()
            ctx = CallContext(gateway=gw, session=Session(chat_id=31), chat_id=31)
            res = FakeResult("Done, I created the file.",
                             tool_calls=[{"name": "write_file"}])
            await gw._enforce_work_delegation(
                res, "write a python script that parses the log", ctx, 31)
            await _drain(gw)
            assert any("coder" in m for _, m in fake.telethon_client.messages), \
                fake.telethon_client.messages
        finally:
            _restore(prior)
    asyncio.run(go())


def test_work_guard_fires_on_inline_answer():
    """gemma ANSWERED a deliverable-shaped ask inline (no tools, no claim)
    → work guard still routes it to the reasoner."""
    async def go():
        fake, prior = _install_fake_subagents()
        try:
            gw = _gw()
            ctx = CallContext(gateway=gw, session=Session(chat_id=32), chat_id=32)
            res = FakeResult("I'd go with SQLite because it's simpler.")
            await gw._enforce_work_delegation(
                res, "analyze whether I should use sqlite or postgres", ctx, 32)
            await _drain(gw)
            assert any("reasoner" in m for _, m in fake.telethon_client.messages), \
                fake.telethon_client.messages
        finally:
            _restore(prior)
    asyncio.run(go())


def test_work_guard_skips_casual_chat():
    """No work verb, no inferable specialist → leave gemma's reply alone."""
    async def go():
        fake, prior = _install_fake_subagents()
        try:
            gw = _gw()
            ctx = CallContext(gateway=gw, session=Session(chat_id=33), chat_id=33)
            res = FakeResult("Haha yeah that was a wild weekend 😄")
            await gw._enforce_work_delegation(
                res, "how was your weekend?", ctx, 33)
            await _drain(gw)
            assert fake.telethon_client.messages == [], fake.telethon_client.messages
        finally:
            _restore(prior)
    asyncio.run(go())


def test_work_guard_skips_when_already_delegated():
    """run_agent already fired this turn → work guard must not double-fire."""
    async def go():
        fake, prior = _install_fake_subagents()
        try:
            gw = _gw()
            ctx = CallContext(gateway=gw, session=Session(chat_id=34), chat_id=34)
            res = FakeResult("On it.", tool_calls=[{"name": "run_agent"}])
            await gw._enforce_work_delegation(
                res, "write a script to do X", ctx, 34)
            await _drain(gw)
            assert fake.telethon_client.messages == [], fake.telethon_client.messages
        finally:
            _restore(prior)
    asyncio.run(go())


def test_claim_guard_returns_true_when_it_fires():
    """The claim guard must report whether it fired so the work guard can
    skip (no conflicting double-delegation)."""
    async def go():
        fake, prior = _install_fake_subagents()
        try:
            gw = _gw()
            ctx = CallContext(gateway=gw, session=Session(chat_id=35), chat_id=35)
            res = FakeResult("Sia's on it.")
            fired = await gw._enforce_claimed_delegation(
                res, "should I use a vector DB?", ctx, 35)
            await _drain(gw)
            assert fired is True
            res2 = FakeResult("The answer is 42.")
            fired2 = await gw._enforce_claimed_delegation(res2, "what is 6*7?", ctx, 35)
            assert fired2 is False
        finally:
            _restore(prior)
    asyncio.run(go())


def _run_all():
    passed = failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
                passed += 1
            except Exception as e:
                import traceback
                print(f"FAIL {name}: {e}")
                traceback.print_exc()
                failed += 1
    print(f"\n{passed} passed, {failed} failed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
