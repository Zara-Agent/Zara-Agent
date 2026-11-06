"""run_agent async delegation: a sub-agent runs in the BACKGROUND and
its result is DELIVERED to the chat as a follow-up — fixing the old
synchronous path where a long run could time out and the orchestrator
would promise a result that never arrived.

Covers:
  - run_agent returns a 'Started …' confirmation IMMEDIATELY (no block)
  - the background job delivers the real result to the telethon client
  - an erroring agent delivers an honest '⚠️ … hit a problem' message
  - de-dup: a second call for the same (agent, chat) while one is
    in-flight does NOT spawn a duplicate run
  - no chat_id → synchronous fallback (returns the result inline)

Standalone test (repo convention — no pytest framework)."""
import asyncio
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gateway import Gateway, GatewayConfig, CallContext, Session
from gateway.agent_loop import LLMResponse


# ---- fakes -----------------------------------------------------------------

class FakeClient:
    """Captures what would be sent to Telegram."""
    def __init__(self):
        self.messages = []   # (chat_id, text)
        self.files = []      # (chat_id, path)

    async def send_message(self, chat_id, text):
        self.messages.append((chat_id, text))

    async def send_file(self, chat_id, path, caption=None):
        self.files.append((chat_id, path))


def _install_fake_subagents(monkey_result=None, *, delay=0.0, raises=False):
    """Replace agents.subagent_base with a controllable fake and return
    (fake, prior). The prior sys.modules entry (possibly None) is
    restored by the caller. We never import the real module — it pulls
    `requests`, which isn't needed (and isn't installed on the dev box)."""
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
            if delay:
                await asyncio.sleep(delay)
            if raises:
                raise RuntimeError("kaboom")
            return monkey_result or SubAgentResult(f"answer for: {task}")

    # The gateway delivers via subagent_base.format_agent_delivery — mirror
    # it here (added after this test was first written) so the fake module
    # is complete and deliveries actually render.
    def _pet(canon):
        return {"coder": "Rhea", "reasoner": "Sia"}.get(canon, canon.capitalize())

    def format_agent_delivery(canonical, output, status="success"):
        pet = _pet(canonical)
        body = (output or "").strip() or "(no output)"
        if status == "success":
            return f"Here's what {pet} put together 👇\n\n{body}"
        return f"⚠️ {pet} hit a snag:\n\n{body}"

    fake.SubAgentResult = SubAgentResult
    fake.SubAgentRunner = SubAgentRunner
    fake._AGENT_ALIASES = {"rhea": "coder", "sia": "reasoner"}
    fake.pet_name = _pet
    fake.format_agent_delivery = format_agent_delivery

    # gateway._deliver_agent_result delegates the TEXT send to this. Without
    # it the background job raises AttributeError and every delivery
    # assertion in this file fails with an empty inbox.
    async def deliver_agent_result(client, chat_id, canonical,
                                   output, status="success", **_kw):
        if client is None or not chat_id:
            return
        await client.send_message(
            int(chat_id), format_agent_delivery(canonical, output, status))

    fake.deliver_agent_result = deliver_agent_result
    fake.telethon_client = FakeClient()
    sys.modules["agents.subagent_base"] = fake
    return fake, prior


def _gateway():
    async def llm(req):
        return LLMResponse(content="ok", tool_calls_raw=[], model=req.model)
    return Gateway(GatewayConfig(model="x", max_tool_rounds=1), llm)


def _run_agent_skill(gw):
    sk = gw.registry.get("run_agent")
    assert sk is not None, "run_agent skill missing"
    return sk


async def _drain(gw):
    """Await all in-flight background agent jobs, re-raising any failure.

    This used to gather(return_exceptions=True) and drop what it caught, so
    a background job that died looked exactly like one that delivered
    nothing. That hid an AttributeError in the delivery path for weeks and
    made three tests here fail for a reason none of them named. A job that
    raises should fail the test with ITS traceback.
    """
    for _ in range(200):
        tasks = [t for t in gw._agent_tasks if not t.done()]
        if not tasks:
            return
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for r in results:
            if isinstance(r, BaseException):
                raise AssertionError(
                    "background agent job raised: %s: %s" % (type(r).__name__, r)
                ) from r
    raise AssertionError("background jobs never finished")


# ---- tests -----------------------------------------------------------------

def test_returns_started_immediately_and_delivers():
    async def go():
        fake, prior = _install_fake_subagents()
        try:
            gw = _gateway()
            sk = _run_agent_skill(gw)
            ctx = CallContext(gateway=gw, session=Session(chat_id=55), chat_id=55)
            out = await sk.call({"agent_name": "rhea", "task": "fix the bug"}, ctx=ctx)
            assert "Started" in out and "Rhea" in out, out
            # nothing delivered yet (background hasn't run)
            await _drain(gw)
            msgs = fake.telethon_client.messages
            assert any("Rhea" in m and "fix the bug" in m for _, m in msgs), msgs
            assert msgs[0][0] == 55, msgs
        finally:
            if prior is not None:
                sys.modules["agents.subagent_base"] = prior
            else:
                sys.modules.pop("agents.subagent_base", None)
    asyncio.run(go())


def test_error_is_delivered_honestly():
    async def go():
        fake, prior = _install_fake_subagents(raises=True)
        try:
            gw = _gateway()
            sk = _run_agent_skill(gw)
            ctx = CallContext(gateway=gw, session=Session(chat_id=7), chat_id=7)
            out = await sk.call({"agent_name": "sia", "task": "think"}, ctx=ctx)
            assert "Started" in out, out
            await _drain(gw)
            msgs = fake.telethon_client.messages
            assert any("hit a snag" in m for _, m in msgs), msgs
        finally:
            if prior is not None:
                sys.modules["agents.subagent_base"] = prior
            else:
                sys.modules.pop("agents.subagent_base", None)
    asyncio.run(go())


def test_dedup_blocks_concurrent_duplicate():
    async def go():
        fake, prior = _install_fake_subagents(delay=0.2)
        try:
            gw = _gateway()
            sk = _run_agent_skill(gw)
            ctx = CallContext(gateway=gw, session=Session(chat_id=9), chat_id=9)
            first = await sk.call({"agent_name": "rhea", "task": "long job"}, ctx=ctx)
            second = await sk.call({"agent_name": "rhea", "task": "long job"}, ctx=ctx)
            assert "Started" in first, first
            assert "already working" in second, second
            await _drain(gw)
            # exactly one delivery
            deliveries = [m for _, m in fake.telethon_client.messages
                          if "put together" in m or "hit a snag" in m]
            assert len(deliveries) == 1, deliveries
        finally:
            if prior is not None:
                sys.modules["agents.subagent_base"] = prior
            else:
                sys.modules.pop("agents.subagent_base", None)
    asyncio.run(go())


def test_no_chat_runs_synchronously_inline():
    async def go():
        fake, prior = _install_fake_subagents()
        try:
            gw = _gateway()
            sk = _run_agent_skill(gw)
            ctx = CallContext(gateway=gw, session=Session(chat_id=0), chat_id=None)
            out = await sk.call({"agent_name": "sia", "task": "plan it"}, ctx=ctx)
            # inline: the actual result, not a 'Started' confirmation
            assert "answer for: plan it" in out, out
            assert "Started" not in out, out
            # nothing pushed to telegram in the sync path
            assert fake.telethon_client.messages == []
        finally:
            if prior is not None:
                sys.modules["agents.subagent_base"] = prior
            else:
                sys.modules.pop("agents.subagent_base", None)
    asyncio.run(go())


def test_missing_args_error():
    async def go():
        fake, prior = _install_fake_subagents()
        try:
            gw = _gateway()
            sk = _run_agent_skill(gw)
            ctx = CallContext(gateway=gw, session=Session(chat_id=1), chat_id=1)
            out = await sk.call({"agent_name": "", "task": "x"}, ctx=ctx)
            assert "agent_name is required" in out, out
            out2 = await sk.call({"agent_name": "rhea", "task": ""}, ctx=ctx)
            assert "task is required" in out2, out2
        finally:
            if prior is not None:
                sys.modules["agents.subagent_base"] = prior
            else:
                sys.modules.pop("agents.subagent_base", None)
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
