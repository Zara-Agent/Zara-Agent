"""Scheduled-agent tasks: run a sub-agent on a schedule and deliver its
real output (the missing piece behind 'give me tech/ML news at 10am/10pm').

Standalone test (repo convention): each test_* runs under _run_all()."""
import asyncio
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cron import scheduled_agents as sa
from cron.schedule import CronError


def _fresh_store():
    """Point the module at a throwaway store file."""
    d = tempfile.mkdtemp()
    sa._STORE_PATH = Path(d) / "scheduled_agents.json"


class FakeClient:
    def __init__(self):
        self.messages = []
        self.files = []

    async def send_message(self, chat_id, text):
        self.messages.append((chat_id, text))

    async def send_file(self, chat_id, path, caption=None):
        self.files.append((chat_id, path))


def test_resolve_agent():
    assert sa._resolve_agent("zoya") == "researcher"
    assert sa._resolve_agent("Nova") == "ml_intern"
    assert sa._resolve_agent("coder") == "coder"
    assert sa._resolve_agent("bogus") is None


def test_add_validates_agent():
    _fresh_store()
    try:
        sa.add_task(7, "0 10 * * *", "nobody", "do a thing")
        assert False, "should have raised"
    except ValueError:
        pass


def test_add_validates_schedule():
    _fresh_store()
    try:
        sa.add_task(7, "not a cron", "researcher", "news")
        assert False, "should have raised"
    except CronError:
        pass


def test_comma_schedule_ok():
    """'0 10,22 * * *' (10am & 10pm) must be accepted — the news case."""
    _fresh_store()
    item = sa.add_task(7, "0 10,22 * * *", "zoya", "tech news")
    assert item["agent"] == "researcher"
    assert item["schedule"] == "0 10,22 * * *"


def test_add_list_cancel():
    _fresh_store()
    a = sa.add_task(7, "@every 6h", "researcher", "tech news")
    b = sa.add_task(7, "@every 6h", "ml_intern", "ml news")
    sa.add_task(99, "@every 6h", "coder", "other chat")
    mine = sa.list_tasks(7)
    assert len(mine) == 2, mine
    assert sa.cancel_task(a["id"], 7) is True
    assert len(sa.list_tasks(7)) == 1
    # can't cancel another chat's task
    assert sa.cancel_task(b["id"], 99) is False


def test_tick_fires_due_and_delivers():
    """A due task runs its agent and delivers a clean, framed result."""
    async def go():
        _fresh_store()
        fake = FakeClient()
        sa.telethon_client = fake
        sa.gateway = object()  # truthy; SubAgentRunner is stubbed below

        # stub the agent run
        import agents.subagent_base as base

        class _R:
            output = "• OpenAI shipped X\n• Nvidia announced Y"
            status = "success"
            files = []

        orig = base.SubAgentRunner.run

        async def fake_run(agent, task, ctx=None, chat_id=None):
            return _R()

        base.SubAgentRunner.run = staticmethod(fake_run)
        try:
            item = sa.add_task(7, "@every 6h", "zoya", "tech news")
            # force it due
            data = sa._load()
            data[0]["next_fire"] = time.time() - 1
            sa._save(data)

            status = await sa.tick()
            assert "fired 1" in status, status
            # drain the background delivery job
            for _ in range(200):
                live = [t for t in sa._running if not t.done()]
                if not live:
                    break
                await asyncio.gather(*live, return_exceptions=True)

            assert fake.messages, "no result delivered"
            _, msg = fake.messages[0]
            assert "OpenAI shipped X" in msg, msg
            assert "Zoya" in msg, msg            # framed in Zara's voice
            assert "agent_workspaces" not in msg  # no plumbing
            assert "✅" not in msg                # no raw envelope
            # rescheduled into the future
            assert sa._load()[0]["next_fire"] > time.time()
        finally:
            base.SubAgentRunner.run = orig
    asyncio.run(go())


def test_tick_skips_future():
    async def go():
        _fresh_store()
        fake = FakeClient()
        sa.telethon_client = fake
        sa.gateway = object()
        sa.add_task(7, "0 10,22 * * *", "zoya", "tech news")  # next fire is future
        status = await sa.tick()
        assert status in ("none due", "no scheduled agents"), status
        assert fake.messages == []
    asyncio.run(go())


def test_format_delivery_clean():
    from agents.subagent_base import format_agent_delivery
    ok = format_agent_delivery("researcher", "• item one\n• item two", "success")
    assert ok.startswith("Zoya"), ok
    assert "• item one" in ok
    assert "agent_workspaces" not in ok
    err = format_agent_delivery("coder", "boom", "error")
    assert "snag" in err.lower()
    assert "Rhea" in err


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
