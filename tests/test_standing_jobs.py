import asyncio
import json
import tempfile
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from core import autonomy, standing_jobs as sj


def _isolate():
    tmp = Path(tempfile.mkdtemp())
    sj._STORE_PATH = tmp / "jobs.json"
    sj._LOG_PATH = tmp / "log.jsonl"
    sj._busy = False
    return tmp


def _gateway(tools=("save_report",)):
    gw = MagicMock()
    gw.loop = MagicMock()
    gw.loop.run_turn = AsyncMock(return_value=MagicMock(
        assistant_text="", tool_calls=[{"name": t} for t in tools]))
    return gw


def _make_due(name):
    jobs = sj._load()
    for j in jobs:
        if j["name"] == name:
            j["next_fire"] = time.time() - 1
    sj._save(jobs)


def _drain():
    async def go(gw):
        out = await sj.tick(gw)
        await asyncio.gather(*list(sj._running))
        return out
    return go


def test_add_list_remove():
    _isolate()
    assert "added" in sj.add_job("LinkedIn Watch", "10 9 * * *", "check it")
    assert "linkedin-watch" in sj.list_jobs()
    assert "removed" in sj.remove_job("linkedin-watch")
    assert sj.list_jobs() == "no standing jobs"


def test_bad_input_is_refused():
    _isolate()
    assert sj.add_job("x", "not a schedule", "p").startswith("[error]")
    assert sj.add_job("", "0 9 * * *", "p").startswith("[error]")
    assert sj.add_job("x", "0 9 * * *", "").startswith("[error]")


def test_job_limit():
    _isolate()
    for i in range(sj.MAX_JOBS):
        sj.add_job(f"j{i}", "0 9 * * *", "p")
    assert sj.add_job("one-more", "0 9 * * *", "p").startswith("[error]")


def test_not_due_does_not_run():
    _isolate()
    sj.add_job("later", "0 9 * * *", "p")
    gw = _gateway()
    assert asyncio.run(_drain()(gw)) == ""
    gw.loop.run_turn.assert_not_awaited()


def test_due_job_runs_on_read_only_tools_and_reschedules():
    _isolate()
    sj.add_job("watch", "0 9 * * *", "do the thing")
    _make_due("watch")
    gw = _gateway()
    assert asyncio.run(_drain()(gw)) == "watch"
    args = gw.loop.run_turn.await_args
    assert "do the thing" in args.args[1]
    allowed = args.kwargs["ctx"].extras["tool_allowlist"]
    assert "save_report" in allowed and "scrape" in allowed
    for name in ("run_agent", "send_message", "run_command", "write_file", "commit_and_push",
                 "shorts_post", "add_standing_job", "set_proactive", "schedule_agent_task"):
        assert name not in allowed
    job = sj._load()[0]
    assert job["next_fire"] > time.time()
    assert job["last_status"] == "ran, nothing saved"  # the fake gateway ran no tools


def test_a_job_can_never_get_a_sending_tool_from_autonomy():
    assert "send_message" not in autonomy.QUIET_TOOLS
    assert "add_standing_job" in autonomy.QUIET_TOOLS


def test_once_job_runs_one_time():
    _isolate()
    sj.add_job("once", "", "p", run_at="2020-01-01T09:30:00+05:30")
    gw = _gateway()
    asyncio.run(_drain()(gw))
    asyncio.run(_drain()(gw))
    assert gw.loop.run_turn.await_count == 1


def test_one_job_per_tick_most_overdue_first():
    _isolate()
    sj.add_job("newer", "0 9 * * *", "p")
    sj.add_job("older", "0 9 * * *", "p")
    jobs = sj._load()
    jobs[0]["next_fire"] = time.time() - 10
    jobs[1]["next_fire"] = time.time() - 100
    sj._save(jobs)
    gw = _gateway()
    assert asyncio.run(_drain()(gw)) == "older"
    assert asyncio.run(_drain()(gw)) == "newer"


def test_failure_is_recorded_and_clears_busy():
    _isolate()
    sj.add_job("boom", "0 9 * * *", "p")
    _make_due("boom")
    gw = _gateway()
    gw.loop.run_turn = AsyncMock(side_effect=RuntimeError("nope"))
    asyncio.run(_drain()(gw))
    assert sj._load()[0]["last_status"] == "failed: RuntimeError"
    assert sj._busy is False


def test_daily_run_cap():
    tmp = _isolate()
    day = time.strftime("%Y-%m-%d")
    lines = [json.dumps({"day": day}) for _ in range(sj.MAX_RUNS_PER_DAY)]
    (tmp / "log.jsonl").write_text("\n".join(lines) + "\n")
    sj.add_job("capped", "0 9 * * *", "p")
    _make_due("capped")
    gw = _gateway()
    assert asyncio.run(_drain()(gw)) == ""
    gw.loop.run_turn.assert_not_awaited()


def test_report_needs_a_real_tool_result():
    tmp = _isolate()
    autonomy._REPORTS_DIR = tmp / "Zara"
    extras = {"tool_allowlist": frozenset()}
    # The FIRST save_report call (placeholder, no tool results yet) is accepted —
    # that's the whole point of saving early before external calls.
    out = autonomy.save_report("t", "made up report that is long enough to pass min length", extras)
    assert out.startswith("saved"), out
    assert extras.get("report_saved") is True
    assert (tmp / "Zara").exists()
    # A second save_report call with no tool results is refused.
    out2 = autonomy.save_report("t", "still nothing real yet — over fifty characters now.",
                                {**extras, "report_saved": True, "tools_ok": 0})
    assert out2.startswith("[refused]"), out2
    # With tools_ok=1, save_report is accepted.
    extras["tools_ok"] = 1
    extras["evidence"] = "real report here with enough content to pass the minimum length"
    assert autonomy.save_report("t", "real report here with enough content to pass the minimum length", extras).startswith("saved")


def test_report_flags_failed_tools():
    tmp = _isolate()
    autonomy._REPORTS_DIR = tmp / "Zara"
    extras = {"tool_allowlist": frozenset(), "tools_ok": 1, "failed_tools": ["scrape"],
              "evidence": "partly real report with enough content to pass the minimum length"}
    autonomy.save_report("t", "partly real report with enough content to pass the minimum length", extras)
    text = next((tmp / "Zara").glob("*.md")).read_text()
    assert "Unverified" in text and "scrape" in text


def test_chat_reports_are_not_gated():
    tmp = _isolate()
    autonomy._REPORTS_DIR = tmp / "Zara"
    assert autonomy.save_report("t", "chat report body", {}).startswith("saved")


def test_execute_keeps_score_only_in_unattended_runs():
    from gateway.agent_loop import AgentLoop
    from gateway.skill import CallContext
    loop = AgentLoop.__new__(AgentLoop)
    loop.registry = MagicMock()
    skill = MagicMock()
    skill.call = AsyncMock(return_value="data")
    loop.registry.get = MagicMock(return_value=skill)
    good = MagicMock()
    good.name = "scrape"
    bad = MagicMock()
    bad.name = "send_message"
    ctx = CallContext(extras={"tool_allowlist": frozenset({"scrape"})})
    asyncio.run(loop._execute(good, ctx))
    asyncio.run(loop._execute(bad, ctx))
    assert ctx.extras["tools_ok"] == 1 and ctx.extras["failed_tools"] == ["send_message"]
    chat = CallContext()
    asyncio.run(loop._execute(good, chat))
    assert "tools_ok" not in chat.extras


def test_model_only_sees_allowed_tools():
    from gateway.agent_loop import AgentLoop
    import inspect
    assert "tool_allowlist" in inspect.getsource(AgentLoop._build_system_message)


def test_notes_carry_to_the_next_run():
    _isolate()
    sj.add_job("watch", "0 9 * * *", "p")
    _make_due("watch")
    gw = _gateway()
    gw.loop.run_turn.return_value.assistant_text = "page said closed"
    asyncio.run(_drain()(gw))
    assert sj._load()[0]["notes"] == "page said closed"
    _make_due("watch")
    asyncio.run(_drain()(gw))
    assert "page said closed" in gw.loop.run_turn.await_args.args[1]


def test_a_report_with_no_evidence_does_not_count_as_saved():
    _isolate()
    sj.add_job("fake", "0 9 * * *", "p")
    _make_due("fake")
    gw = _gateway()
    asyncio.run(_drain()(gw))
    assert sj._load()[0]["last_status"] == "ran, nothing saved"


def test_report_ends_with_what_actually_ran():
    tmp = _isolate()
    autonomy._REPORTS_DIR = tmp / "Zara"
    extras = {"tool_allowlist": frozenset(), "tools_ok": 1,
              "tool_log": ["scrape https://a: ok", "browser_read https://b: FAILED"],
              "evidence": "report body with enough content to pass the minimum length"}
    autonomy.save_report("t", "report body with enough content to pass the minimum length", extras)
    text = next((tmp / "Zara").glob("*.md")).read_text()
    assert "What actually ran" in text and "https://b: FAILED" in text


def test_timeout_text_counts_as_a_failed_tool():
    from gateway.agent_loop import AgentLoop
    from gateway.skill import CallContext
    loop = AgentLoop.__new__(AgentLoop)
    loop.registry = MagicMock()
    skill = MagicMock()
    skill.call = AsyncMock(return_value="navigation timed out after 30s")
    loop.registry.get = MagicMock(return_value=skill)
    call = MagicMock()
    call.name = "browser_read"
    call.arguments = {"url": "https://x"}
    ctx = CallContext(extras={"tool_allowlist": frozenset({"browser_read"})})
    asyncio.run(loop._execute(call, ctx))
    assert "tools_ok" not in ctx.extras
    assert ctx.extras["tool_log"] == ["browser_read https://x: FAILED"]


def test_factory_log_only_reads_known_logs():
    tmp = _isolate()
    log = tmp / "run.log"
    log.write_text("telegram: sent, message 1\n")
    sj.FACTORY_LOGS["test"] = log
    assert "telegram: sent" in sj.factory_log("test")
    assert sj.factory_log("../../etc/passwd").startswith("[error]")
    del sj.FACTORY_LOGS["test"]


def test_channel_figures_come_from_the_data():
    extras = {}
    out = sj._summarise_channel(
        "job_id,url,posted_ts,title,views,likes,comments\n"
        "a,u,1,First,100,1,0\nb,u,2,Second,50,1,0\n", extras)
    assert "Shorts: 2; total views: 150; average: 75" in out
    assert extras["must_contain"] == ["2", "150"]


def test_a_report_that_contradicts_the_data_is_refused():
    tmp = _isolate()
    autonomy._REPORTS_DIR = tmp / "Zara"
    extras = {"tool_allowlist": frozenset(), "tools_ok": 1,
              "must_contain": ["222", "1806"], "verified": "Shorts: 222",
              "evidence": "Shorts: 222; total views: 1806"}
    assert autonomy.save_report("t", "10 shorts, 33,600 views", extras).startswith("[refused]")
    # Body must be at least 50 chars for unattended runs (MIN_REPORT_BODY)
    assert autonomy.save_report("t", "222 shorts and 1,806 views — this is a real report", extras).startswith("saved")
    assert "worked out by code" in next((tmp / "Zara").glob("*.md")).read_text()


def test_factory_log_verdict_blocks_a_false_alarm():
    tmp = _isolate()
    log = tmp / "run.log"
    log.write_text("draft\n  telegram: sent, message 1\n")
    sj.FACTORY_LOGS["test"] = log
    extras = {}
    out = sj.factory_log("test", extras)
    assert out.startswith("VERDICT: today's draft was sent")
    assert extras["refuse_report"]
    log.write_text("draft failed\n")
    extras = {}
    assert "NOT sent" in sj.factory_log("test", extras)
    assert "refuse_report" not in extras
    del sj.FACTORY_LOGS["test"]


def test_a_made_up_report_is_refused_and_named():
    tmp = _isolate()
    autonomy._REPORTS_DIR = tmp / "Zara"
    extras = {"tool_allowlist": frozenset(), "tools_ok": 1, "evidence": "linkedin draft sent"}
    # Body must be at least 50 chars for unattended runs (MIN_REPORT_BODY)
    out = autonomy.save_report("t", "Total views were 33,600 this week — this is a fake report", extras)
    assert out.startswith("[refused]") and "33600" in out
    assert not (tmp / "Zara").exists()


def test_refusals_stop_after_three():
    tmp = _isolate()
    autonomy._REPORTS_DIR = tmp / "Zara"
    extras = {"tool_allowlist": frozenset(), "tools_ok": 1, "evidence": "nothing"}
    # Body must be at least 50 chars for unattended runs (MIN_REPORT_BODY)
    fake_report = "views 9999 but this is a longer fake report to pass min length"
    for _ in range(3):
        assert "aren't backed" in autonomy.save_report("t", fake_report, extras)
    assert "End this run" in autonomy.save_report("t", fake_report, extras)


def test_verdict_parsing():
    from core.report_check import parse_verdict
    assert parse_verdict("CLEAN") == []
    assert parse_verdict("clean.") == []
    assert parse_verdict("UNSUPPORTED: views doubled\nunsupported: new record") == ["views doubled", "new record"]
    assert parse_verdict("I think it looks mostly fine") is None
    assert parse_verdict("") is None


def test_suggestions_never_reach_the_sceptic():
    from core.report_check import strip_own_section
    body = "## Facts\nreal line\n## My suggestions\nmy idea\n## More\nanother fact"
    out = strip_own_section(body)
    assert "my idea" not in out and "real line" in out and "another fact" in out


def test_sceptic_sends_report_and_evidence_to_a_model():
    from core.report_check import sceptic_check
    from gateway.agent_loop import LLMResponse
    seen = {}
    async def llm(req):
        seen["req"] = req
        return LLMResponse(content="UNSUPPORTED: traffic tripled")
    out = asyncio.run(sceptic_check(llm, "other-model", "traffic tripled", "views 100"))
    assert out == ["traffic tripled"]
    assert seen["req"].model == "other-model"
    assert "views 100" in seen["req"].messages[1]["content"]


def _registered_save_report():
    from core.autonomy import save_report  # noqa: F401
    from gateway.skill import CallContext
    return CallContext


def test_corrections_reach_the_next_run():
    _isolate()
    sj.add_job("watch", "0 9 * * *", "p")
    sj._finish("watch", "ran, nothing saved", "", ["views tripled"])
    _make_due("watch")
    gw = _gateway()
    asyncio.run(_drain()(gw))
    assert "views tripled" in gw.loop.run_turn.await_args.args[1]


def test_corrections_are_capped():
    _isolate()
    sj.add_job("watch", "0 9 * * *", "p")
    sj._finish("watch", "x", "", [f"line {i}" for i in range(20)])
    assert len(sj._load()[0]["corrections"]) == sj.MAX_CORRECTIONS


def test_sceptic_failure_marks_the_report():
    tmp = _isolate()
    autonomy._REPORTS_DIR = tmp / "Zara"
    extras = {"tool_allowlist": frozenset(), "tools_ok": 1, "evidence": "views 100 report with enough content to pass the minimum length",
              "sceptic_failed": True}
    autonomy.save_report("t", "views 100 report with enough content to pass the minimum length", extras)
    assert "Not reviewed" in next((tmp / "Zara").glob("*.md")).read_text()


def test_required_report_gets_one_more_turn():
    _isolate()
    sj.add_job("must", "0 9 * * *", "p")
    jobs = sj._load()
    jobs[0]["must_report"] = True
    sj._save(jobs)
    _make_due("must")
    gw = _gateway()

    async def turn(session, text, ctx=None):
        ctx.extras["tools_ok"] = 1
        if session.tool_allowlist == sj.SAVE_ONLY:
            ctx.extras["report_saved"] = True
        return MagicMock(assistant_text="", tool_calls=[{"name": "deep_research"}])
    gw.loop.run_turn = AsyncMock(side_effect=turn)
    asyncio.run(_drain()(gw))
    assert gw.loop.run_turn.await_count == 2
    assert "save_report" in gw.loop.run_turn.await_args.args[1]


def test_extra_turn_can_only_save():
    _isolate()
    sj.add_job("must", "0 9 * * *", "p")
    jobs = sj._load()
    jobs[0]["must_report"] = True
    sj._save(jobs)
    _make_due("must")
    gw = _gateway()
    seen = []

    async def turn(session, text, ctx=None):
        ctx.extras["tools_ok"] = 1
        seen.append((session.tool_allowlist, ctx.extras["tool_allowlist"]))
        if session.tool_allowlist == sj.SAVE_ONLY:
            ctx.extras["report_saved"] = True
        return MagicMock(assistant_text="", tool_calls=[{"name": "deep_research"}])
    gw.loop.run_turn = AsyncMock(side_effect=turn)
    asyncio.run(_drain()(gw))
    assert "deep_research" in seen[0][0]
    assert seen[1] == (sj.SAVE_ONLY, sj.SAVE_ONLY)
    logged = json.loads(sj._LOG_PATH.read_text().splitlines()[-1])
    assert logged["tools"] == ["deep_research", "deep_research"]


def test_advice_job_saves_with_a_label_and_no_evidence():
    tmp = _isolate()
    autonomy._REPORTS_DIR = tmp / "Zara"
    # Body must be at least 50 chars for unattended runs (MIN_REPORT_BODY)
    assert autonomy.save_report("t", "practise PPDT today — this is coaching advice for today", {
        "tool_allowlist": frozenset(), "advice_only": True}).startswith("saved")
    assert "Nothing here was checked" in next((tmp / "Zara").glob("*.md")).read_text()


def test_normal_job_is_still_refused_with_no_evidence():
    tmp = _isolate()
    autonomy._REPORTS_DIR = tmp / "Zara"
    assert autonomy.save_report("t", "x", {
        "tool_allowlist": frozenset(), "advice_only": False}).startswith("[refused]")


def _outbox(tmp):
    sj._OUTBOX_PATH = tmp / "outbox.json"


def test_saved_report_is_queued_for_telegram_and_refused_one_is_not():
    tmp = _isolate()
    _outbox(tmp)
    real_quiet = sj._is_quiet
    sj._is_quiet = lambda hour: True  # keep the queue from flushing mid-test
    sj.add_job("a", "0 9 * * *", "p")
    _make_due("a")
    gw = _gateway()

    async def saved(session, text, ctx=None):
        ctx.extras["report_saved"] = True
        ctx.extras["report_path"] = "/tmp/x.md"
        return MagicMock(assistant_text="", tool_calls=[])
    gw.loop.run_turn = AsyncMock(side_effect=saved)
    asyncio.run(_drain()(gw))
    assert json.loads(sj._OUTBOX_PATH.read_text()) == [{"name": "a", "path": "/tmp/x.md"}]
    sj.add_job("b", "0 9 * * *", "p")
    _make_due("b")
    gw2 = _gateway()
    try:
        asyncio.run(_drain()(gw2))
        assert len(json.loads(sj._OUTBOX_PATH.read_text())) == 1
    finally:
        sj._is_quiet = real_quiet


def _report(tmp, name="r.md", body="# T\n\nFound it\n\n---\nWhat actually ran:\n- x: ok\n"):
    p = tmp / name
    p.write_text(body)
    return str(p)


def test_outbox_sends_preview_without_the_footer(monkeypatch):
    tmp = _isolate()
    _outbox(tmp)
    sj._OUTBOX_PATH.write_text(json.dumps([{"name": "a", "path": _report(tmp)}]))
    monkeypatch.setattr(sj, "_is_quiet", lambda h: False)
    sent = []

    async def send(t):
        sent.append(t)
    assert asyncio.run(sj.flush_outbox(send)) == 1
    assert "Found it" in sent[0] and "What actually ran" not in sent[0] and "Zara/r.md" in sent[0]
    assert json.loads(sj._OUTBOX_PATH.read_text()) == []


def test_outbox_waits_during_quiet_hours(monkeypatch):
    tmp = _isolate()
    _outbox(tmp)
    sj._OUTBOX_PATH.write_text(json.dumps([{"name": "a", "path": _report(tmp)}]))
    monkeypatch.setattr(sj, "_is_quiet", lambda h: True)
    send = AsyncMock()
    assert asyncio.run(sj.flush_outbox(send)) == 0
    send.assert_not_awaited()
    assert len(json.loads(sj._OUTBOX_PATH.read_text())) == 1


def test_quiet_hours_boundaries():
    assert sj._is_quiet(23) and sj._is_quiet(2) and sj._is_quiet(7)
    assert not sj._is_quiet(8) and not sj._is_quiet(22)


def test_failed_send_keeps_the_report_for_retry(monkeypatch):
    tmp = _isolate()
    _outbox(tmp)
    sj._OUTBOX_PATH.write_text(json.dumps([{"name": "a", "path": _report(tmp)}]))
    monkeypatch.setattr(sj, "_is_quiet", lambda h: False)
    send = AsyncMock(side_effect=ConnectionError("down"))
    assert asyncio.run(sj.flush_outbox(send)) == 0
    assert len(json.loads(sj._OUTBOX_PATH.read_text())) == 1


def test_outbox_sends_at_most_three_at_a_time_and_caps_the_day(monkeypatch):
    tmp = _isolate()
    _outbox(tmp)
    items = [{"name": str(i), "path": _report(tmp, f"{i}.md")} for i in range(20)]
    sj._OUTBOX_PATH.write_text(json.dumps(items))
    monkeypatch.setattr(sj, "_is_quiet", lambda h: False)
    send = AsyncMock()
    assert asyncio.run(sj.flush_outbox(send)) == 3
    for _ in range(10):
        asyncio.run(sj.flush_outbox(send))
    assert send.await_count == sj.MESSAGES_PER_DAY


def test_jobs_still_cannot_send_directly():
    allowed = sj._job_tools()
    for name in ("send_message", "run_agent", "run_command", "write_file"):
        assert name not in allowed


def test_a_plan_with_no_tool_call_gets_one_nudge():
    _isolate()
    sj.add_job("lazy", "0 9 * * *", "p")
    _make_due("lazy")
    gw = _gateway()
    replies = [MagicMock(assistant_text="Use deep_research.", tool_calls=[]),
               MagicMock(assistant_text="done", tool_calls=[{"name": "deep_research"}])]
    gw.loop.run_turn = AsyncMock(side_effect=replies)
    asyncio.run(_drain()(gw))
    assert gw.loop.run_turn.await_count == 2
    assert "called no tool" in gw.loop.run_turn.await_args.args[1]
    logged = json.loads(sj._LOG_PATH.read_text().splitlines()[-1])
    assert logged["tools"] == ["deep_research"]


def test_linkedin_drafts_go_to_the_chat_with_their_id(tmp_path, monkeypatch):
    inbox = tmp_path / "li.json"
    inbox.write_text(json.dumps([{"job": "0331f21bxxxx", "text": "Post body", "formula": "Hook"}]))
    monkeypatch.setattr(sj, "LINKEDIN_INBOX", inbox)
    monkeypatch.setattr(sj, "_is_quiet", lambda hour: False)
    sent = []

    async def send(text):
        sent.append(text)
    assert asyncio.run(sj.flush_linkedin_drafts(send)) == 1
    assert "LinkedIn draft 0331f21b" in sent[0] and "Post body" in sent[0] and '"send"' in sent[0]
    assert json.loads(inbox.read_text()) == []


def test_linkedin_drafts_wait_out_quiet_hours(tmp_path, monkeypatch):
    inbox = tmp_path / "li.json"
    inbox.write_text(json.dumps([{"job": "a", "text": "t"}]))
    monkeypatch.setattr(sj, "LINKEDIN_INBOX", inbox)
    monkeypatch.setattr(sj, "_is_quiet", lambda hour: True)
    assert asyncio.run(sj.flush_linkedin_drafts(lambda t: None)) == 0
    assert len(json.loads(inbox.read_text())) == 1


def test_extra_turn_carries_the_evidence_and_retries_once():
    _isolate()
    sj.add_job("must", "0 9 * * *", "p")
    jobs = sj._load()
    jobs[0]["must_report"] = True
    sj._save(jobs)
    _make_due("must")
    gw = _gateway()
    prompts = []

    async def turn(session, text, ctx=None):
        ctx.extras["tools_ok"] = 1
        ctx.extras["evidence"] = "FOUND-ARTICLE https://example.com/a"
        prompts.append(text)
        return MagicMock(assistant_text="", tool_calls=[])
    gw.loop.run_turn = AsyncMock(side_effect=turn)
    asyncio.run(_drain()(gw))
    # the job turn, the no-tool nudge, then two save-only attempts
    assert len(prompts) == 4
    assert "https://example.com/a" in prompts[2] and "https://example.com/a" in prompts[3]


def test_jobs_read_only_saved_tool_results(tmp_path=None):
    from gateway.agent_loop import AgentLoop
    from gateway.skill import CallContext
    root = Path(tempfile.mkdtemp()).resolve()
    saved = root / "reach_read-1.txt"
    saved.write_text("x")
    loop = AgentLoop.__new__(AgentLoop)
    loop.registry = MagicMock()
    skill = MagicMock()
    skill.call = AsyncMock(return_value="data")
    loop.registry.get = MagicMock(return_value=skill)
    ctx = CallContext(extras={"tool_allowlist": frozenset({"read_file"}), "read_roots": [root]})
    ok = MagicMock(); ok.name = "read_file"; ok.arguments = {"path": str(saved)}
    bad = MagicMock(); bad.name = "read_file"; bad.arguments = {"path": "/etc/passwd"}
    sneaky = MagicMock(); sneaky.name = "read_file"; sneaky.arguments = {"path": str(root / ".." / "x")}
    assert asyncio.run(loop._execute_tool(ok, ctx)) == "data"
    assert asyncio.run(loop._execute_tool(bad, ctx)).startswith("[blocked]")
    assert asyncio.run(loop._execute_tool(sneaky, ctx)).startswith("[blocked]")
    assert "read_file" in sj._job_tools()
