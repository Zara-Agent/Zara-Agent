"""
tests/test_gateway.py — 25+ tests for the gateway package.

Strategy: use a mock LLM that returns canned responses.  This lets us
exercise the whole agent loop without spinning up Ollama.

Covers:
  skill        — Skill.call, sync/async dispatch, schema, ctx detection
  registry     — add/remove/get, search, always_on, hot-reload
  session      — turn buffering, extras, facts, stats
  mutation     — dry-run, apply_text_change (with rollback), apply_full_write
  agent_loop   — single round, multi-round, validation reprompt, max rounds
  gateway      — handle_user_message, session persistence
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from protocol import (  # noqa
    SystemMessage, UserMessage, AssistantMessage, ToolMessage,
)
from gateway import (
    Skill, CallContext, SkillRegistry, Session,
    MutationLog, MutationRecord,
    apply_text_change, apply_full_write, dry_run_python,
    AgentLoop, LLMRequest, LLMResponse, TurnResult, make_mock_llm,
    Gateway, GatewayConfig,
)


# ---------------------------------------------------------------------------
# Skill tests
# ---------------------------------------------------------------------------

def test_skill_call_sync():
    def add(args, *, ctx):
        return args["a"] + args["b"]
    s = Skill(
        name="add", description="add two ints",
        parameters={"properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]},
        fn=add,
    )
    result = asyncio.run(s.call({"a": 2, "b": 3}))
    assert result == 5


def test_skill_call_async():
    async def add(args, *, ctx):
        return args["a"] + args["b"]
    s = Skill(
        name="add", description="add two ints",
        parameters={"properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]},
        fn=add,
    )
    result = asyncio.run(s.call({"a": 10, "b": 20}))
    assert result == 30


def test_skill_rejects_bad_name():
    try:
        Skill(name="bad name!", description="x", parameters={}, fn=lambda a: None)
    except ValueError:
        return
    raise AssertionError("should have raised")


def test_skill_spec_format():
    def f(args, *, ctx): pass
    s = Skill(
        name="f", description="d",
        parameters={"properties": {"x": {"type": "string"}}, "required": ["x"]},
        fn=f,
    )
    spec = s.spec()
    assert spec["name"] == "f"
    assert spec["parameters"]["type"] == "object"
    assert spec["parameters"]["required"] == ["x"]


# ---------------------------------------------------------------------------
# Registry tests
# ---------------------------------------------------------------------------

def test_registry_add_get_remove():
    reg = SkillRegistry()
    s = Skill("f", "d", {"properties": {}, "required": []}, lambda a: 1)
    reg.add(s)
    assert reg.has("f")
    assert reg.get("f") is s
    assert len(reg) == 1
    assert reg.remove("f")
    assert not reg.has("f")


def test_registry_always_on_filter():
    reg = SkillRegistry()
    a = Skill("a", "d", {}, lambda a: 1, always_on=True)
    b = Skill("b", "d", {}, lambda a: 1, always_on=False)
    reg.add(a); reg.add(b)
    assert reg.always_on() == [a]
    assert reg.long_tail() == [b]


def test_registry_search_relevance():
    reg = SkillRegistry()
    reg.add(Skill("send_message", "Send a Telegram message", {}, lambda a: 1, tags=["telegram"]))
    reg.add(Skill("read_file", "Read a file", {}, lambda a: 1, tags=["introspect"]))
    reg.add(Skill("search_web", "Search the web", {}, lambda a: 1, tags=["web"]))
    hits = reg.search("telegram message")
    assert hits[0].name == "send_message"


def test_registry_search_empty_query_returns_all():
    reg = SkillRegistry()
    for n in ("a", "b", "c"):
        reg.add(Skill(n, "d", {}, lambda a: 1))
    hits = reg.search("", limit=10)
    assert len(hits) == 3


def test_registry_describe_full_schema():
    reg = SkillRegistry()
    reg.add(Skill("f", "d", {"properties": {"x": {"type": "string"}}, "required": ["x"]}, lambda a: 1, category="meta"))
    d = reg.describe("f")
    assert d["name"] == "f"
    assert d["category"] == "meta"
    assert d["required"] == ["x"]
    assert d["parameters"]["properties"]["x"]["type"] == "string"


def test_registry_specs_for_always_on():
    reg = SkillRegistry()
    reg.add(Skill("a", "d", {}, lambda a: 1, always_on=True))
    reg.add(Skill("b", "d", {}, lambda a: 1, always_on=False))
    specs = reg.specs_for_always_on()
    assert len(specs) == 1
    assert specs[0]["name"] == "a"


# ---------------------------------------------------------------------------
# Session tests
# ---------------------------------------------------------------------------

def test_session_buffers_turns():
    s = Session(chat_id=42)
    s.begin_turn("hi")
    s.begin_turn("how are you?")
    turns = s.recent_turns()
    assert len(turns) == 2
    assert turns[0].user_text == "hi"


def test_session_max_turns_eviction():
    s = Session(chat_id=42, max_turns=3)
    for i in range(5):
        s.begin_turn(f"msg {i}")
    turns = s.recent_turns()
    assert len(turns) == 3
    assert [t.user_text for t in turns] == ["msg 2", "msg 3", "msg 4"]


def test_session_extras_and_facts():
    s = Session(chat_id=42)
    s.set_extra("user", "Owner, dev")
    s.set_extra("weather", "sunny")
    assert "user" in s.system_extras
    assert "## user" in s.system_extras_text()
    s.add_fact("hobby", "climbing")
    s.add_fact("city", "bangalore")
    drained = s.drain_facts()
    assert len(drained) == 2
    assert s.drain_facts() == []  # drained


def test_session_new_turn_id_monotonic():
    s = Session(chat_id=1)
    a = s.new_turn_id()
    b = s.new_turn_id()
    assert a != b


def test_session_stats():
    s = Session(chat_id=42)
    s.begin_turn("hi")
    s.set_extra("user", "owner")
    s.add_fact("k", "v")
    st = s.stats()
    assert st["turns_in_buffer"] == 1
    assert "user" in st["extras"]
    assert st["facts_this_turn"] == 1


# ---------------------------------------------------------------------------
# Mutation tests
# ---------------------------------------------------------------------------

def test_dry_run_valid_python():
    p = Path(tempfile.mkdtemp()) / "ok.py"
    p.write_text("x = 1\ny = 2\n")
    ok, msg = dry_run_python(p)
    assert ok, msg


def test_dry_run_syntax_error():
    p = Path(tempfile.mkdtemp()) / "bad.py"
    p.write_text("def f(:\n  pass\n")
    ok, msg = dry_run_python(p)
    assert not ok
    assert "syntax" in msg.lower()


def test_apply_text_change_success():
    tmp = Path(tempfile.mkdtemp())
    p = tmp / "x.py"
    p.write_text("x = 1\ny = 2\n")
    log = MutationLog(tmp / "mutations.jsonl")
    ok, msg = apply_text_change(p, "x = 1", "x = 42", log=log, summary="bump x")
    assert ok, msg
    assert p.read_text() == "x = 42\ny = 2\n"
    records = log.recent()
    assert len(records) == 1
    assert records[0]["kind"] == "edit_file"
    assert records[0]["path"] == str(p)


def test_apply_text_change_rollback_on_syntax_error():
    tmp = Path(tempfile.mkdtemp())
    p = tmp / "x.py"
    original = "x = 1\n"
    p.write_text(original)
    log = MutationLog(tmp / "mutations.jsonl")
    ok, msg = apply_text_change(p, "x = 1", "x = ((")
    assert not ok
    assert "syntax" in msg.lower()
    assert p.read_text() == original  # rolled back


def test_apply_text_change_old_not_found():
    tmp = Path(tempfile.mkdtemp())
    p = tmp / "x.py"
    p.write_text("hello")
    ok, msg = apply_text_change(p, "goodbye", "anything")
    assert not ok
    assert "not found" in msg.lower()


def test_apply_full_write_new_file():
    tmp = Path(tempfile.mkdtemp())
    p = tmp / "sub" / "new.py"
    log = MutationLog(tmp / "mutations.jsonl")
    ok, msg = apply_full_write(p, "x = 1\n", log=log)
    assert ok
    assert p.read_text() == "x = 1\n"


def test_apply_full_write_overwrite_existing():
    tmp = Path(tempfile.mkdtemp())
    p = tmp / "x.py"
    p.write_text("old = 1\n")
    ok, msg = apply_full_write(p, "new = 2\n")
    assert ok, msg
    assert p.read_text() == "new = 2\n"


# ---------------------------------------------------------------------------
# AgentLoop tests (with mock LLM)
# ---------------------------------------------------------------------------

def test_agent_loop_simple_response_no_tools():
    """The LLM responds with plain text, no tool calls.  Loop returns after 1 round."""
    mock = make_mock_llm([
        LLMResponse(content="hello! how can I help?"),
    ])
    reg = SkillRegistry()
    loop = AgentLoop(reg, mock, model="test")
    session = Session(chat_id=1)
    result = asyncio.run(loop.run_turn(session, "hi"))
    assert result.assistant_text == "hello! how can I help?"
    assert result.rounds == 1
    assert result.tool_calls == []


def test_agent_loop_executes_tool():
    """LLM says 'call echo(text=hi)'.  Loop calls it, gets 'ECHO:hi', returns."""
    reg = SkillRegistry()
    def echo(args, *, ctx):
        return f"ECHO:{args['text']}"
    reg.add(Skill(
        "echo", "echo a string",
        {"properties": {"text": {"type": "string"}}, "required": ["text"]},
        echo, always_on=True,
    ))
    mock = make_mock_llm([
        LLMResponse(content='<tool_call>\n{"name": "echo", "arguments": {"text": "hi"}}\n</tool_call>'),
        LLMResponse(content="done!"),
    ])
    loop = AgentLoop(reg, mock, model="test")
    session = Session(chat_id=1)
    result = asyncio.run(loop.run_turn(session, "echo hi"))
    assert result.rounds == 2
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0]["name"] == "echo"


def test_agent_loop_validates_and_reprompts():
    """LLM calls a tool with bad args.  Loop sends reprompt, LLM retries."""
    reg = SkillRegistry()
    def echo(args, *, ctx):
        return f"got {args['text']}"
    reg.add(Skill(
        "echo", "echo a string",
        {"properties": {"text": {"type": "string"}}, "required": ["text"]},
        echo, always_on=True,
    ))
    mock = make_mock_llm([
        LLMResponse(content='<tool_call>\n{"name": "echo", "arguments": {}}\n</tool_call>'),
        LLMResponse(content='<tool_call>\n{"name": "echo", "arguments": {"text": "hello"}}\n</tool_call>'),
        LLMResponse(content="done"),
    ])
    loop = AgentLoop(reg, mock, model="test", max_tool_rounds=5)
    session = Session(chat_id=1)
    result = asyncio.run(loop.run_turn(session, "echo hi"))
    # First call: invalid, reprompt.  Second call: valid, tool runs.  Third: done.
    assert result.rounds == 3
    assert any(tc.get("status") == "invalid" for tc in result.tool_calls)


def test_agent_loop_max_tool_rounds_caps():
    """If LLM keeps calling tools, we cap at max_tool_rounds."""
    reg = SkillRegistry()
    def echo(args, *, ctx):
        return "x"
    reg.add(Skill("echo", "e", {"properties": {"text": {"type": "string"}}, "required": ["text"]}, echo, always_on=True))
    # 20 calls in a row, each adding "x"
    mock = make_mock_llm([
        LLMResponse(content='<tool_call>\n{"name": "echo", "arguments": {"text": "x"}}\n</tool_call>'),
    ] * 20)
    loop = AgentLoop(reg, mock, model="test", max_tool_rounds=3)
    session = Session(chat_id=1)
    # active_mode must be set, or run_turn uses max_tool_rounds_TASK (the
    # deep-work cap) and ignores the 3 above -- sub-agents are exactly the
    # callers with active_mode=None. This test predates that split and had
    # been asserting rounds==3 while the loop ran to the task cap; it failed
    # for that reason before 2026-08-19 too, and only changed its error
    # message when the task default moved 20 -> 24.
    session.active_mode = "chat"
    result = asyncio.run(loop.run_turn(session, "loop"))
    assert result.rounds == 3
    assert any("max_tool_rounds" in e for e in result.errors)


def test_agent_loop_unknown_tool_reported():
    """LLM calls a non-existent tool.  Loop logs error, reprompts."""
    reg = SkillRegistry()
    mock = make_mock_llm([
        LLMResponse(content='<tool_call>\n{"name": "ghost", "arguments": {}}\n</tool_call>'),
        LLMResponse(content="ok gave up"),
    ])
    loop = AgentLoop(reg, mock, model="test")
    session = Session(chat_id=1)
    result = asyncio.run(loop.run_turn(session, "test"))
    assert any("unknown tool" in e for e in result.errors)


def test_agent_loop_string_coercion():
    """Model sends a string for an int param.  Loop coerces and succeeds."""
    reg = SkillRegistry()
    def repeat(args, *, ctx):
        return args["text"] * args["n"]
    reg.add(Skill(
        "repeat", "repeat text n times",
        {"properties": {"text": {"type": "string"}, "n": {"type": "integer"}}, "required": ["text", "n"]},
        repeat, always_on=True,
    ))
    mock = make_mock_llm([
        LLMResponse(content='<tool_call>\n{"name": "repeat", "arguments": {"text": "ab", "n": "3"}}\n</tool_call>'),
        LLMResponse(content="ok"),
    ])
    loop = AgentLoop(reg, mock, model="test")
    session = Session(chat_id=1)
    result = asyncio.run(loop.run_turn(session, "repeat"))
    # The tool was called with coerced n=3
    assert result.tool_calls[0]["args"]["n"] == 3


# ---------------------------------------------------------------------------
# Gateway tests
# ---------------------------------------------------------------------------

def test_gateway_init_registers_builtins():
    cfg = GatewayConfig(model="test", data_dir=Path(tempfile.mkdtemp()))
    # Use a noop async fn
    async def noop(req): return LLMResponse(content="x")
    gw = Gateway(cfg, noop)
    # All built-in skills registered
    assert gw.registry.has("read_file")
    assert gw.registry.has("edit_file")
    assert gw.registry.has("list_skills")
    assert gw.registry.has("search_tools")
    assert gw.registry.has("reload_skill")
    assert gw.registry.has("describe_skill")
    assert gw.registry.has("recall_facts")
    assert gw.registry.has("save_fact")
    assert gw.registry.has("list_directory")
    assert gw.registry.has("grep")
    assert gw.registry.has("mutation_history")
    assert gw.registry.has("session_stats")


def test_gateway_handle_user_message():
    cfg = GatewayConfig(model="test", data_dir=Path(tempfile.mkdtemp()))
    async def llm(req):
        return LLMResponse(content="hi from mock")
    gw = Gateway(cfg, llm)
    result = asyncio.run(gw.handle_user_message(chat_id=42, text="hello"))
    assert result.assistant_text == "hi from mock"
    # Session was created and stored
    assert 42 in gw.sessions


def test_gateway_builtin_read_file_skill_works():
    cfg = GatewayConfig(model="test", data_dir=Path(tempfile.mkdtemp()))
    # Use a file we KNOW exists on any platform — /etc/hostname doesn't
    # exist on Android/Termux, which made this test fail on the phone.
    target = Path(tempfile.mkdtemp()) / "hello.txt"
    target.write_text("hello world", encoding="utf-8")
    tpath = str(target).replace("\\", "/")
    async def llm(req):
        # First call: ask to read file.  Second call: respond to result.
        if not req.messages or "read_file" not in req.messages[-1].get("content", ""):
            return LLMResponse(
                content='<tool_call>\n{"name": "read_file", "arguments": {"path": "%s"}}\n</tool_call>' % tpath,
            )
        return LLMResponse(content="got it")
    gw = Gateway(cfg, llm)
    result = asyncio.run(gw.handle_user_message(chat_id=1, text="read a file"))
    # Tool was called and succeeded
    assert any(tc["name"] == "read_file" and tc["status"] == "ok" for tc in result.tool_calls)


def test_gateway_builtin_grep_skill_works():
    # Create a file with known content
    tmp = Path(tempfile.mkdtemp())
    f = tmp / "test.txt"
    f.write_text("line one\nline two with foo\nline three\n")
    cfg = GatewayConfig(model="test", data_dir=Path(tempfile.mkdtemp()))
    state = {"n": 0}
    async def llm(req):
        state["n"] += 1
        if state["n"] == 1:
            return LLMResponse(
                content=f'<tool_call>\n{{"name": "grep", "arguments": {{"path": "{f}", "pattern": "foo"}}}}\n</tool_call>',
            )
        return LLMResponse(content="found it")
    gw = Gateway(cfg, llm)
    result = asyncio.run(gw.handle_user_message(chat_id=1, text="grep foo"))
    assert any(tc["name"] == "grep" and tc["status"] == "ok" for tc in result.tool_calls)


def test_gateway_session_persists_across_turns():
    cfg = GatewayConfig(model="test", data_dir=Path(tempfile.mkdtemp()))
    call_count = {"n": 0}
    async def llm(req):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return LLMResponse(content="first reply")
        # Second call — history should include the first
        last_user = next((m for m in reversed(req.messages) if m.get("role") == "user"), None)
        assert last_user is not None
        # Find the prior assistant turn in messages
        roles = [m.get("role") for m in req.messages]
        assert "assistant" in roles
        return LLMResponse(content="second reply")
    gw = Gateway(cfg, llm)
    r1 = asyncio.run(gw.handle_user_message(chat_id=7, text="first"))
    r2 = asyncio.run(gw.handle_user_message(chat_id=7, text="second"))
    assert r1.assistant_text == "first reply"
    assert r2.assistant_text == "second reply"


# ---------------------------------------------------------------------------
# Integration test: agent edits its own file via edit_file + reload
# ---------------------------------------------------------------------------

def test_agent_self_modify_round_trip():
    """The agent can edit a skill's source, reload it, and the new
    behavior is live in the next call."""
    tmp = Path(tempfile.mkdtemp())
    # Create a skill module.  The reload mechanism looks up the function
    # whose name matches the skill name — so define `my_skill` here.
    skill_path = tmp / "my_skill.py"
    skill_path.write_text(
        "def my_skill(args, *, ctx):\n"
        "    return 'v1'\n"
    )
    sys.path.insert(0, str(tmp))
    try:
        reg = SkillRegistry()
        import my_skill
        reg.add(Skill(
            "my_skill", "test skill",
            {"properties": {}, "required": []},
            my_skill.my_skill,
            source=str(skill_path),
        ))
        v1 = asyncio.run(reg.get("my_skill").call({}))
        assert v1 == "v1"

        log = MutationLog(tmp / "mutations.jsonl")
        ok, msg = apply_text_change(
            skill_path, "return 'v1'", "return 'v2'",
            log=log, summary="bump to v2",
        )
        assert ok

        ok, msg = reg.reload_skill("my_skill")
        assert ok, msg
        assert "v2" in msg

        v2 = asyncio.run(reg.get("my_skill").call({}))
        assert v2 == "v2"
    finally:
        sys.path.remove(str(tmp))
        sys.modules.pop("my_skill", None)


# ---------------------------------------------------------------------------
# Persona tests (v1 system_prompt compatibility)
# ---------------------------------------------------------------------------

def test_persona_callable_invoked_with_chat_id():
    """When a callable persona is passed, _build_system_message invokes
    it with the session's chat_id and the result ends up in the system
    prompt. This is the bridge that makes v2's gateway reuse v1's
    build_system_prompt."""
    reg = SkillRegistry()
    captured: dict = {}

    def v1_style_persona(chat_id: int) -> str:
        captured["chat_id"] = chat_id
        return f"PERSONA_FOR_{chat_id}"

    async def llm(req):
        return LLMResponse(content="ok", tool_calls_raw=[], model=req.model)

    loop = AgentLoop(
        reg, llm,
        model="x", temperature=0.5, num_ctx=2048,
        max_tool_rounds=1,
        owner="Owner",
        persona=v1_style_persona,
    )
    sess = Session(chat_id=123456781)
    sys_msg = loop._build_system_message(sess)
    assert captured.get("chat_id") == 123456781, "callable not invoked with session chat_id"
    assert "PERSONA_FOR_123456781" in sys_msg.content


def test_persona_string_still_works():
    """Back-compat: a plain string persona still ends up in the system prompt."""
    reg = SkillRegistry()

    async def llm(req):
        return LLMResponse(content="ok", tool_calls_raw=[], model=req.model)

    loop = AgentLoop(
        reg, llm,
        model="x", temperature=0.5, num_ctx=2048,
        max_tool_rounds=1,
        owner="Owner",
        persona="I am the v1 fallback string.",
    )
    sess = Session(chat_id=42)
    sys_msg = loop._build_system_message(sess)
    assert "I am the v1 fallback string." in sys_msg.content


def test_persona_callable_exception_falls_back_safely():
    """If the persona callable raises, the loop must not crash — log and
    continue with empty persona."""
    reg = SkillRegistry()

    def broken_persona(chat_id: int) -> str:
        raise RuntimeError("boom")

    async def llm(req):
        return LLMResponse(content="ok", tool_calls_raw=[], model=req.model)

    loop = AgentLoop(
        reg, llm,
        model="x", temperature=0.5, num_ctx=2048,
        max_tool_rounds=1,
        owner="Owner",
        persona=broken_persona,
    )
    sess = Session(chat_id=99)
    # Should not raise
    sys_msg = loop._build_system_message(sess)
    # Owner line + tool call instructions should still be present
    assert "tool" in sys_msg.content.lower()
    assert "Owner" in sys_msg.content


def test_persona_callable_returning_empty_string_omitted():
    """If the callable returns empty/None, the persona slot is omitted
    (filter(None, ...)) — the registry-summary slot is also empty for
    a fresh registry, so the system prompt has no injected extras."""
    reg = SkillRegistry()

    def silent_persona(chat_id: int) -> str:
        return ""

    async def llm(req):
        return LLMResponse(content="ok", tool_calls_raw=[], model=req.model)

    loop = AgentLoop(
        reg, llm,
        model="x", temperature=0.5, num_ctx=2048,
        max_tool_rounds=1,
        owner="Owner",
        persona=silent_persona,
    )
    sess = Session(chat_id=1)
    sys_msg = loop._build_system_message(sess)
    # With persona="" and no skills/extras, the prompt should not have
    # any injected extras.  The template's "You are Zara" line is the
    # baseline; verify no other "{persona-shaped}" text leaked in.
    assert "You are Zara" in sys_msg.content
    # No persona callables' output (silent) means no "playful",
    # "intimate", "flirty", or "boss" tokens appear in the prompt.
    for forbidden in ("playful", "intimate", "flirty", "jaan", "boss", "sweetheart"):
        assert forbidden not in sys_msg.content, f"{forbidden!r} leaked into empty-persona prompt"


def test_gateway_config_accepts_callable():
    """GatewayConfig.persona should accept a callable (the type union
    should not raise on construction)."""
    def my_persona(chat_id: int) -> str:
        return f"chat-{chat_id}"
    cfg = GatewayConfig(model="x", persona=my_persona)
    assert cfg.persona is my_persona


# ---------------------------------------------------------------------------
# eval_skill builtin tests
# ---------------------------------------------------------------------------

def test_eval_skill_in_registry():
    """The eval_skill builtin should be registered and always-on so
    the LLM can use it without having to first call search_tools."""
    from gateway import Gateway, GatewayConfig
    from gateway.agent_loop import LLMResponse

    async def llm(req):
        return LLMResponse(content="x", tool_calls_raw=[], model=req.model)

    async def go():
        cfg = GatewayConfig(model="x", data_dir=Path(tempfile.mkdtemp()))
        g = Gateway(cfg, llm, memory=None)
        try:
            assert "eval_skill" in g.registry
            sk = g.registry.get("eval_skill")
            assert sk is not None
            assert "name" in sk.parameters.get("required", [])
            assert "call_args" in sk.parameters.get("required", [])
            assert sk.always_on is False  # self-modify tool, opt-in since 93cca41
        finally:
            await g.shutdown()
    asyncio.run(go())


def test_eval_skill_runs_sync_skill():
    """eval_skill should call a sync skill with the parsed args and
    return its output as a string."""
    from gateway import Gateway, GatewayConfig
    from gateway.agent_loop import LLMResponse
    from gateway.skill import Skill, CallContext

    async def llm(req):
        return LLMResponse(content="x", tool_calls_raw=[], model=req.model)

    def double(args, *, ctx):
        return args["n"] * 2

    async def go():
        cfg = GatewayConfig(model="x", data_dir=Path(tempfile.mkdtemp()))
        g = Gateway(cfg, llm, memory=None)
        try:
            g.registry.add(Skill(
                "double", "double a number",
                {"properties": {"n": {"type": "integer"}}, "required": ["n"]},
                double,
            ))
            eval_sk = g.registry.get("eval_skill")
            sess = Session(chat_id=1)
            ctx = CallContext(gateway=g, session=sess, chat_id=1)
            # JSON args
            out = await eval_sk.call({"name": "double", "call_args": '{"n": 21}'}, ctx)
            assert "42" in out, f"expected 42 in output, got: {out!r}"
        finally:
            await g.shutdown()
    asyncio.run(go())


def test_eval_skill_runs_async_skill():
    """eval_skill should await async skills correctly."""
    from gateway import Gateway, GatewayConfig
    from gateway.agent_loop import LLMResponse
    from gateway.skill import Skill, CallContext

    async def llm(req):
        return LLMResponse(content="x", tool_calls_raw=[], model=req.model)

    async def slow_echo(args, *, ctx):
        await asyncio.sleep(0.01)
        return f"echo: {args.get('msg', '')}"

    async def go():
        cfg = GatewayConfig(model="x", data_dir=Path(tempfile.mkdtemp()))
        g = Gateway(cfg, llm, memory=None)
        try:
            g.registry.add(Skill(
                "slow_echo", "echo with delay",
                {"properties": {"msg": {"type": "string"}}, "required": []},
                slow_echo,
            ))
            eval_sk = g.registry.get("eval_skill")
            sess = Session(chat_id=2)
            ctx = CallContext(gateway=g, session=sess, chat_id=2)
            out = await eval_sk.call({"name": "slow_echo", "call_args": '{"msg": "hi"}'}, ctx)
            assert "echo: hi" in out
        finally:
            await g.shutdown()
    asyncio.run(go())


def test_eval_skill_handles_unknown_skill():
    """If the named skill doesn't exist, eval_skill should return
    a clear error string, not raise."""
    from gateway import Gateway, GatewayConfig
    from gateway.agent_loop import LLMResponse
    from gateway.skill import CallContext

    async def llm(req):
        return LLMResponse(content="x", tool_calls_raw=[], model=req.model)

    async def go():
        cfg = GatewayConfig(model="x", data_dir=Path(tempfile.mkdtemp()))
        g = Gateway(cfg, llm, memory=None)
        try:
            eval_sk = g.registry.get("eval_skill")
            sess = Session(chat_id=3)
            ctx = CallContext(gateway=g, session=sess, chat_id=3)
            out = await eval_sk.call({"name": "no_such_skill", "call_args": "{}"}, ctx)
            assert "no such skill" in out.lower()
        finally:
            await g.shutdown()
    asyncio.run(go())


def test_eval_skill_raw_string_treated_as_input():
    """If the model passes a non-JSON string, eval_skill should
    wrap it as {'input': <string>} so the skill can still read it."""
    from gateway import Gateway, GatewayConfig
    from gateway.agent_loop import LLMResponse
    from gateway.skill import Skill, CallContext

    async def llm(req):
        return LLMResponse(content="x", tool_calls_raw=[], model=req.model)

    def echo_input(args, *, ctx):
        return f"got: {args.get('input', '?')}"

    async def go():
        cfg = GatewayConfig(model="x", data_dir=Path(tempfile.mkdtemp()))
        g = Gateway(cfg, llm, memory=None)
        try:
            g.registry.add(Skill(
                "echo_input", "echo the input key",
                {"properties": {"input": {"type": "string"}}, "required": []},
                echo_input,
            ))
            eval_sk = g.registry.get("eval_skill")
            sess = Session(chat_id=4)
            ctx = CallContext(gateway=g, session=sess, chat_id=4)
            out = await eval_sk.call({"name": "echo_input", "call_args": "hello world"}, ctx)
            assert "got: hello world" in out, f"got: {out!r}"
        finally:
            await g.shutdown()
    asyncio.run(go())


def test_eval_skill_handles_dict_return_value():
    """If the skill returns a dict, eval_skill should JSON-encode it
    so the model can read structured output."""
    from gateway import Gateway, GatewayConfig
    from gateway.agent_loop import LLMResponse
    from gateway.skill import Skill, CallContext

    async def llm(req):
        return LLMResponse(content="x", tool_calls_raw=[], model=req.model)

    def returns_dict(args, *, ctx):
        return {"status": "ok", "n": args.get("n", 0) * 2}

    async def go():
        cfg = GatewayConfig(model="x", data_dir=Path(tempfile.mkdtemp()))
        g = Gateway(cfg, llm, memory=None)
        try:
            g.registry.add(Skill(
                "returns_dict", "returns a dict",
                {"properties": {"n": {"type": "integer"}}, "required": []},
                returns_dict,
            ))
            eval_sk = g.registry.get("eval_skill")
            sess = Session(chat_id=5)
            ctx = CallContext(gateway=g, session=sess, chat_id=5)
            out = await eval_sk.call({"name": "returns_dict", "call_args": '{"n": 5}'}, ctx)
            assert '"status": "ok"' in out or '"status":"ok"' in out
            assert "10" in out
        finally:
            await g.shutdown()
    asyncio.run(go())


# ---------------------------------------------------------------------------
# Langgraph fallback — the 2026-08-03 `NoneType.rounds` defensive fix
# ---------------------------------------------------------------------------

def test_handle_user_message_survives_langgraph_import_failure():
    """When ZARA_LANGGRAPH_PRIMARY=1 and the daren package is missing
    (the live-Pi case after the 2026-08-03 rewrite — only `Daren` is
    exported, not `ZaraLangGraphGateway`), `_run_turn_langgraph` throws
    inside its first await. Pre-patch, `langgraph_result` was never
    assigned, the post-try `is not None` check raised UnboundLocalError,
    the exception propagated, and `result` ended up None — so the user's
    final message hit `result.rounds` and surfaced the cryptic
    `AttributeError: 'NoneType' object has no attribute 'rounds'`. The
    fix pre-binds `langgraph_result = None` so the loop falls through to
    the legacy `result = legacy_result` branch and returns a normal turn.

    This test:
      1. forces PRIMARY=1, SHADOW=0
      2. swaps `_run_turn_langgraph` for an async fn that raises
      3. calls handle_user_message and asserts the LegacyLLM mock was the
         one whose text was returned (proves we fell back, not skipped).
    """
    import core.config as cfg_mod
    saved_primary = cfg_mod.ZARA_LANGGRAPH_PRIMARY
    saved_shadow = cfg_mod.ZARA_LANGGRAPH_SHADOW
    cfg_mod.ZARA_LANGGRAPH_PRIMARY = True
    cfg_mod.ZARA_LANGGRAPH_SHADOW = False
    try:
        cfg = GatewayConfig(model="test", data_dir=Path(tempfile.mkdtemp()))
        async def llm(req):
            return LLMResponse(content="legacy reply")
        gw = Gateway(cfg, llm)

        async def _boom(*a, **kw):
            raise RuntimeError("No module named 'daren' (simulated)")

        gw._run_turn_langgraph = _boom  # type: ignore[assignment]

        result = asyncio.run(gw.handle_user_message(chat_id=99, text="ping"))
        assert result is not None, "result must not be None after fallback"
        # Legacy path's text reached the user — fallback fired correctly.
        assert result.assistant_text == "legacy reply"
        # The crash was logged, not silently swallowed into a return.
    finally:
        cfg_mod.ZARA_LANGGRAPH_PRIMARY = saved_primary
        cfg_mod.ZARA_LANGGRAPH_SHADOW = saved_shadow


def test_handle_user_message_langgraph_primary_returns_langgraph_when_ok():
    """Companion to the fallback test: when daren IS available, PRIMARY=1
    should hand the user the langgraph text, not the legacy text. Pinned
    so a future regression that ALWAYS falls back to legacy is caught."""
    import core.config as cfg_mod
    saved_primary = cfg_mod.ZARA_LANGGRAPH_PRIMARY
    saved_shadow = cfg_mod.ZARA_LANGGRAPH_SHADOW
    cfg_mod.ZARA_LANGGRAPH_PRIMARY = True
    cfg_mod.ZARA_LANGGRAPH_SHADOW = False
    try:
        cfg = GatewayConfig(model="test", data_dir=Path(tempfile.mkdtemp()))
        async def llm(req):
            return LLMResponse(content="legacy reply")
        gw = Gateway(cfg, llm)

        from gateway.agent_loop import TurnResult
        async def _ok(*a, **kw):
            return TurnResult(
                assistant_text="daren reply",
                tool_calls=[],
                rounds=1,
                duration_ms=10,
            )

        gw._run_turn_langgraph = _ok  # type: ignore[assignment]
        result = asyncio.run(gw.handle_user_message(chat_id=98, text="ping"))
        assert result.assistant_text == "daren reply"
    finally:
        cfg_mod.ZARA_LANGGRAPH_PRIMARY = saved_primary
        cfg_mod.ZARA_LANGGRAPH_SHADOW = saved_shadow


def test_handle_user_message_does_not_run_both_engines():
    """The c6faa9b regression guard.

    That commit ran the legacy loop unconditionally and then tried
    langgraph on top, so a healthy PRIMARY=1 turn executed BOTH engines —
    every tool call twice (duplicate file sends, duplicate memory writes),
    double latency, double tokens. It escaped notice only because `daren`
    isn't installed on the Pi, so langgraph always died at import.

    Here langgraph SUCCEEDS, so the legacy loop must never be entered.
    """
    import core.config as cfg_mod
    saved_primary = cfg_mod.ZARA_LANGGRAPH_PRIMARY
    saved_shadow = cfg_mod.ZARA_LANGGRAPH_SHADOW
    cfg_mod.ZARA_LANGGRAPH_PRIMARY = True
    cfg_mod.ZARA_LANGGRAPH_SHADOW = False
    try:
        cfg = GatewayConfig(model="test", data_dir=Path(tempfile.mkdtemp()))
        async def llm(req):
            return LLMResponse(content="legacy reply")
        gw = Gateway(cfg, llm)

        legacy_runs = []
        real_run_turn = gw.loop.run_turn
        async def _counting_run_turn(*a, **kw):
            legacy_runs.append(1)
            return await real_run_turn(*a, **kw)
        gw.loop.run_turn = _counting_run_turn  # type: ignore[assignment]

        from gateway.agent_loop import TurnResult
        async def _ok(*a, **kw):
            return TurnResult(assistant_text="daren reply", tool_calls=[],
                              rounds=1, duration_ms=10)
        gw._run_turn_langgraph = _ok  # type: ignore[assignment]

        result = asyncio.run(gw.handle_user_message(chat_id=97, text="ping"))
        assert result.assistant_text == "daren reply"
        assert legacy_runs == [], (
            f"legacy loop ran {len(legacy_runs)}x alongside a healthy "
            "langgraph — tool side effects would fire twice")
    finally:
        cfg_mod.ZARA_LANGGRAPH_PRIMARY = saved_primary
        cfg_mod.ZARA_LANGGRAPH_SHADOW = saved_shadow


def test_handle_user_message_runs_legacy_exactly_once_on_langgraph_failure():
    """The complement: when langgraph dies the legacy loop must run — but
    only once, not once per engine attempt."""
    import core.config as cfg_mod
    saved_primary = cfg_mod.ZARA_LANGGRAPH_PRIMARY
    saved_shadow = cfg_mod.ZARA_LANGGRAPH_SHADOW
    cfg_mod.ZARA_LANGGRAPH_PRIMARY = True
    cfg_mod.ZARA_LANGGRAPH_SHADOW = False
    try:
        cfg = GatewayConfig(model="test", data_dir=Path(tempfile.mkdtemp()))
        async def llm(req):
            return LLMResponse(content="legacy reply")
        gw = Gateway(cfg, llm)

        legacy_runs = []
        real_run_turn = gw.loop.run_turn
        async def _counting_run_turn(*a, **kw):
            legacy_runs.append(1)
            return await real_run_turn(*a, **kw)
        gw.loop.run_turn = _counting_run_turn  # type: ignore[assignment]

        async def _boom(*a, **kw):
            raise RuntimeError("No module named 'daren' (simulated)")
        gw._run_turn_langgraph = _boom  # type: ignore[assignment]

        result = asyncio.run(gw.handle_user_message(chat_id=96, text="ping"))
        assert result.assistant_text == "legacy reply"
        assert len(legacy_runs) == 1, \
            f"legacy loop ran {len(legacy_runs)}x, expected exactly 1"
    finally:
        cfg_mod.ZARA_LANGGRAPH_PRIMARY = saved_primary
        cfg_mod.ZARA_LANGGRAPH_SHADOW = saved_shadow


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def _run_all() -> tuple[int, int, list[tuple[str, str]]]:
    failures: list[tuple[str, str]] = []
    passed = 0
    total = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        total += 1
        try:
            fn()
            passed += 1
        except Exception:
            tb = traceback.format_exc()
            failures.append((name, tb))
    return passed, total, failures


if __name__ == "__main__":
    passed, total, failures = _run_all()
    print(f"\n{passed}/{total} tests passed")
    for name, tb in failures:
        print(f"\n--- FAIL: {name} ---\n{tb}")
    sys.exit(1 if failures else 0)
