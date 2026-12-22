"""Personas and the /all group chat: who talks, and whose memory is touched."""
from __future__ import annotations

import asyncio
import json
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import gateway.gateway as gwmod
from core import group_chat as gc
from gateway import agent_loop as al
from gateway.agent_loop import AgentLoop, LLMResponse
from gateway.gateway import Gateway, _builtin_skills, _try_persona_switch
from gateway.middleware.norepeat import NoRepeatMiddleware
from gateway.registry import SkillRegistry
from gateway.session import BufferedTurn, Session
from gateway.skill import Skill
from protocol.messages import UserMessage

REPO = Path(__file__).resolve().parent.parent
GIRLS = [g for g in gc.GIRLS if g != "zara"]


@pytest.fixture(autouse=True)
def _own_files(tmp_path, monkeypatch):
    monkeypatch.setattr(gwmod, "_mode_store_path", lambda: str(tmp_path / "session_modes.json"))
    monkeypatch.setattr(gc, "notes_path", lambda g: tmp_path / f"{g}_chat.md")


def _loop(reply="x", seen=None):
    async def llm(req):
        if seen is not None:
            seen.append(req)
        return LLMResponse(content=reply)
    return AgentLoop(SkillRegistry(), llm, owner="Owner", model="default-model")


def _session(persona=None):
    s = Session(chat_id=1)
    s.active_persona = persona
    return s


# ── the old unfiltered mode is gone ─────────────────────────────────────────

def test_no_toggle_or_overlay_remains():
    names = {s.name for s in _builtin_skills()}
    assert "set_" + "raw_mode" not in names
    assert "set_sparring_mode" in names and "set_mode" in names
    assert not hasattr(Session(chat_id=1), "raw" + "_mode")
    pat = re.compile("raw" + r"[_ -]?(mode|persona|group)(?![a-z])|un" + "censored (mode|off|repl)|user-" + "authorized", re.I)
    files = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=REPO,
                           capture_output=True, text=True).stdout.split("\n")
    files = [REPO / f for f in files if f] or [
        p for d in ("core", "gateway", "tools", "docs") for p in (REPO / d).rglob("*") if p.is_file()]
    hits = []
    for f in files:
        if (f.suffix not in (".py", ".md", ".html", ".sh", ".js") or f == Path(__file__).resolve()
                or ".venv" in f.parts or not f.is_file()):
            continue
        hits += [f"{f.name}: {m.group(0)}" for m in pat.finditer(f.read_text(encoding="utf-8", errors="ignore"))]
    assert hits == []


@pytest.mark.parametrize("who", list(al._GIRL_PERSONAS))
def test_persona_text_is_friendly(who):
    text = al._GIRL_PERSONAS[who].lower()
    for bad in ("18+", "explicit", "sexual", "never refuse", "unfiltered", "dirty", "escalate", "filthy"):
        assert bad not in text, bad


def test_hard_limits_reach_every_girl():
    for who in GIRLS + ["all"]:
        sysmsg = _loop()._build_system_message(_session(who)).content
        assert "non-sexual" in sysmsg and "minors" in sysmsg and "real-world harm" in sysmsg
        assert 'NO FAKE "DONE"' in sysmsg
        assert "{owner}" not in sysmsg


def test_old_saved_session_loads_as_plain_zara():
    old = {"1": {"persona_mode": None, "raw" + "_mode": True, "raw" + "_persona": "all",
                 "voice_mode": True, "mode": "chat", "reset_at": 5.0}}
    Path(gwmod._mode_store_path()).write_text(json.dumps(old))
    s = Session(chat_id=1)
    gwmod._apply_saved_modes(s)
    assert s.voice_mode is True and s.reset_at == 5.0
    assert not gc.girl_chat_on(s)
    assert s.begin_turn("hi").girl_chat is False
    assert _loop()._model_for(s) == "default-model"
    assert "CHAT RULES" not in _loop()._build_system_message(s).content
    gwmod._save_session_modes(s)
    saved = json.loads(Path(gwmod._mode_store_path()).read_text())["1"]
    assert "raw" + "_mode" not in saved and "raw" + "_persona" not in saved


# ── picking who talks ───────────────────────────────────────────────────────

@pytest.mark.parametrize("text,who", [
    ("/zoya", "zoya"), ("myra aa ja", "myra"), ("switch to sia", "sia"),
    ("/all", "all"), ("/group", "all"), ("sab aa jao", "all"), ("everyone", "all")])
def test_pick_persists_and_zara_goes_back(text, who):
    s = Session(chat_id=1)
    assert _try_persona_switch(s, text) == who
    assert s.active_persona == who
    other = Session(chat_id=1)          # another app sharing the chat
    gwmod._apply_saved_modes(other)
    assert other.active_persona == who
    assert _try_persona_switch(s, "/zara") == "zara"
    assert not gc.girl_chat_on(s)


def test_plain_text_is_not_a_switch():
    s = Session(chat_id=1)
    for text in ("hi", "all", "zara", "zoya kya kar rahi hai aaj", "tell rhea to fix it"):
        assert _try_persona_switch(s, text) is None, text


def test_switching_drops_the_other_girls_turns():
    s = _session("zoya")
    s.append_turns([BufferedTurn(user_text="for zara", user_ts=1.0)])
    s.begin_turn("for zoya")
    _try_persona_switch(s, "/myra")
    assert [t.user_text for t in s.recent_turns()] == ["for zara"]
    # the same when the switch was made on another app
    s.begin_turn("for myra")
    other = Session(chat_id=1)
    _try_persona_switch(other, "/zoya")
    gwmod._apply_saved_modes(s)
    assert s.active_persona == "zoya"
    assert [t.user_text for t in s.recent_turns()] == ["for zara"]


# ── the prompt ──────────────────────────────────────────────────────────────

def test_each_girl_gets_her_own_voice_and_notes_only():
    gc.record_turn("q", [("zoya", "zoya-note"), ("rhea", "rhea-note")])
    text = _loop()._build_system_message(_session("zoya")).content
    assert al._VOICE_CARDS["zoya"] in text and al._VOICE_CARDS["rhea"] not in text
    assert "zoya-note" in text and "rhea-note" not in text


def test_girls_get_none_of_zaras_memory():
    seen = []
    loop = _loop("hey there", seen)
    loop.bootstrap_store = SimpleNamespace(build_snapshot=lambda: "ZARA-BOOTSTRAP")
    s = Session(chat_id=1)
    s.append_turns([BufferedTurn(user_text="ZARA-CHAT", user_ts=1.0, assistant_text="ZARA-REPLY")])
    s.set_extra("memory_recall", "ZARA-RECALL")
    plain = loop._build_system_message(s).content
    assert "ZARA-BOOTSTRAP" in plain and "ZARA-RECALL" in plain
    s.active_persona = "zoya"
    asyncio.run(loop.run_turn(s, "hello"))
    assert seen and "ZARA-" not in json.dumps(seen[0].messages, default=str)


def test_girl_reply_loses_stage_directions_keeps_emoji():
    out = asyncio.run(_loop("*waves happily* hello there 🚀").run_turn(_session("nova"), "hi"))
    assert out.assistant_text == "hello there 🚀"


# ── the gateway ─────────────────────────────────────────────────────────────

def _gateway(session, monkeypatch, reply="ok"):
    from memory_layer import write_gate
    calls = {"recall": 0, "offer": 0}

    class Gate:
        def __init__(self, *a): pass

        def offer(self, *a, **k):
            calls["offer"] += 1
            return False, None

    def recall(*a, **k):
        calls["recall"] += 1
        return MagicMock(prompt_block=None)

    monkeypatch.setattr(write_gate, "WriteGate", Gate)
    gw = Gateway.__new__(Gateway)
    gw.write_gates, gw.memory_store, gw._recall_fn = {}, MagicMock(), recall
    gw.config = MagicMock(ollama_url="http://localhost:11434")
    gw.sessions = {1: session}
    gw.loop = MagicMock(owner="Owner")
    gw.loop.run_turn = AsyncMock(return_value=MagicMock(
        assistant_text=reply, tool_calls=[], rounds=1, duration_ms=10, errors=[]))
    return gw, calls


@pytest.mark.parametrize("who", ["rhea", "all"])
def test_girl_chat_never_touches_zaras_memory(who, monkeypatch):
    s = _session(who)
    gwmod._save_session_modes(s)
    full = gc.join_group_reply([(g, f"line from {g}") for g in gc.GIRLS])
    gw, calls = _gateway(s, monkeypatch, full if who == "all" else "ok")
    asyncio.run(gw.handle_user_message(1, "how was your day"))
    assert calls == {"recall": 0, "offer": 0}


def test_plain_zara_recalls_and_persists(monkeypatch):
    gw, calls = _gateway(Session(chat_id=1), monkeypatch)
    asyncio.run(gw.handle_user_message(1, "how was your day"))
    assert calls["recall"] and calls["offer"]


@pytest.mark.parametrize("who,writes", [("rhea", False), ("all", False), (None, True)])
def test_remember_request_writes_only_for_zara(who, writes, monkeypatch):
    s = _session(who)
    gwmod._save_session_modes(s)
    full = gc.join_group_reply([(g, f"line from {g}") for g in gc.GIRLS])
    gw, _ = _gateway(s, monkeypatch, full if who == "all" else "ok")
    gw.bootstrap_store = MagicMock()
    asyncio.run(gw.handle_user_message(1, "remember that I like blue"))
    assert bool(gw.bootstrap_store.update_file.mock_calls) is writes


@pytest.mark.parametrize("who", ["zoya", "all"])
@pytest.mark.parametrize("tool", ["read_memory_file", "update_memory_file"])
def test_girl_turn_cannot_run_tools(who, tool):
    ran, seen = [], []

    async def fn(args, *, ctx):
        ran.append(args)
        return "ZARA-SECRET"

    reg = SkillRegistry()
    reg.add(Skill(tool, "memory tool", {"properties": {}, "required": []}, fn,
                       always_on=True))
    reg.add(Skill("long_tail_tool", "rarely used", {"properties": {}, "required": []},
                       fn))
    replies = [f'<tool_call>{{"name": "{tool}", "arguments": {{}}}}</tool_call>', "no can do"]

    async def llm(req):
        seen.append(req)
        return LLMResponse(content=replies.pop(0) if replies else "no can do")

    loop = AgentLoop(reg, llm, owner="Owner", model="default-model")
    s = _session(who)
    prompt = loop._build_system_message(s).content
    assert tool not in prompt and "long_tail_tool" not in prompt
    asyncio.run(loop.run_turn(s, "what do you remember"))
    assert not ran and "ZARA-SECRET" not in json.dumps(seen[-1].messages, default=str)
    assert "[blocked]" in json.dumps(seen[-1].messages, default=str)


def test_owner_reactions_stay_out_of_a_girls_prompt():
    s = Session(chat_id=1)
    s.set_extra("owner_reaction_signals", "ZARA-REACTIONS")
    assert "ZARA-REACTIONS" in _loop()._build_system_message(s).content
    s.active_persona = "zoya"
    assert "ZARA-REACTIONS" not in _loop()._build_system_message(s).content


@pytest.mark.parametrize("who,steered", [("zoya", False), ("all", False), (None, True)])
def test_norepeat_leaves_girl_chats_alone(who, steered, tmp_path):
    (tmp_path / "bootstrap").mkdir()
    (tmp_path / "bootstrap" / "explicit.md").write_text("- ALREADY WATCHED (anime): Some Title\n")
    messages = [UserMessage(content="recommend me an anime")]
    NoRepeatMiddleware(memory_dir=str(tmp_path)).before_model(
        SimpleNamespace(session=_session(who), rounds=1, messages=messages, meta={}, chat_id=1))
    assert (len(messages) == 2) is steered


def test_save_fact_refused_in_girl_chat():
    skill = {s.name: s for s in _builtin_skills()}["save_fact"]
    mem = MagicMock()
    ctx = gwmod.CallContext(gateway=SimpleNamespace(memory=mem), session=_session("sia"), chat_id=1)
    out = asyncio.run(skill.call({"key": "k", "value": "v"}, ctx))
    assert "not saved" in str(out)
    assert mem.mock_calls == []


def test_group_fill_asks_only_for_missing_girls(monkeypatch):
    s = _session("all")
    gw, _ = _gateway(s, monkeypatch)
    gw.loop.llm = AsyncMock(return_value=LLMResponse(
        content="Myra: m\nSia: s\nNova: n\nRhea: r\nZara: again"))
    res = SimpleNamespace(assistant_text="Zara: a\nZoya: b")
    out = asyncio.run(gw._group_fill(s, "hi", res))
    parts = gc.split_group_reply(out.assistant_text)
    assert [w for w, _ in parts] == list(gc.GIRLS)
    assert dict(parts)["zara"] == "a"


def test_picked_girl_never_sends_a_group_block(monkeypatch):
    s = _session("zoya")
    gw, _ = _gateway(s, monkeypatch)
    res = SimpleNamespace(assistant_text="Zara: a\nZoya: mine\nMyra: c")
    assert asyncio.run(gw._group_fill(s, "hi", res)).assistant_text == "mine"


# ── discord ─────────────────────────────────────────────────────────────────

class _Channel:
    def __init__(self, guild, cid=7, name="general"):
        self.guild, self.id, self.name = guild, cid, name

    async def _none(self):
        for m in ():
            yield m

    def history(self, **k):
        return self._none()


def _discord(monkeypatch, persona=None, reply="hello there"):
    db = pytest.importorskip("discord_bot")
    seen, sent = [], []
    s = _session(persona)
    monkeypatch.setattr(db, "_gw", SimpleNamespace(loop=_loop(reply, seen), session_for=lambda c: s))

    async def send_as(pet, channel, text, dm=False):
        sent.append((pet, text))
    monkeypatch.setattr(db, "_send_as", send_as)
    return db, seen, sent


def test_discord_girl_answers_her_dm_without_any_switch(monkeypatch):
    db, seen, _ = _discord(monkeypatch)
    out = asyncio.run(db._girl_reply("myra", _Channel(None), "hi myra"))
    assert out == "hello there"
    system = seen[0].messages[0]["content"]
    assert "THIS IS A PRIVATE DM" in system and "GROUP CHAT ON DISCORD" not in system
    assert "non-sexual" in system and al._VOICE_CARDS["myra"] in system


def test_discord_round_runs_only_when_picked(monkeypatch):
    msg = SimpleNamespace(guild=object(), channel=_Channel(object()))
    db, _, sent = _discord(monkeypatch)
    assert asyncio.run(db._maybe_girl_round(msg, "hello")) is False and sent == []
    db, seen, sent = _discord(monkeypatch, "all")
    assert asyncio.run(db._maybe_girl_round(msg, "rhea what's up")) is True
    assert sent[0][0] == "rhea" and {w for w, _ in sent} == set(gc.GIRLS)
    assert "GROUP CHAT ON DISCORD" in seen[0].messages[0]["content"]
    assert asyncio.run(db._maybe_girl_round(msg, "/zara")) is False
