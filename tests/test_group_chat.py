"""Group chat: reply splitting, per-girl notes, tool-call JSON salvage."""
from types import SimpleNamespace

from core import group_chat as rg
from protocol.parse import parse


def _s(persona=None):
    return SimpleNamespace(active_persona=persona)


def test_split_plain_and_decorated_tags():
    parts = rg.split_group_reply(
        "[TONE: casual] Zara: hi\n**Zoya:** hey\n- Myra: yo\nstill myra\n"
        "Sia (smiling): hmm\n👋 Nova: ok\nRhea: bye")
    assert [w for w, _ in parts] == list(rg.GIRLS)
    assert dict(parts)["myra"] == "yo\nstill myra"
    assert rg.missing_girls(parts) == []


def test_split_preamble_goes_to_zara_and_untagged_is_empty():
    assert rg.split_group_reply("just one voice") == []
    parts = rg.split_group_reply("hello all\nZoya: hi")
    assert parts == [("zara", "hello all"), ("zoya", "hi")]
    assert rg.missing_girls(parts) == ["myra", "sia", "nova", "rhea"]


def test_join_round_trips():
    parts = [("zara", "a"), ("rhea", "b")]
    assert rg.split_group_reply(rg.join_group_reply(parts)) == parts


def test_mode_helpers():
    assert rg.is_group(_s("all")) and rg.girl_chat_on(_s("all"))
    assert rg.solo_girl(_s("all")) is None
    assert rg.solo_girl(_s("rhea")) == "rhea" and rg.girl_chat_on(_s("rhea"))
    for plain in (None, "", "zara", "nobody"):
        assert not rg.girl_chat_on(_s(plain))
        assert not rg.is_group(_s(plain))
        assert rg.solo_girl(_s(plain)) is None
    assert not rg.girl_chat_on(None)


def test_notes_are_per_girl_and_capped(tmp_path, monkeypatch):
    monkeypatch.setattr(rg, "notes_path", lambda g: tmp_path / f"{g}_chat.md")
    rg.record_turn("hello", [("zoya", "hi from zoya"), ("rhea", "hi from rhea")])
    assert "hi from zoya" in rg.notes_load("zoya")
    assert "hi from rhea" not in rg.notes_load("zoya")
    assert rg.notes_load("myra") == ""
    for i in range(230):
        rg.notes_add("zoya", f"line {i}")
    lines = (tmp_path / "zoya_chat.md").read_text().splitlines()
    assert len(lines) == 200 and lines[-1] == "line 229"


def test_tool_call_with_trailing_junk_is_kept():
    r = parse('<tool_call>\n{"name": "run_command", "arguments": {"cmd": "ls"}}}\n</tool_call>')
    good = [c for c in r.calls if c.ok]
    assert len(good) == 1 and good[0].name == "run_command"
    assert good[0].arguments == {"cmd": "ls"}
