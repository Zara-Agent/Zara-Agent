"""tests/test_guard_wrapper_and_self.py — two guard bugs found 2026-08-18.

BUG 1 (Sia).  A file/photo/voice/sticker reply is injected into the model
text as a bracketed preamble, e.g.

    [The user is replying to a file they sent: name='mag_architecture.md',
     ... To use/read/analyze it, call download_media with message_id=38966 ...]

    okay gooor

``analy[sz]e`` is in WORK_REQUEST_RX, so the guard scanned ZARA'S OWN
injected instruction, decided a short ack was a work request, and spawned
Sia (reasoner) on it.  legacy_guards already strips the *text*-reply wrapper
("Their new message is:") for exactly this reason — the bracketed media
preambles were never covered.

BUG 2 (Rhea).  "write it yourself" contains "write", which is the first
alternative in WORK_REQUEST_RX.  The guard therefore force-delegated to the
coder — the trigger word IS the escape phrase, so the instruction could not
be obeyed.  Observed twice at 04:44 and 04:45 on 2026-08-18.
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gateway.legacy_guards import (  # noqa: E402
    enforce_work_delegation,
    enforce_claimed_delegation,
    extract_user_message,
)


class _Skill:
    def __init__(self):
        self.calls = []

    async def call(self, args, ctx=None):
        self.calls.append(args)
        return "started"


class _Registry:
    def __init__(self, skill):
        self._skill = skill

    def get(self, name):
        return self._skill if name == "run_agent" else None


class _Gateway:
    def __init__(self):
        self.skill = _Skill()
        self.registry = _Registry(self.skill)

    def _compose_delegation_task(self, text, chat_id):
        return text


class _Result:
    def __init__(self, tools=(), text="here's my answer"):
        self.tool_calls = [{"name": n} for n in tools]
        self.assistant_text = text


def _fire(text, tools=(), chat_id=1):
    gw = _Gateway()
    fired = asyncio.run(enforce_work_delegation(
        gateway=gw, result=_Result(tools), user_text=text,
        ctx=None, chat_id=chat_id))
    return fired, gw.skill.calls


def _fire_claim(user_text, assistant_text, tools=(), chat_id=1):
    gw = _Gateway()
    fired = asyncio.run(enforce_claimed_delegation(
        gateway=gw, result=_Result(tools, assistant_text),
        user_text=user_text, ctx=None, chat_id=chat_id))
    return fired, gw.skill.calls


# ── real wrapper strings, copied from main_v2.py ───────────────────────────

FILE_REPLY = (
    "[The user is replying to a file they sent: name='mag_architecture.md', "
    "type=text/markdown, ~6KB, message_id=38966. Its caption was: "
    "'MAG architecture — basic + advanced (Zara-tailored)'. To use/read/analyze "
    "it, call download_media with message_id=38966 — it saves the file to disk "
    "and returns the path.]\n\n{text}"
)

PHOTO_REPLY = (
    "[The user is replying to a photo they sent earlier. What the photo "
    "shows:\nA laptop screen with a terminal open, running a build script.\n"
    "]\n\n{text}"
)

VOICE_REPLY = (
    "[The user is replying to a voice note they sent earlier. Transcript of "
    "it:\nyaar ye build fix kar do na\n]\n\n{text}"
)

VIDEO_REPLY = (
    "[The user is replying to a video clip. Frame-by-frame analysis of it:\n"
    "Someone debugging code, scrolling a stack trace.\n]\n\n{text}"
)

STICKER = (
    "[Owner sent a sticker (emoji: 🫥). React to it the way a friend would — "
    "one short, natural line at most, matching its vibe. Do NOT describe or "
    "analyse the sticker, and do not send more than one message about it. If "
    "it doesn't need a reply, a tiny acknowledgement is fine.]"
)

TEXT_REPLY = (
    "The user is replying to this earlier message:\n\n"
    "  > {quoted}\n\n"
    "Their new message is:\n\n"
    "  > {text}\n\n"
    "The earlier message shows only WHAT THE USER IS REFERRING TO. "
    "It is conversation history, NOT verified fact: if it contains "
    "file listings, command output, numbers, or any other claim about "
    "the real world, you must re-derive it with a tool instead of "
    "repeating it."
)

ALL_MEDIA_WRAPPERS = {
    "file": FILE_REPLY,
    "photo": PHOTO_REPLY,
    "voice": VOICE_REPLY,
    "video": VIDEO_REPLY,
}


# ── BUG 1: media preambles must not be scanned for work verbs ──────────────

def test_the_sia_bug_file_reply_with_trivial_text():
    """THE regression: a short ack on a file reply spawned Sia."""
    fired, calls = _fire(FILE_REPLY.format(text="okay gooor"))
    assert fired is False, f"delegated on a trivial ack: {calls}"


def test_every_media_wrapper_with_trivial_text():
    for name, wrapper in ALL_MEDIA_WRAPPERS.items():
        for msg in ("okay gooor", "haha", "nice", "thanks yaar", "hmm"):
            fired, _ = _fire(wrapper.format(text=msg))
            assert fired is False, f"{name} wrapper + {msg!r} delegated"


def test_sticker_preamble_never_delegates():
    fired, _ = _fire(STICKER)
    assert fired is False


def test_media_wrapper_with_a_REAL_work_request_still_delegates():
    """The fix must not blind the guard — a real ask still routes."""
    for name, wrapper in ALL_MEDIA_WRAPPERS.items():
        fired, _ = _fire(wrapper.format(
            text="refactor the parser in this file and fix the bug"))
        assert fired is True, f"{name} wrapper swallowed a real work request"


def test_text_reply_unwrap_still_works():
    """Pre-existing behaviour must survive."""
    fired, _ = _fire(TEXT_REPLY.format(
        quoted="did you take the build?", text="nhi liya"))
    assert fired is False


def test_text_reply_with_real_work_still_delegates():
    fired, _ = _fire(TEXT_REPLY.format(
        quoted="the parser is slow", text="fix it please"))
    assert fired is True


# ── BUG 2: an explicit "do it yourself" must stand the guard down ──────────

SELF_DIRECTIVES = [
    "write it yourself",
    "write it yourself, no delegation",
    "do it yourself",
    "you do it",
    "answer it yourself",
    "don't delegate",
    "dont delegate this",
    "do not delegate",
    "without delegating, implement the fix",
    "khud karo",
    "khud likho",
    "tum khud karo",
    "khud se banao",
    "no rhea, you write it",
]


def test_the_rhea_bug_write_it_yourself():
    """THE regression: 'write it yourself' force-delegated to the coder."""
    fired, calls = _fire("write it yourself")
    assert fired is False, f"overrode an explicit instruction: {calls}"


def test_all_self_directives_stand_the_guard_down():
    for msg in SELF_DIRECTIVES:
        fired, _ = _fire(msg)
        assert fired is False, f"self-directive ignored: {msg!r}"


def test_self_directive_inside_a_media_reply():
    fired, _ = _fire(FILE_REPLY.format(text="write it yourself"))
    assert fired is False


def test_self_directive_also_blocks_the_claimed_delegation_guard():
    """She must not sneak the hand-off in via a narrated claim either."""
    fired, calls = _fire_claim(
        "write it yourself",
        "On it — handing this to Rhea. Their result lands here in a moment")
    assert fired is False, f"claimed-delegation guard ignored override: {calls}"


def test_self_directive_beats_a_builder_tool():
    """Even if she used write_file, an explicit 'yourself' means let her."""
    fired, _ = _fire("write it yourself", tools=["write_file"])
    assert fired is False


def test_normal_work_request_still_delegates():
    """Guard must still work when there is no override."""
    for msg in ("write a script to parse the logs",
                "fix the parser",
                "why does the morning briefing fire twice?"):
        fired, _ = _fire(msg)
        assert fired is True, msg


# ── the extractor itself ───────────────────────────────────────────────────

def test_extract_user_message():
    assert extract_user_message(FILE_REPLY.format(text="okay gooor")) == "okay gooor"
    assert extract_user_message(PHOTO_REPLY.format(text="nice")) == "nice"
    assert extract_user_message(STICKER) == ""
    assert extract_user_message("plain text") == "plain text"
    assert extract_user_message("") == ""
    assert extract_user_message(
        TEXT_REPLY.format(quoted="q", text="nhi liya")) == "nhi liya"


def test_extract_is_idempotent():
    once = extract_user_message(FILE_REPLY.format(text="okay gooor"))
    assert extract_user_message(once) == once


def test_extract_handles_unbalanced_brackets():
    """Free-text captions can contain a stray bracket; must not hang or eat all."""
    weird = "[The user is replying to a file: caption 'a [b'.]\n\nokay"
    out = extract_user_message(weird)
    assert "okay" in out


def _run_all():
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    ok = 0
    for name, fn in fns:
        try:
            fn()
            print(f"ok    {name}")
            ok += 1
        except Exception as e:
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{ok}/{len(fns)} tests passed")
    return ok == len(fns)


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)
