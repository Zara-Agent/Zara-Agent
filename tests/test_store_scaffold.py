"""
tests/test_store_scaffold.py — what must NOT reach memory.

Run:  python tests/test_store_scaffold.py

Covers the write-side defects measured against the live store:

  - the reply wrapper is stored as what Owner typed, not as the prompt
  - the sticker template — both generations — is stored as the fact it
    encodes, filed SYSTEM
  - a media preamble is stored as his caption behind a tag, or as the fact
    that media arrived; the vision description and our reaction brief go,
    because they were never his words
  - a voice note KEEPS its transcript, an OCR dump keeps its text, and
    everything outside our brackets is left alone (the guard against fixing
    this by over-stripping)
  - a turn with nothing but scaffolding writes no row
  - a degrade echo writes no row
  - an ordinary assistant turn still writes
  - WriteGate writes no assistant row for an empty reply
  - extract_user_message keeps its delegation-guard behaviour (a sticker
    extracts to "", and extraction is idempotent)
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory_layer.provenance import SourceClass
from memory_layer.scaffold import clean_user_turn, extract_user_message
from memory_layer.store import Store
from memory_layer.write_gate import WriteGate


def _fresh_store() -> Store:
    return Store(base_dir=Path(tempfile.mkdtemp(prefix="scaffold_test_")))


DAY, TS = "2026-09-21", "2026-09-21T13:58:45"


def _stored(s: Store) -> str:
    return s.get_content(DAY, TS, "user") or ""


# Verbatim shapes, copied from the code that builds them.
WRAPPER = (
    "The user is replying to this earlier message:\n\n"
    "  > bas karo ab\n\n"
    "Their new message is:\n\n"
    "  > kal dekh lenge\n\n"
    "The earlier message shows only WHAT THE USER IS REFERRING TO. It is "
    "conversation history, NOT verified fact: if it contains file listings, "
    "command output, numbers, or any other claim about the real world, you "
    "must re-derive it with a tool instead of repeating it."
)

STICKER = (
    "[Owner sent a sticker (emoji: 💋). Reply the way a friend would — ONE "
    "short, natural line in Hinglish matching the sticker's vibe. Do NOT "
    "describe or analyse the sticker. You MUST say actual words — never reply "
    "with only an emoji or a bare 👍, that is lazy. If the sticker is genuinely "
    "nothing, a quick real word (lol, accha, nice) still beats a thumbs-up. "
    "Variety rules: never reuse a line you already sent earlier today (your "
    "recent lines are right there in your history), and skip the worn-out "
    "cliches - no dil-khush-ho-gaya, no dil-se, no aww-openers, no love/sweet "
    "sap. React like a real friend: mostly dry and specific to the sticker, "
    "occasionally warm - never sappy.]"
)

PHOTO = (
    "[Owner sent a photo. Vision description: a terminal window with a red "
    "banner reading 'CUPS: scheduler not running', and a printer icon with a "
    "cross.]\n\nkya hua isme"
)

VOICE = (
    "[Owner sent a voice note. Transcript: \"yaar wo printer phir se off ho "
    "gaya, ek baar dekh le\"]"
)

#: A captionless photo, September generation: our description inside the
#: bracket, our reaction brief in a slab after it.
CAPTIONLESS_PHOTO = (
    "[Owner sent a photo with no caption. What it contains, for YOUR eyes "
    "only -- do NOT read it back to him:\nWhat the photo shows:\nThis is a "
    "mirror selfie of a man with dark curly hair and glasses.\n]\n\n"
    "React the way a friend would after seeing it — one short, natural line."
)

#: The 2026-07-16 splice: our brief begins mid-line inside the OCR text, so
#: there is no delimiter to split on.
SPLICED_OCR_PHOTO = (
    "[Owner sent a photo with no caption.\n\n"
    "[Extracted text from attached photo via OCR]:\nme when\nbaharjaake\n"
    "socialize krna\nho Actually look at it and react the way a friend would "
    "who just glanced at it — one or two natural lines.]"
)

#: 2026-06-16: an unbalanced bracket (the OCR text contains a "["), so the
#: preamble comes back unstripped rather than guessed at.
UNBALANCED_PHOTO = (
    "[Owner sent a photo with no caption.\n\n[Extracted text from attached "
    "photo via OCR]:\nCode\r\n[ v Auto\r\nSaved\nReact naturally and briefly."
)

VIDEO_OTHER = (
    "[The user sent a video clip. A frame-by-frame visual analysis of it:\n"
    "Frame 1: a television on a wall.\n]\n\nWhat is in this video? Summarise it."
)

SCREEN = (
    "[what's on Owner's screen]\nThe user is working in a terminal emulator, "
    "appearing to install and run a software build.\n\nOwner tapped you "
    "without typing — see if there's anything on screen he obviously wants "
    "done; if not, just greet him."
)

STICKER_ALT = (
    "[User sent a sticker. Emoji/alt text: ❤️. A high-resolution image "
    "representation of the sticker has been attached directly to this "
    "message. Please view and reply to the sticker's visual content.]"
)


# ---------------------------------------------------------------------------
# the reply wrapper
# ---------------------------------------------------------------------------

def test_reply_wrapper_is_stored_as_what_he_typed():
    s = _fresh_store()
    s.append_turn(DAY, TS, "user", WRAPPER)
    assert _stored(s) == "kal dekh lenge"
    day_text = s.read_day(DAY)
    assert "The earlier message shows" not in day_text
    assert "re-derive it with a tool" not in day_text


def test_wrapped_message_keeps_its_provenance_as_user_input():
    """The extracted text IS his, so it must not be filed as machinery."""
    s = _fresh_store()
    e = s.append_turn(DAY, TS, "user", WRAPPER)
    assert e.source_class == SourceClass.USER_INPUT.value


def test_wrapper_is_clean_wherever_it_sits_in_the_message():
    """handlers.py stacks a reply preamble in front of a sticker preamble."""
    s = _fresh_store()
    s.append_turn(DAY, TS, "user", WRAPPER + "\n\n" + STICKER)
    body = _stored(s)
    assert "The earlier message shows" not in body
    assert "Variety rules" not in body
    assert body == "kal dekh lenge\n\n[Owner sent a sticker (emoji: 💋)]"


def test_text_after_the_wrapper_is_kept():
    """A wrapper is a region to splice out, not the whole string. Replying to
    a message while sending a photo puts the wrapper first and the media
    preamble after it; returning only the capture loses both halves."""
    s = _fresh_store()
    s.append_turn(DAY, TS, "user", WRAPPER + "\n\n" + PHOTO)
    assert _stored(s) == "kal dekh lenge\n\n[Owner sent a photo] kya hua isme"
    assert "CUPS: scheduler not running" not in _stored(s)


# ---------------------------------------------------------------------------
# the sticker template
# ---------------------------------------------------------------------------

def test_sticker_template_becomes_the_fact_it_encodes():
    s = _fresh_store()
    e = s.append_turn(DAY, TS, "user", STICKER)
    body = _stored(s)
    assert body == "[Owner sent a sticker (emoji: 💋)]"
    assert "Variety rules" not in body
    # machinery wrote this line, so it must not claim he typed it
    assert e.source_class == SourceClass.SYSTEM.value


def test_sticker_record_survives_the_placeholder_emoji():
    """handlers.py writes '—' when Telegram gives no emoji."""
    body, machinery = clean_user_turn("[Owner sent a sticker (emoji: —). Reply the way a friend would.]")
    assert body == "[Owner sent a sticker (emoji: —)]"
    assert machinery is True


# ---------------------------------------------------------------------------
# the sticker template's other generation
# ---------------------------------------------------------------------------

def test_the_june_sticker_template_names_its_emoji():
    s = _fresh_store()
    e = s.append_turn(DAY, TS, "user", STICKER_ALT)
    assert _stored(s) == "[Owner sent a sticker (emoji: ❤️)]"
    assert e.source_class == SourceClass.SYSTEM.value


# ---------------------------------------------------------------------------
# media preambles: his caption, or the fact that media arrived
# ---------------------------------------------------------------------------

def test_a_captioned_photo_keeps_only_his_caption():
    """The tag is what the voice path already does, so a caption can never be
    read back as a message he typed."""
    s = _fresh_store()
    e = s.append_turn(DAY, TS, "user", PHOTO)
    assert _stored(s) == "[Owner sent a photo] kya hua isme"
    assert "CUPS: scheduler not running" not in _stored(s)
    assert e.source_class == SourceClass.USER_INPUT.value


def test_a_captionless_photo_becomes_the_fact_it_encodes():
    s = _fresh_store()
    e = s.append_turn(DAY, TS, "user", CAPTIONLESS_PHOTO)
    assert _stored(s) == "[Owner sent a photo with no caption]"
    assert e.source_class == SourceClass.SYSTEM.value


def test_a_brief_spliced_into_the_ocr_text_is_not_taken_for_his():
    """The 2026-07-16 family: "…socialize krna\\nho Actually look at it and
    react the way a friend would". There is no delimiter, so anything that
    tried to keep the OCR would truncate his own image's text."""
    s = _fresh_store()
    s.append_turn(DAY, TS, "user", SPLICED_OCR_PHOTO)
    assert _stored(s) == "[Owner sent a photo with no caption]"


def test_an_unbalanced_preamble_is_never_taken_for_his_caption():
    """2026-06-16: the bracket never closes, so _strip_media_preamble hands
    the preamble back rather than guessing. Storing that would put our prose
    under his name — the exact defect being fixed."""
    s = _fresh_store()
    s.append_turn(DAY, TS, "user", UNBALANCED_PHOTO)
    assert _stored(s) == "[Owner sent a photo with no caption]"


def test_a_reaction_brief_alone_is_not_his_words():
    """"What is in this video? Summarise it." is our instruction, so a video
    with no caption becomes the fact it encodes and nothing else."""
    s = _fresh_store()
    s.append_turn(DAY, TS, "user", VIDEO_OTHER)
    assert _stored(s) == "[Owner sent a video clip with no caption]"


def test_a_screen_share_becomes_the_fact_it_encodes():
    """He tapped the screen-share without typing; the description and the
    brief are both ours."""
    s = _fresh_store()
    e = s.append_turn(DAY, TS, "user", SCREEN)
    assert _stored(s) == "[Owner shared his screen]"
    assert "terminal emulator" not in _stored(s)
    assert e.source_class == SourceClass.SYSTEM.value


def test_a_media_record_is_idempotent():
    """Every stored shape must survive a second pass: these rows are written
    once, but the pruner and the writer share this function, so re-running it
    must not double-tag or re-record."""
    for raw, want in (
        (PHOTO, "[Owner sent a photo] kya hua isme"),
        (CAPTIONLESS_PHOTO, "[Owner sent a photo with no caption]"),
        (SPLICED_OCR_PHOTO, "[Owner sent a photo with no caption]"),
        (UNBALANCED_PHOTO, "[Owner sent a photo with no caption]"),
        (VIDEO_OTHER, "[Owner sent a video clip with no caption]"),
        (SCREEN, "[Owner shared his screen]"),
        (STICKER_ALT, "[Owner sent a sticker (emoji: ❤️)]"),
        (STICKER, "[Owner sent a sticker (emoji: 💋)]"),
    ):
        body, _ = clean_user_turn(raw)
        assert body == want, f"{raw[:40]!r} -> {body!r}, wanted {want!r}"
        again, _ = clean_user_turn(body)
        assert again == want, f"not idempotent: {body!r} -> {again!r}"


# ---------------------------------------------------------------------------
# everything else must be left alone
# ---------------------------------------------------------------------------

def test_a_voice_note_keeps_its_transcript():
    """His own words, spoken rather than typed — the boundary of the media
    rule, and the reason it is not simply "strip every preamble"."""
    s = _fresh_store()
    s.append_turn(DAY, TS, "user", VOICE)
    assert _stored(s) == VOICE


def test_his_words_outside_a_quote_are_kept_verbatim():
    """A replied-to message is conversation, not scaffolding: recall showing
    it is showing what he was answering."""
    s = _fresh_store()
    s.append_turn(DAY, TS, "user", '[Replying to: "kal dekh lenge"]\n\nwhere?')
    assert _stored(s) == '[Replying to: "kal dekh lenge"]\n\nwhere?'


def test_an_ocr_dump_keeps_its_text():
    """The image's own text, outside our bracket — content, not instruction,
    so it stays even though it arrived through the same pipeline."""
    s = _fresh_store()
    raw = '[Extracted text from attached photo via OCR]:\nLLM-Powered SQL Query Generator'
    s.append_turn(DAY, TS, "user", raw)
    assert _stored(s) == raw


def test_a_plain_message_is_untouched():
    s = _fresh_store()
    s.append_turn(DAY, TS, "user", "printer theek kar de")
    assert _stored(s) == "printer theek kar de"


# ---------------------------------------------------------------------------
# nothing to store
# ---------------------------------------------------------------------------

def test_a_user_turn_with_no_text_writes_no_row():
    s = _fresh_store()
    assert s.append_turn(DAY, TS, "user", "   ") is None
    assert list(s.iter_entries()) == []


def test_a_degrade_echo_is_not_stored_as_her_reply():
    """Six of these were stored on 2026-09-21; each then got rehydrated and
    re-emitted after the cloud had recovered."""
    for note in (
        "Hey! 😊 I'm running on the local fallback model because the cloud is down.",
        "The cloud model is down, so I'm using the local fallback to keep responding.",
    ):
        s = _fresh_store()
        assert s.append_turn(DAY, TS, "assistant", note) is None
        assert list(s.iter_entries()) == []


def test_an_ordinary_assistant_turn_is_still_stored():
    s = _fresh_store()
    e = s.append_turn(DAY, TS, "assistant", "haan bolo, kya scene hai")
    assert e is not None
    assert e.source_class == SourceClass.AGENT_AUTHORED.value


def test_an_explicit_source_class_still_wins():
    """gateway.py files sub-agent output as EXTERNAL_TOOL; the scaffolding
    rule must not clobber a class the caller set deliberately."""
    s = _fresh_store()
    e = s.append_turn(DAY, TS, "user", STICKER,
                      source_class=SourceClass.EXTERNAL_TOOL)
    assert e.source_class == SourceClass.EXTERNAL_TOOL.value


# ---------------------------------------------------------------------------
# WriteGate: the v2 half of an empty turn
# ---------------------------------------------------------------------------

def test_empty_reply_writes_only_the_user_half():
    s = Store(base_dir=Path(tempfile.mkdtemp(prefix="scaffold_gate_")))
    g = WriteGate(s, session_id=1, mode="redact")
    blocked, msg = g.offer("printer ka kya scene hai", "")
    assert blocked is False and msg == ""
    entries = list(s.iter_entries())
    assert len(entries) == 1
    assert entries[0].role == "user"
    assert "assistant" not in s.read_day(entries[0].day)


def test_whitespace_only_reply_is_also_skipped():
    s = Store(base_dir=Path(tempfile.mkdtemp(prefix="scaffold_gate2_")))
    g = WriteGate(s, session_id=1, mode="redact")
    g.offer("hello", "   \n  ")
    assert [e.role for e in s.iter_entries()] == ["user"]


def test_a_real_reply_is_still_written():
    s = Store(base_dir=Path(tempfile.mkdtemp(prefix="scaffold_gate3_")))
    g = WriteGate(s, session_id=1, mode="redact")
    g.offer("hello", "haan bol")
    assert [e.role for e in s.iter_entries()] == ["user", "assistant"]


# ---------------------------------------------------------------------------
# the delegation guards' view must not change
# ---------------------------------------------------------------------------

def test_extract_user_message_still_strips_everything_for_the_guards():
    assert extract_user_message(STICKER) == ""
    assert extract_user_message(WRAPPER) == "kal dekh lenge"
    assert extract_user_message(PHOTO) == "kya hua isme"


def test_extraction_is_idempotent():
    once = extract_user_message(WRAPPER)
    assert extract_user_message(once) == once
