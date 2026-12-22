"""Strip the prompts we inject ourselves out of what reaches memory.

Three blocks Zara's pipeline builds are instructions, not speech, and all
three were being persisted as though Owner had typed them:

  * the structured reply wrapper (``main_v2.py::_resolve_reply_context``),
    which buries his actual message inside an instruction block;
  * the sticker template (``handlers.py::handle_sticker``), a ~700-char
    instruction block whose only fact is which emoji he sent;
  * the media preambles — photo, video, screen-share — which put our vision
    description and our reaction brief in his slot, and were fixed in a
    second pass on 2026-09-22 once the first two stopped crowding them out.

Measured 2026-09-21: 80 stored ``user`` rows carried scaffolding with
``source_class='user_input'``, back to 2026-09-12. Recall re-injects them
verbatim, so her own prompt text came back as conversation — and the reply
wrapper is exactly how a stored degrade note got quoted back into her
context and re-emitted (six times that day). A further 257 media rows were
measured on 2026-09-22, back to 2026-06-06.

What is NOT stripped is as deliberate: a voice note's transcript is his own
words, an OCR dump is his image's text, and a quote of an earlier message is
conversation. See :func:`media_turn`.

Why this module exists rather than the logic living in ``gateway/``: the
store needs it, and ``memory_layer`` imports nothing from ``gateway`` (a
layering that must not be broken). ``gateway/legacy_guards.py`` re-exports
``extract_user_message`` for the delegation guards, which need the same
split for a different reason — a guard must never match a work verb that WE
wrote (bug 1, 2026-08-18).
"""
from __future__ import annotations

import re

#: The structured text-reply wrapper built by main_v2.py::_resolve_reply_context.
_REPLY_WRAPPER_RX = re.compile(
    r"Their new message is:\s*(.*?)(?:\n\nThe earlier message shows|\Z)",
    re.DOTALL,
)

#: The sticker instruction block built by handlers.py::handle_sticker. The
#: instruction body contains no brackets, so ``[^\]]*`` cannot overrun it.
_STICKER_RX = re.compile(
    r"\[Owner sent a sticker \(emoji: ([^)]*)\)\.[^\]]*\]",
)

#: Where the wrapper's own prose starts. Everything from here to the end of
#: the instruction paragraph is ours and goes; what sits outside it does not.
_REPLY_HEAD = "The user is replying to this earlier message:"

#: The June sticker template, which names the emoji instead of bracketing it.
#: Same defect as ``_STICKER_RX`` and the same fix; a different generation.
_STICKER_ALT_RX = re.compile(
    r"\[User sent a sticker\.\s*Emoji/alt text:\s*([^.,\]\n]+)",
)

#: Media preambles that were being stored as though he had said them. Each is
#: (prefix of the stored row, family). Measured 2026-09-22 against the live
#: store: 257 such rows, six shapes, June through September.
_MEDIA_FAMILIES = (
    ("[Owner sent a photo with no caption", "photo"),
    ("[Owner sent a photo.", "photo"),
    ("[Owner sent a video clip with no caption", "video"),
    ("[The user sent a video clip.", "video"),
    ("[what's on Owner's screen]", "screen"),
    ("[User sent a sticker.", "sticker"),
)

#: What the row becomes when nothing he typed survives. The "with no caption"
#: wording is our own preamble's, kept so the record reads the same whichever
#: generation it came from.
_MEDIA_RECORD = {
    "photo": "[Owner sent a photo with no caption]",
    "video": "[Owner sent a video clip with no caption]",
    "screen": "[Owner shared his screen]",
}

#: Tag kept in front of a caption he DID write — the shape the voice path
#: already stores ("[Owner sent a voice note. Transcript: ...]"), so a photo's
#: caption is never read back as a message he typed.
_MEDIA_TAG = {
    "photo": "[Owner sent a photo]",
    "video": "[Owner sent a video clip]",
}

#: Our reaction brief for a captionless photo/video. Cut as a substring, not
#: matched as a line: the July generation puts it in its own slab outside the
#: bracket, the 2026-07-16 family splices it into the OCR text mid-line
#: ("...socialize krna\nho Actually look at it and react the way a friend
#: would"), and June's sits inside the bracket.
_OUR_BRIEF_HEADS = (
    "React the way a friend would",
    "Reply the way a friend would",
    "React naturally and briefly",
    "Actually look at it and react the way a friend would",
    "What is in this video? Summarise it.",
)


def _strip_media_preamble(text: str) -> str:
    r"""Drop a leading ``[...]`` pipeline preamble, counting bracket depth.

    Every media path in main_v2.py / handlers.py prepends a bracketed
    instruction block ahead of what Owner actually typed — file, photo,
    voice, video, reel, sticker and save-video all share the shape
    ``[ ...our instructions... ]\n\n{his text}``.

    Depth-counting rather than a regex because those preambles embed free
    text (vision descriptions, voice transcripts, file captions) that can
    itself contain brackets and blank lines, so neither a greedy nor a
    non-greedy ``\[.*\]`` cut is safe. Loops because handlers.py can stack
    a reply preamble and a sticker preamble in one message.
    """
    out = text
    for _ in range(4):              # bounded; preambles never nest deeper
        s = out.lstrip()
        if not s.startswith("["):
            break
        depth, close = 0, -1
        for i, ch in enumerate(s):
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    close = i
                    break
        if close == -1:
            # Unbalanced — a stray "[" inside a caption. Fall back to the
            # first "]" that ends a paragraph; if there is none, keep the
            # text rather than guessing.
            m = re.search(r"\]\s*\n\n", s)
            if not m:
                break
            close = m.start()
        out = s[close + 1:]
    return out


def _media_offset(text: str) -> "tuple[int, str] | None":
    """Earliest media-preamble prefix in ``text`` -> ``(index, family)``."""
    best: "tuple[int, str] | None" = None
    for prefix, family in _MEDIA_FAMILIES:
        i = text.find(prefix)
        if i != -1 and (best is None or i < best[0]):
            best = (i, family)
    return best


def _looks_like_our_block(text: str) -> bool:
    """Is this leftover still carrying part of a preamble we wrote?

    ``_strip_media_preamble`` bails out rather than guessing when a bracket is
    unbalanced, handing the preamble back untouched (2026-06-16, a photo
    whose OCR text contains a ``[``). Without this the caller would take that
    block for his caption and store our prose under his name — the exact
    defect this module exists to remove.
    """
    return _media_offset(text) is not None or text.lstrip().startswith("[")


def _with_head(head: str, tail: str) -> str:
    head = head.strip()
    return f"{head}\n\n{tail}" if head else tail


def media_turn(text: str) -> "tuple[str, bool] | None":
    r"""If ``text`` carries one of our media preambles, return what to STORE.

    ``(stored_text, machinery_written)``, or ``None`` when the row is not one
    of ours. This runs on the text the store is about to record, never on the
    prompt: the model still needs the vision description to react to the photo
    at all, and that separation is the whole point — the preamble is prompt,
    the turn is memory, and they were the same string.

    The rule is attribution, not tidiness. A turn is stored in HIS voice, and
    our vision description, OCR dump and reaction brief are not things he
    said. So a caption he wrote is kept verbatim behind a tag, and a photo he
    sent without one becomes the fact it encodes.

    The description is dropped rather than kept because it cannot be cleanly
    separated from the instruction — see ``_OUR_BRIEF_HEADS`` — and because
    it was generated as prompt material ("for YOUR eyes only — do NOT read it
    back to him"), not as a record of the conversation. Dropping it is a real
    cost: the store is the only place a photo's content was ever written
    down. ``prune_poisoned.py`` keeps every byte it removes in an archive for
    exactly that reason.
    """
    if not text:
        return None
    found = _media_offset(text)
    if found is None:
        return None
    i, family = found
    head, body = text[:i], text[i:]

    if family == "sticker":
        m = _STICKER_ALT_RX.match(body)
        emoji = (m.group(1) if m else "").strip()
        return _with_head(head, f"[Owner sent a sticker (emoji: {emoji})]"), True

    rest = _strip_media_preamble(body)
    for brief in _OUR_BRIEF_HEADS:
        rest = rest.split(brief)[0]
    rest = rest.strip().lstrip(":").strip()

    if family == "screen":
        # He tapped the screen-share without typing: everything outside the
        # bracket is our description and our brief, and none of it is his.
        return _with_head(head, _MEDIA_RECORD["screen"]), True
    if rest and not _looks_like_our_block(rest):
        return _with_head(head, f"{_MEDIA_TAG[family]} {rest}"), False
    return _with_head(head, _MEDIA_RECORD[family]), True


def extract_user_message(text: str) -> str:
    """Return only what Owner actually TYPED.

    Strips the scaffolding we inject ourselves — the structured reply
    wrapper, any bracketed media preamble, and the ``> `` quote markers —
    so the delegation guards can never match a work verb that WE wrote.

    This is the whole of bug 1: a file reply injects "To use/read/analyze
    it, call download_media ...", ``analy[sz]e`` is in WORK_REQUEST_RX, and
    so a bare a short ack on a file reply spawned Sia (2026-08-18 04:46).
    The text-reply wrapper was already stripped for exactly this reason;
    the media preambles never were.

    Idempotent — safe to call on already-extracted text.

    NOT what the memory store should use: dropping every media preamble
    also drops a photo's vision description and a voice note's transcript,
    which are real memory. Use :func:`clean_user_turn` there.
    """
    if not text:
        return ""
    out = text
    m = _REPLY_WRAPPER_RX.search(out)
    if m:
        out = m.group(1)
    out = _strip_media_preamble(out)
    out = re.sub(r"^\s*>\s?", "", out, flags=re.MULTILINE)
    return out.strip()


def _rebuild_without_reply_wrapper(text: str) -> str:
    """Return ``text`` with the reply wrapper replaced by the message it
    carries, keeping whatever sat before and after the wrapper.

    ``extract_user_message`` gets away with returning only the captured
    message because the delegation guards want nothing else. The store
    cannot: handlers.py stacks a reply wrapper *in front of* a sticker
    preamble, so taking only the capture would silently drop the turn's
    real content. Splice instead of replace — the wrapper is a region,
    not the whole string.
    """
    m = _REPLY_WRAPPER_RX.search(text)
    if not m:
        return text
    # The captured message is rendered as a blockquote; the "> " markers
    # are ours, so they go. Only this path drops them, so a message he
    # typed that begins with "> " keeps it.
    msg = re.sub(r"^\s*>\s?", "", m.group(1), flags=re.MULTILINE).strip()

    # The wrapper's own prose begins at its opening line. rfind, not find:
    # a replied-to message quoted inside the wrapper could carry the same
    # words, and the copy that matters is the last one before the match.
    start = text.rfind(_REPLY_HEAD, 0, m.end())
    if start < 0:
        start = m.start()

    # _REPLY_WRAPPER_RX stops just after the marker that OPENS the closing
    # instruction paragraph, so the wrapper ends at the first blank line
    # after the match — main_v2.py:1213-1217 writes that paragraph as one
    # block, joined by single spaces. If the marker never appeared, the
    # match already ran to the end of the message and there is no tail.
    end = text.find("\n\n", m.end())
    tail = text[end:] if end != -1 else ""

    pieces = [text[:start].strip(), msg, tail.strip()]
    return "\n\n".join(p for p in pieces if p)


def clean_user_turn(text: str) -> tuple[str, bool]:
    """Return ``(text_to_store, machinery_written)`` for a ``user`` turn.

    Three blocks that are not speech are split back into what is:

    * a reply wrapper becomes the message he actually typed;
    * a sticker template — either generation — becomes the fact it encodes,
      ``[Owner sent a sticker (emoji: 💋)]``: the event is real memory, our
      700-character brief on how to react to it is not;
    * a media preamble becomes his caption, or the fact that media arrived —
      see :func:`media_turn`, which carries the reasoning.

    A voice note is deliberately NOT in that set. Its transcript is his own
    words, spoken rather than typed, and both the text and the fact it was
    spoken are memory. Photos and screen-shares are the opposite case: what
    sits in their preamble is our model's analysis of an image, and the store
    kept it in his voice.

    ``machinery_written`` is True only when none of the stored text is his —
    the sticker and media records — so the caller can file it as SYSTEM rather
    than claiming Owner typed it. An extracted wrapper message and a kept
    caption are his, so they stay ordinary user input.
    """
    if not text:
        return text, False
    out = _rebuild_without_reply_wrapper(text)
    s = _STICKER_RX.search(out)
    if s:
        emoji = (s.group(1) or "").strip()
        record = f"[Owner sent a sticker (emoji: {emoji})]"
        out = (out[:s.start()] + record + out[s.end():]).strip()
        return out, True
    media = media_turn(out)
    if media is not None:
        return media
    return out.strip(), False
