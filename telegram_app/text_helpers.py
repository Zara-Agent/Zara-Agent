"""Pure helpers on message text and photos: tool-block stripping, intents, prompts."""

import re
from telegram_app.log import logger


# ── reply-context cleanup: strip tool-output blocks ──────────────────
# When the user replies to a bot message that contained an appended tool
# error (legacy agent used to tack "⚙️ **send_reaction** Output: ```...```"
# onto its outgoing text), the LLM saw the error string as if the user
# had said it, and parrotted the same canned response back.  This helper
# drops those blocks so the LLM only sees real user text.
_REPLY_TOOL_OUTPUT_RE = re.compile(
    r"\u26ed\ufe0f\s+\*\*[^*]+\*\*\s+Output:\s*\n```[^\n]*\n.*?```",
    flags=re.DOTALL,
)
_REPLY_TOOL_INLINE_RE = re.compile(
    r"\n\n\*\*[^*]+\*\*:\s+[^\n]+(?=\n|$)",
    flags=re.MULTILINE,
)


def _strip_tool_blocks(text):
    if not text:
        return text
    out = _REPLY_TOOL_OUTPUT_RE.sub("", text)
    out = _REPLY_TOOL_INLINE_RE.sub("", out)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return out


def _is_affirm(s: str) -> bool:
    import re as _re
    s = (s or "").strip().lower()
    if len(s) > 25:                       # confirmations are short
        return False
    toks = set(_re.findall(r"[a-z]+", s))
    return bool(toks & {
        "yes", "yep", "yeah", "ya", "yup", "sure", "ok", "okay", "go",
        "explain", "do", "please", "haan", "ha", "han", "sahi", "dekh",
        "dekho", "bata", "batao", "kar", "karo", "y"}) or s in (
        "go ahead", "break it down", "go for it")


def _is_neg(s: str) -> bool:
    import re as _re
    s = (s or "").strip().lower()
    if len(s) > 25:
        return False
    toks = set(_re.findall(r"[a-z]+", s))
    return bool(toks & {
        "no", "nope", "nah", "dont", "skip", "nahi", "mat", "cancel", "leave"})


def _is_save_intent(text: str) -> bool:
    """True if the text asks to SAVE/KEEP a media item (not analyze it).

    Hinglish + English. Only meaningful when a video/photo is present in
    context -- so "save this video" / "rakh do" / "keep it" save the clip
    instead of running vision on it. "save battery" / "save power" are
    filtered (not a media save). Called only from the video save branches.
    """
    import re as _re
    s = (text or "").strip().lower()
    if not s or len(s) > 200:
        return False
    toks = set(_re.findall(r"[a-z]+", s))
    if toks & {"battery", "power", "energy"}:
        return False  # "save battery" -- not a media save
    if toks & {"save", "rakh", "store"}:
        return True
    if "keep" in toks and (toks & {"this", "it", "the", "video", "clip", "ye", "vo"}):
        return True
    return False


def _build_photo_prompt(desc: str, ocr: str, caption: str) -> str:
    """Turn what we saw in a photo into the text the gateway gets.

    `desc` is the VLM description, `ocr` the OCR.space text (either may be
    empty), `caption` whatever Owner typed with the image. The two readers
    answer different questions: the VLM describes the scene, OCR reads dense
    screenshot text far more reliably, so both are offered when present.
    """
    parts = []
    if desc:
        parts.append(f"What the photo shows:\n{desc}")
    if ocr:
        parts.append(f"Text read out of it by OCR:\n{ocr}")
    seen = "\n\n".join(parts)
    if caption:
        return (f"[Owner sent a photo. What it contains, for YOUR eyes only "
                f"-- do not read it back to him:\n{seen}\n]\n\n{caption}")
    # No caption = no question asked. The failure mode here is a bland
    # restatement of the obvious ("nice choice!"), or worse, repeating a
    # reaction already given to the same thing earlier in the chat.
    return (f"[Owner sent a photo with no caption. What it contains, for YOUR "
            f"eyes only -- do NOT read it back to him:\n{seen}\n]\n\n"
            f"React the way a friend would who just glanced at it: one or two "
            f"natural lines that engage with something SPECIFIC in it. Do NOT "
            f"narrate or list what it shows -- he sent it, he already knows. "
            f"Do NOT give a generic filler reaction. Read the conversation "
            f"above first: if you have already reacted to this same thing "
            f"earlier, do not say that again -- pick up a detail you have not "
            f"mentioned yet, or ask about one. If a tool would genuinely help "
            f"here (looking something up, saving it, tracking it), use it.")


def _photo_ocr(path) -> str:
    """OCR.space text for an image; '' on any failure. The v1 photo path fed
    this to the model and it is worth keeping -- screenshots are mostly text."""
    try:
        from utils import ocr_image_file
        out = (ocr_image_file(str(path)) or "").strip()
        return "" if out.startswith("Error:") else out
    except Exception as e:
        logger.warning(f"photo OCR failed: {e}")
        return ""
