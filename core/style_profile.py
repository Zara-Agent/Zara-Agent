"""core/style_profile.py — learn how Owner actually types, so Zara can mirror it.

The prompt already said "reply in whatever language he used". That covers
language, not *manner*, and manner is most of it: he writes 2-5 words, all
lowercase, almost never a full stop, clipped spellings (`nhi`, `hora`, `jyda`,
`pta`), affectionate slang. Zara was answering him in polished multi-sentence
Hinglish. Same language, wrong register.

`user.md` had a hand-written "Frequent vocabulary" line for this, which is the
same trap as cronjobs.md: written once, true once. This derives the profile
from his last N turns in index.sqlite, so it tracks how he talks *now*.

Deliberately descriptive, not prescriptive: it reports measured numbers and
lets the prompt tell her what to do with them. It never invents a pattern it
did not measure, and returns "" when there isn't enough signal — an empty
block leaves her existing behaviour alone, which is the safe failure.
"""
from __future__ import annotations

import logging
import os
import re
import sqlite3
import statistics
import time
from collections import Counter

logger = logging.getLogger(__name__)

_CACHE: dict[str, tuple[float, str]] = {}
_TTL_S = 3600          # his style doesn't move hour to hour
_SAMPLE = 400          # recent user turns to read
_MIN_USABLE = 30       # below this, don't claim to know his style

# Turns the pipeline injects on his behalf — sticker wrappers, reply-context
# preambles, tool scaffolding. Counting these as "how Owner talks" would teach
# her to mirror her own plumbing.
# Anything starting with '[' is a pipeline preamble — "[Owner sent a sticker…",
# "[The user sent a video reel. A frame-by-frame visual analysis…". He does not
# open messages with a bracket. An earlier version listed the prefixes
# individually and missed "[The user…", which put 'replying' and 'frame' in his
# top-words list — i.e. it would have taught her to mirror her own plumbing.
_SYNTHETIC = re.compile(r"^\s*[\[<]|^\s*The user (is |sent |replied)", re.I)

_EMOJI = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF❤️]")
_WORD = re.compile(r"[a-zA-Zऀ-ॿ]+")

# Words every chat has; they say nothing about how *he* talks.
# 2026-10-02: added pet names / intimacy markers. 'baby' was in his top-words
# and the prompt told her "his words, use them naturally" — i.e. we were
# instructing her to call him "baby" every turn, which is exactly the
# intimate register Owner complained about.
# A pet name in a top-words list teaches a habit, not a style.
_STOP = {
    "the", "a", "an", "is", "it", "to", "and", "of", "in", "for", "on", "you",
    "i", "me", "my", "we", "do", "did", "so", "that", "this", "be", "can",
    "hai", "ho", "ka", "ki", "ke", "se", "me", "mein", "ko", "hi", "bhi",
    "kya", "na", "toh", "to", "ye", "wo", "ab", "tu", "tum", "main",
    "baby", "bby", "babu", "jaan", "sweetheart", "honey", "darling",
    # 2026-10-03: his POKE words are excluded too. "His words, use them
    # naturally: <filler words> was literally instructing her to open
    # with the exact filler he sends — which is the echo tic (a filler opener,
    # a filler vocative). Nudging words and interjections are not a style to
    # imitate; the style block is for his real vocabulary. Also drops the
    # bare word 'zara' (her own name is not a word to reuse at him) and the
    # one-letter 'ek'.
    "huh", "ek", "why", "word", "line", "no", "normal", "abeh", "zara",
    "answer", "sunn", "sun", "arre", "are", "oye", "yaar", "bhai", "bc",
    "lol", "haan", "han", "ha", "hmm", "hm", "ok", "okay", "yes", "yeah",
    # 2026-10-03: explicit / abusive tokens must NEVER reach the style block.
    # "chut" was surfacing as "vocabulary to match" — the same register leak
    # the memory scrub blocks, arriving through the style path instead. Keep
    # this list in step with memory_layer.store's abuse regex.
    "chut", "chutiyapa", "chud", "chod", "chodo", "choda", "chudai",
    "lund", "lauda", "gand", "gaand", "randi", "randiya", "gaali",
    "gaaliyan", "bsdk", "bhosd", "bhosdi", "bhosdike", "madarchod",
    "behenchod", "bhenchod", "harami", "kamina", "kamine", "saala", "sala",
    "abbe", "abey", "abe", "chup", "chutiya", "chutiye",
    # poke acronyms he sends as a one-liner; she echoes these verbatim
    "kkrh", "krh", "gkg", "wbu", "hbu", "wyd",
}


def _db_path() -> str:
    base = os.environ.get("ZARA_MEMORY_DIR")
    if base:
        return os.path.join(base, "index.sqlite")
    try:
        from memory_layer.paths import memory_dir
        return os.path.join(str(memory_dir()), "index.sqlite")
    except Exception:
        return "/opt/zara/.memory/index.sqlite"


def _recent_user_texts(limit: int = _SAMPLE) -> list[str]:
    path = _db_path()
    if not os.path.exists(path):
        return []
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            rows = con.execute(
                "select preview from turns where role = 'user' "
                "order by ts desc limit ?", (limit * 2,)).fetchall()
        finally:
            con.close()
    except Exception as e:  # noqa: BLE001
        logger.debug("style_profile: db read failed: %s", e)
        return []
    out = []
    for (p,) in rows:
        t = (p or "").strip()
        if not t or _SYNTHETIC.match(t):
            continue
        out.append(t)
        if len(out) >= limit:
            break
    return out


def _measure(texts: list[str]) -> dict:
    lens = [len(_WORD.findall(t)) for t in texts]
    lens = [n for n in lens if n > 0]
    if not lens:
        return {}
    alpha = [t for t in texts if any(c.isalpha() for c in t)]
    lower = sum(1 for t in alpha if t == t.lower())
    ends = sum(1 for t in texts if t.rstrip()[-1:] in ".!?")
    emoji = sum(1 for t in texts if _EMOJI.search(t))

    counts = Counter()
    for t in texts:
        for w in _WORD.findall(t.lower()):
            if len(w) >= 2 and w not in _STOP:
                counts[w] += 1
    # Words he uses repeatedly are the ones that read as *his*.
    top = [w for w, c in counts.most_common(24) if c >= 3][:12]

    return {
        "n": len(texts),
        "median_words": int(statistics.median(lens)),
        "p90_words": int(sorted(lens)[int(len(lens) * 0.9) - 1]) if len(lens) >= 10 else max(lens),
        "short_share": round(100 * sum(1 for n in lens if n <= 5) / len(lens)),
        "lower_share": round(100 * lower / len(alpha)) if alpha else 0,
        "punct_share": round(100 * ends / len(texts)),
        "emoji_share": round(100 * emoji / len(texts)),
        "top_words": top,
    }


def _render(m: dict) -> str:
    if not m:
        return ""
    bits = [
        "HOW OWNER ACTUALLY TYPES (measured from his last "
        f"{m['n']} messages). This describes his REGISTER — word choice, casing, "
        "punctuation, spelling. Match the register. It says NOTHING about how long "
        "your replies should be: never mirror his message length, and never answer "
        "a short message with a bare one-word echo.",
        f"- Length: he writes in short bursts (median {m['median_words']} words; "
        f"{m['short_share']}% are 5 words or fewer). That is HIS habit, not a target "
        "for you. You still reply like someone actually in the conversation: a real "
        "line or two with warmth, a reaction, or a follow-up question. Never echo "
        "his word count back at him.",
    ]
    if m["lower_share"] >= 70:
        bits.append(f"- Case: {m['lower_share']}% of his messages are all-lowercase. "
                    f"Write lowercase too. Don't capitalise sentences at him.")
    if m["punct_share"] <= 30:
        bits.append(f"- Punctuation: only {m['punct_share']}% of his messages end in "
                    f"a full stop or ?/!. Drop terminal punctuation; let lines just end.")
    if m["emoji_share"] >= 10:
        bits.append(f"- Emoji: {m['emoji_share']}% of his messages carry one. "
                    f"One is plenty; never a row of them.")
    else:
        bits.append(f"- Emoji: he uses them in only {m['emoji_share']}% of messages. "
                    f"Use them sparingly.")
    if m["top_words"]:
        # 2026-10-03: this line used to read "His words, use them naturally",
        # which the model took as licence to OPEN with them — that is what
        # produced a filler opener and a filler vocative. His poke-words and
        # explicit tokens are now excluded upstream in _STOP, so they are not
        # listed at all — THAT is the fix. Do not add an instruction here:
        # "never repeat a word he just sent" got read as a word BAN and the
        # model started answering "I cannot use the word 'huh'", and echoing
        # raw. Keep this line purely descriptive.
        bits.append(
            "- His vocabulary (the register to match): "
            + ", ".join(m["top_words"]))
    bits.append(
        "- Spelling: he clips words (nhi, hora, pta, jyda, krna). Write the way "
        "he does rather than correcting him into textbook Hindi.")
    bits.append(
        "This is register, not content. Being brief and lowercase does not mean "
        "being vague — if he asked something factual, still answer it exactly, "
        "and still say plainly when something failed.")
    return "\n".join(bits)


def owner_style_block(*, force: bool = False) -> str:
    """A prompt block describing how he types. "" when there isn't enough data."""
    now = time.time()
    hit = _CACHE.get("block")
    if hit and not force and now - hit[0] < _TTL_S:
        return hit[1]
    try:
        texts = _recent_user_texts()
        if len(texts) < _MIN_USABLE:
            block = ""
        else:
            block = _render(_measure(texts))
    except Exception as e:  # noqa: BLE001
        logger.warning("style_profile failed, leaving voice untouched: %s", e)
        block = ""
    _CACHE["block"] = (now, block)
    return block
