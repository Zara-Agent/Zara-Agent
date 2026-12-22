# Media reactions (photo / video / sticker)

How Zara reacts when you send a photo, video, or sticker on Telegram. This is
separate from voice notes (see `voice-pipeline.md`).

## Two handler sets on one client — the thing to know first

Zara registers **two** sets of Telegram handlers on the same account:

- **legacy** (`handlers.py`): `handle_photo`, `handle_sticker`, `handle_doc`,
  `handle_voice`.
- **v2 gateway** (`main_v2.py`): `gateway_video_path`, `gateway_voice_path`,
  and the text path.

`ZARA_GATEWAY_PRIMARY=1` makes v2 the main responder and the legacy text/voice
handlers return early. But the legacy **photo and sticker** handlers still fire.
So a single message can match more than one handler — that caused a bug (below).

## What handles what

| You send        | Handler                          | What it does |
|-----------------|----------------------------------|--------------|
| Photo           | `handle_photo` (legacy)          | OCR + vision, one short grounded reaction |
| Sticker         | `handle_sticker` (legacy)        | one short friend-style reaction |
| Video / GIF     | `gateway_video_path` (v2)        | samples frames → vision → reaction |
| Voice note      | `gateway_voice_path` (v2)        | see `voice-pipeline.md` |
| Other document  | `handle_doc` (legacy)           | save + (PDF/image) extract text |

## The video-sticker double-reply bug (fixed 2026-07-16)

A Telegram **video/animated sticker** is, in Telethon, BOTH `.video` AND
`.sticker` at the same time. So it matched **two** handlers:

- `handle_sticker` → short reaction
- `gateway_video_path` → a full frame-by-frame breakdown

= two replies for one sticker, and the first was often wrong because
`handle_sticker` tried to open the `.webm` with Pillow (which can't), fed vision
a broken byte, and misread it (a sad-kitten sticker → a generic "are you ok?").

Fix:
- `_is_video_msg` (`main_v2.py`) now returns False for stickers, so a video
  sticker only goes to `handle_sticker` (one short reaction, no essay).
- `handle_sticker` extracts a real frame from `.webm` with
  `ffmpeg -vf thumbnail` instead of Pillow, so vision sees the actual sticker.
  Lottie `.tgs` can't be rasterized → falls back to reacting from the emoji.

## Reaction style (Owner's call)

First-contact media reaction = **one short, grounded, friend-style line** — like
someone who actually looked. NOT filler (a generic "what happened"), NOT a redundant description
of the obvious ("this is a kitten napping" — he sent it, he knows). The prompts
in `handle_photo` (no-caption branch) and `gateway_video_path` (no-caption
branch) enforce this.

Want the detailed breakdown? **Reply** to the photo/video and ask — the
reply-to-media path (`_resolve_reply_context`) runs full vision on demand and
returns the tag `[video]` / `[photo]` (which also suppresses sub-agent
delegation so Zara answers about the media herself).

## Gotchas

- Adding a new incoming-media handler? Check it doesn't overlap an existing one
  (the sticker/video overlap is exactly how the double-reply happened).
- `handle_photo` sends a "Processing..." status message then deletes it — don't
  mistake that for a duplicate reply.
- Video verification without a phone is hard; trust the log line
  `v2 video: analysed clip for chat ...`.
