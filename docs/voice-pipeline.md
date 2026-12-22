# Voice pipeline (STT + TTS)

How Zara hears voice notes and how she talks back. Both run in the Telegram
process (`main_v2.py`) on the Pi. Code lives in `utils/voice_handler.py`.

## Speech-to-text (you → Zara)

You send a Telegram voice note → Zara transcribes it to text → the text goes
to the brain like any message.

Flow (`gateway_voice_path` in `main_v2.py`):

1. Download the `.ogg` voice note.
2. `transcribe_voice(path, lang)` in `utils/voice_handler.py`:
   - ffmpeg converts the ogg to mono 16 kHz WAV (`_ogg_to_wav`).
   - Vosk runs the WAV through a speech model (`_recognize`).
3. The transcript is sent to the gateway; Zara replies.

### The models

Vosk needs a downloaded model per language. On the Pi they live on the SSD:

- English: `/opt/zara-data/vosk/vosk-model-small-en-us-0.15`
- Hindi:   `/opt/zara-data/vosk/vosk-model-small-hi-0.22`

Pointed at by env vars in `.agent_env` (NOT the code default, which still
points at a dead Termux path):

```
VOSK_MODEL_PATH=/opt/zara-data/vosk/vosk-model-small-en-us-0.15
VOSK_MODEL_PATH_HI=/opt/zara-data/vosk/vosk-model-small-hi-0.22
```

Get the models from the Hugging Face mirror, NOT alphacephei.com (that host is
IPv6-only and the Pi can't reach it):
`https://huggingface.co/rhasspy/vosk-models/resolve/main/{en,hi}/...zip`

The `vosk` pip package must be in the venv (`friday/requirements.txt` lists it,
but the venv had drifted and it was missing — reinstall if STT dies).

### Language / Hinglish

`transcribe_voice(lang=...)` modes:

- `en` — English model only.
- `hi` — Hindi model only.
- `auto` — try both, keep the higher-confidence one.
- `hybrid` — run both but PREFER the Hindi transcript. **This is the default**
  (set in `gateway_voice_path`). The small English model turns Hindi into
  confident garbage ("how are you" → an English near-homophone); the Hindi model reads mixed
  Hinglish faithfully, and English loanwords still come through.

Per-chat override: the `set_stt_language` skill writes `session.stt_lang`.

### Replying to a voice note

If you *reply* to a voice note (instead of sending a fresh one), Zara
transcribes the replied-to note and answers about it. Handled in
`_resolve_reply_context` (`main_v2.py`), same pattern as reply-to-photo. Before
this existed, a voice reply fell into the generic "file" branch that told the
model to `download_media` — which failed with a "file not found" error.

## Text-to-speech (Zara → you)

When you send a voice note, Zara replies with voice too (`send_voice_reply`).
`synthesize_voice` uses **edge-tts** (Microsoft, needs internet) → mp3 →
ffmpeg → ogg/opus voice note. If edge-tts fails it falls back to **gTTS**
(Google — also needs internet), which always speaks English (`lang="en",
tld="ie"`), so the mode-aware Hindi voice is lost on the fallback path.

### Which voice

The voice follows the active persona **mode** (`DATA_DIR/zara_mode.json`):

- casual / pro / default → `hi-IN-SwaraNeural` (Hindi, natural for Hinglish)
- friday / jarvis / hermes → `en-IE-EmilyNeural` (English personas)

All env-overridable in `.agent_env`:

```
VOICE_NAME=hi-IN-SwaraNeural        # default (Hinglish)
VOICE_NAME_EN=en-IE-EmilyNeural     # friday/jarvis/hermes only
VOICE_RATE=-15%                     # speaking speed (was +0%, too fast)
VOICE_PITCH=+0Hz
```

Why Hindi by default: Zara replies in Hinglish, and the old Irish-English voice
mangled every Hindi word — it sounded "ajeeb".

## Testing without a phone

```bash
# make a test clip
.venv/bin/python -m edge_tts --voice hi-IN-SwaraNeural --rate=-15% \
  --text namaste --write-media /tmp/x.mp3
# transcribe it back
.venv/bin/python -c "from pathlib import Path; \
  from utils.voice_handler import transcribe_voice; \
  print(transcribe_voice(Path('/tmp/x.mp3'), 'hybrid'))"
```

Note: `edge_tts --rate` needs the equals form (`--rate=-15%`); a bare
`--rate -15%` is parsed as a flag and fails.

## Gotchas

- STT returning `conf=0.00 text=''` every time = the model path is wrong /
  the model is missing (not a recognition problem). Check `VOSK_MODEL_PATH`.
- The code defaults (`core/config.py`) still point voice + data paths at
  Termux (`/data/data/...`, `/sdcard`). The Pi relies on `.agent_env`
  overrides. Don't "fix" the defaults expecting them to be used.
- Poor transcript quality on Hinglish is the small model, not a bug. `hybrid`
  helps; a bigger model or faster-whisper would help more (heavier install).
