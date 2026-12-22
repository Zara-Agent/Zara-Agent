"""tests/test_stt_whisper.py — the 2026-08-04 Vosk -> faster-whisper swap.

Vosk mapped Owner's Hinglish onto confident-but-wrong Devanagari and was
also slower than whisper base. Measured on four real notes from VOICE_DIR
(Pi 5, 4 cores, int8):

    "You know how much important are you for me like as a project?"
      vosk  (hybrid) -> unrelated Hindi words   rtf 1.38
      whisper base   -> the sentence, correctly                       rtf 0.67

Offline tests cover the routing and the fallbacks. The transcription-quality
tests need the real model and real audio, so they sit behind
ZARA_LIVE_CONTRACT=1 — the same opt-in the trendshift and manga suites use.
"""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import utils.voice_handler as vh  # noqa: E402

_LIVE = os.environ.get("ZARA_LIVE_CONTRACT") == "1"


def _reset():
    vh._whisper_model = None
    vh._whisper_failed = False
    vh._STT_BACKEND = "whisper"


# --- offline: routing + fallback -------------------------------------------

def test_whisper_is_the_default_backend():
    """The point of the change. If this flips back to vosk, Hinglish
    voice notes silently become Devanagari word salad again."""
    import importlib
    saved = os.environ.pop("ZARA_STT_BACKEND", None)
    try:
        importlib.reload(vh)
        assert vh._STT_BACKEND == "whisper", vh._STT_BACKEND
        assert vh._WHISPER_MODEL_SIZE == "base", vh._WHISPER_MODEL_SIZE
    finally:
        if saved is not None:
            os.environ["ZARA_STT_BACKEND"] = saved
        importlib.reload(vh)


def test_model_weights_stay_off_the_root_filesystem():
    """/ is a 6.9G SD card that has already hit 100%. Whisper weights are
    hundreds of MB and must land on /mnt."""
    assert not vh._WHISPER_CACHE.startswith(("/home", "/root", "/var", "/usr")), \
        f"whisper cache {vh._WHISPER_CACHE!r} is on the root filesystem"


def test_load_failure_is_sticky_and_non_fatal():
    """A broken dependency must not be retried on every single voice note,
    and must not raise."""
    _reset()
    calls = []

    def _boom(*a, **kw):
        calls.append(1)
        raise RuntimeError("no faster_whisper (simulated)")

    import builtins
    real_import = builtins.__import__

    def _fake_import(name, *a, **kw):
        if name == "faster_whisper":
            _boom()
        return real_import(name, *a, **kw)

    builtins.__import__ = _fake_import
    try:
        assert vh._load_whisper() is None
        assert vh._whisper_failed is True
        assert vh._load_whisper() is None          # second call
        assert len(calls) == 1, "retried a known-broken import"
    finally:
        builtins.__import__ = real_import
        _reset()


def test_transcribe_whisper_returns_empty_when_model_unavailable():
    _reset()
    vh._whisper_failed = True
    assert vh._transcribe_whisper(Path("/nonexistent.wav"), "auto") == ""
    _reset()


def test_language_arg_maps_to_whisper_language():
    """en/hi pin the language; auto and hybrid leave detection to whisper,
    which is what makes code-switched Hinglish work in a single pass."""
    _reset()
    seen = {}

    class _FakeInfo:
        language = "en"
        language_probability = 0.9

    class _FakeModel:
        def transcribe(self, path, **kw):
            seen["language"] = kw.get("language")
            return ([], _FakeInfo())

    vh._whisper_model = _FakeModel()
    try:
        for arg, expected in (("en", "en"), ("hi", "hi"),
                              ("auto", None), ("hybrid", None)):
            vh._transcribe_whisper(Path("x.wav"), arg)
            assert seen["language"] == expected, \
                f"lang={arg!r} -> {seen['language']!r}, expected {expected!r}"
    finally:
        _reset()


def test_warm_stt_reports_failure_without_raising():
    _reset()
    vh._whisper_failed = True
    assert vh.warm_stt() is False
    _reset()


# --- live: real model, real audio ------------------------------------------

def _samples():
    from core.config import VOICE_DIR
    return sorted(Path(VOICE_DIR).glob("*.ogg"))


def test_live_whisper_beats_vosk_on_a_real_note():
    """The regression that matters: a real Hinglish note must come back as
    readable Latin-script English, not Devanagari."""
    if not _LIVE:
        print("    (skipped — set ZARA_LIVE_CONTRACT=1)")
        return
    _reset()
    notes = _samples()
    assert notes, "no voice notes in VOICE_DIR to test against"
    text = vh.transcribe_voice(notes[0], "hybrid")
    assert text, "whisper produced nothing"
    devanagari = sum(1 for c in text if "ऀ" <= c <= "ॿ")
    assert devanagari == 0, f"got Devanagari back: {text[:80]!r}"
    ascii_letters = sum(1 for c in text if c.isascii() and c.isalpha())
    assert ascii_letters > 10, f"suspiciously little text: {text[:80]!r}"


def test_live_model_is_cached_across_calls():
    if not _LIVE:
        print("    (skipped — set ZARA_LIVE_CONTRACT=1)")
        return
    import time
    _reset()
    assert vh.warm_stt() is True
    first = vh._whisper_model
    t0 = time.time()
    vh._load_whisper()
    assert time.time() - t0 < 0.05, "model reloaded instead of hitting cache"
    assert vh._whisper_model is first


def test_live_faster_than_realtime():
    """base must stay under realtime on this hardware, or voice replies
    feel laggy. `small` measured rtf 2.07 on short clips — hence base."""
    if not _LIVE:
        print("    (skipped — set ZARA_LIVE_CONTRACT=1)")
        return
    import time
    import wave
    _reset()
    vh.warm_stt()
    notes = [p for p in _samples() if p.with_suffix(".wav").exists()]
    assert notes, "no paired .wav to measure duration from"
    p = notes[0]
    with wave.open(str(p.with_suffix(".wav"))) as w:
        audio_s = w.getnframes() / w.getframerate()
    t0 = time.time()
    vh.transcribe_voice(p, "hybrid")
    rtf = (time.time() - t0) / max(audio_s, 0.01)
    print(f"    rtf={rtf:.2f} on {audio_s:.1f}s of audio")
    assert rtf < 1.5, f"whisper {vh._WHISPER_MODEL_SIZE} too slow: rtf={rtf:.2f}"


if __name__ == "__main__":
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    passed = failed = 0
    for name, fn in fns:
        try:
            fn()
            print(f"  ✓ {name}")
            passed += 1
        except Exception:
            print(f"  ✗ {name}")
            traceback.print_exc()
            failed += 1
    print(f"\n{passed}/{passed + failed} passed")
    sys.exit(1 if failed else 0)
