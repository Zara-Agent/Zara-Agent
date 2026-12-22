"""download_media without message_id: finds the newest media message,
honors filename_hint, returns filename+message_id; explicit-id path and
no-media errors stay intact. Standalone test (repo convention)."""
import asyncio
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.telegram_tools import tool_download_media, _msg_filename


class FakeAttr:
    def __init__(self, file_name):
        self.file_name = file_name


class FakeDoc:
    def __init__(self, file_name):
        self.attributes = [FakeAttr(file_name)]


class FakeMedia:
    def __init__(self, file_name):
        self.document = FakeDoc(file_name)


class FakeMsg:
    def __init__(self, mid, file_name=None):
        self.id = mid
        self.media = FakeMedia(file_name) if file_name else None


class FakeClient:
    """Just enough of TelegramClient for tool_download_media."""

    def __init__(self, msgs):
        self._msgs = msgs  # newest first, like iter_messages

    async def get_entity(self, t):
        return "entity"

    async def get_messages(self, entity, ids=None, **kw):
        for m in self._msgs:
            if m.id == ids:
                return m
        return None

    def iter_messages(self, entity, limit=50):
        msgs = self._msgs[:limit]

        async def gen():
            for m in msgs:
                yield m
        return gen()

    async def download_media(self, msg, file=None):
        p = Path(file) / (_msg_filename(msg) or f"media_{msg.id}.bin")
        p.write_text("x")
        return str(p)


def _run(coro):
    return asyncio.get_event_loop().run_until_complete(coro)


_TMP = tempfile.mkdtemp(prefix="dlm_")


def test_no_id_picks_latest_media():
    client = FakeClient([FakeMsg(30), FakeMsg(29, "notes.txt"), FakeMsg(28, "resume.pdf")])
    r = _run(tool_download_media(client, {"target": "1", "save_dir": _TMP}))
    assert r.get("status") == "ok", r
    assert r["data"]["message_id"] == 29, r
    assert r["data"]["filename"] == "notes.txt", r


def test_filename_hint_filters():
    client = FakeClient([FakeMsg(30), FakeMsg(29, "notes.txt"), FakeMsg(28, "resume.pdf")])
    r = _run(tool_download_media(client, {"target": "1", "filename_hint": ".pdf", "save_dir": _TMP}))
    assert r.get("status") == "ok", r
    assert r["data"]["message_id"] == 28, r
    assert r["data"]["filename"] == "resume.pdf", r


def test_explicit_id_still_works():
    client = FakeClient([FakeMsg(29, "notes.txt"), FakeMsg(28, "resume.pdf")])
    r = _run(tool_download_media(client, {"target": "1", "message_id": 28, "save_dir": _TMP}))
    assert r.get("status") == "ok", r
    assert r["data"]["filename"] == "resume.pdf", r


def test_explicit_id_no_media_and_nothing_else_errors():
    client = FakeClient([FakeMsg(30)])
    r = _run(tool_download_media(client, {"target": "1", "message_id": 30, "save_dir": _TMP}))
    assert r.get("status") == "error", r
    assert "No media message" in r.get("message", ""), r


def test_explicit_id_without_media_falls_back_and_says_so():
    client = FakeClient([FakeMsg(30), FakeMsg(29, "notes.txt")])
    r = _run(tool_download_media(client, {"target": "1", "message_id": 30, "save_dir": _TMP}))
    assert r.get("status") == "ok", r
    assert "had no media" in r["data"]["note"], r


def test_no_media_anywhere_errors():
    client = FakeClient([FakeMsg(30), FakeMsg(29)])
    r = _run(tool_download_media(client, {"target": "1", "save_dir": _TMP}))
    assert r.get("status") == "error", r


def test_hint_no_match_returns_newest_and_flags_the_guess():
    client = FakeClient([FakeMsg(29, "notes.txt")])
    r = _run(tool_download_media(client, {"target": "1", "filename_hint": "zzz", "save_dir": _TMP}))
    assert r.get("status") == "ok", r
    assert "no media matched" in r["data"]["note"], r


def _run_all():
    passed = failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
                passed += 1
            except Exception as e:
                print(f"FAIL {name}: {e}")
                failed += 1
    print(f"\n{passed} passed, {failed} failed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
