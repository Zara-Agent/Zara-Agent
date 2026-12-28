"""The assistant half of a turn gets the same PII filter as the user half."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory_layer.store import Store          # noqa: E402
from memory_layer.write_gate import WriteGate  # noqa: E402

MAIL = "visitor@example.com"


def _written(mode, user, reply, approve=False):
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(Path(tmp))
        gate = WriteGate(store, session_id=1, mode=mode)
        gate.offer(user, reply)
        if approve:
            gate.resolve("yes")
        return "".join(p.read_text(encoding="utf-8")
                       for p in Path(tmp).rglob("*.md"))


def test_reply_is_redacted_on_every_write_path():
    for mode, user, approve in (("redact", "hello there", False),
                                ("redact", f"mail {MAIL}", False),
                                ("ask", f"mail {MAIL}", True)):
        text = _written(mode, user, f"sure, writing to {MAIL} now", approve)
        assert "writing to" in text, (mode, user)
        assert MAIL not in text, (mode, user)


def _run_all():
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok {name}")


if __name__ == "__main__":
    _run_all()
