"""test_portfolio.py — portfolio channel parser + store + report.

Uses the EXACT message formats from the live channel.

Run:  python tests/test_portfolio.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.portfolio import parse_message, PortfolioStore, report_text, render_graph

_VISIT = (
    "🔔 Portfolio Visit #1\n\n"
    "📍 Silchar, IN\n"
    "💻 Linux aarch64\n"
    "📱 420x934\n"
    "🕐 6/11/2026, 11:11:16 PM\n\n"
    "📊 Total Views: 1 (1 by this visitor)"
)
_VISIT2 = (
    "🔔 Portfolio Visit #1\n\n"
    "📍 Gurugram, IN\n"
    "💻 Win32\n"
    "📱 1680x1050\n"
    "🕐 6/3/2026, 4:29:49 PM\n\n"
    "📊 Total Views: 1 (1 by this visitor)"
)
_INQUIRY = (
    "📩 New portfolio inquiry\n\n"
    "From: hi <visitor@example.com>\n\n"
    "Message:\n"
    "hi"
)
_RUNNING_TOTAL = "📊 Total Views: 3 (2 by this visitor)"  # not a visit block


def test_parse_visit():
    d = parse_message(_VISIT)
    assert d["kind"] == "visit"
    assert d["city"] == "Silchar" and d["country"] == "IN"
    assert d["platform"] == "Linux aarch64"
    assert d["resolution"] == "420x934"
    assert d["total_views"] == 1


def test_parse_inquiry():
    d = parse_message(_INQUIRY)
    assert d["kind"] == "inquiry"
    assert d["email"] == "visitor@example.com"
    assert d["name"] == "hi"
    assert d["message"] == "hi"


def test_running_total_ignored():
    assert parse_message(_RUNNING_TOTAL) is None
    assert parse_message("") is None
    assert parse_message("random noise") is None


def test_store_and_stats():
    s = PortfolioStore(Path(tempfile.mkdtemp()) / "pf.db")
    assert s.record_message(_VISIT, tg_id=1) == "visit"
    assert s.record_message(_VISIT2, tg_id=2) == "visit"
    assert s.record_message(_INQUIRY, tg_id=3) == "inquiry"
    # idempotent on tg_id
    assert s.record_message(_VISIT, tg_id=1) == "visit"  # parsed again...
    st = s.stats()
    assert st["total_visits"] == 2, st          # ...but not double-counted
    assert st["total_inquiries"] == 1
    cities = dict(st["by_city"])
    assert cities.get("Silchar") == 1 and cities.get("Gurugram") == 1
    assert dict(st["by_country"]).get("IN") == 2


def test_report_text():
    s = PortfolioStore(Path(tempfile.mkdtemp()) / "pf.db")
    s.record_message(_VISIT, tg_id=1)
    s.record_message(_VISIT2, tg_id=2)
    rep = report_text(s)
    assert "Portfolio Analytics" in rep
    assert "Silchar" in rep and "Gurugram" in rep


def test_render_graph_optional():
    s = PortfolioStore(Path(tempfile.mkdtemp()) / "pf.db")
    s.record_message(_VISIT, tg_id=1)
    s.record_message(_VISIT2, tg_id=2)
    out = render_graph(s, out_path=Path(tempfile.mkdtemp()) / "g.png")
    # PIL may be absent in some envs — accept None, but if present, file exists
    if out is not None:
        assert Path(out).exists()


def _run_all():
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {e!r}")
    print(f"\n{'ALL GREEN' if fails == 0 else f'{fails} FAILURES'}")
    return fails


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
