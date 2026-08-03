"""tests/test_manga_type_filter.py — the manga/manhwa/manhua `type` filter.

Covers the 2026-08-04 fix for a silent no-op: `_MANHWA_TAGS_BY_TYPE` used
to map type=manhwa|webtoon|manhua onto MangaDex *tag names* that do not
exist. `_tag_map()` returned nothing for them, `if ids:` was False,
`includedTags[]` was never sent, and the search ran completely unfiltered
— while the reply header still said "(manhwa)". Origin is not a tag on
MangaDex; it lives on the `originalLanguage` attribute.

Two layers here:

  * offline — the resolver's shape, and that an unsatisfiable filter
    RAISES rather than degrading to "no filter"
  * live contract (opt-in via ZARA_LIVE_CONTRACT=1) — asserts against the
    real API that the tags/params we depend on still exist. The original
    bug shipped green precisely because every test mocked the upstream.
"""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.manga_tools import (  # noqa: E402
    _TYPE_FILTERS, _VALID_TYPES, _type_params, TypeFilterUnavailable,
)

_LIVE = os.environ.get("ZARA_LIVE_CONTRACT") == "1"
_FAKE_TAGS = {"long strip": "3e2b8dae-350e-4ab8-a8ce-016e844b9f0d",
              "romance": "423e2eae-a7a2-4a8b-ac03-a8351462d71d"}


# --- offline -----------------------------------------------------------------

def test_any_returns_no_filter():
    assert _type_params("any") == {}
    assert _type_params("") == {}
    assert _type_params(None) == {}


def test_manhwa_filters_by_korean_origin_not_a_tag():
    """The whole point of the fix: manhwa is originalLanguage=ko."""
    p = _type_params("manhwa", _FAKE_TAGS)
    assert p == {"originalLanguage[]": ["ko"]}, p
    assert "includedTags[]" not in p, "manhwa is an origin, not a tag"


def test_manhua_covers_both_chinese_locales():
    p = _type_params("manhua", _FAKE_TAGS)
    assert p["originalLanguage[]"] == ["zh", "zh-hk"], p


def test_manga_filters_to_japanese_origin():
    assert _type_params("manga", _FAKE_TAGS) == {"originalLanguage[]": ["ja"]}


def test_webtoon_combines_origin_and_format_tag():
    p = _type_params("webtoon", _FAKE_TAGS)
    assert p["originalLanguage[]"] == ["ko"]
    assert p["includedTags[]"] == [_FAKE_TAGS["long strip"]]


def test_long_is_format_only_any_origin():
    p = _type_params("long", _FAKE_TAGS)
    assert p == {"includedTags[]": [_FAKE_TAGS["long strip"]]}


def test_unknown_type_raises_rather_than_silently_unfiltered():
    """The regression guard. Returning {} here is what made type=manhwa a
    no-op — {} means "no filter", so the caller would have searched
    everything and labelled it with the type the user asked for."""
    for bad in ("manwha", "korean", "nonsense"):
        try:
            _type_params(bad, _FAKE_TAGS)
        except TypeFilterUnavailable:
            continue
        raise AssertionError(f"{bad!r} should raise, not return a filter")


def test_missing_format_tag_raises_when_it_was_the_only_constraint():
    """If MangaDex ever drops "Long Strip", type=long has nothing left to
    filter on and must fail loudly."""
    try:
        _type_params("long", {})          # empty tag map
    except TypeFilterUnavailable:
        return
    raise AssertionError("type=long with no 'long strip' tag must raise")


def test_missing_format_tag_degrades_when_origin_still_pins_it():
    """type=webtoon without the tag is still meaningfully Korean — keep
    the origin constraint rather than failing the whole call."""
    p = _type_params("webtoon", {})
    assert p == {"originalLanguage[]": ["ko"]}, p


def test_every_valid_type_is_resolvable():
    for t in _VALID_TYPES:
        if t == "any":
            continue
        p = _type_params(t, _FAKE_TAGS)
        assert p, f"type={t!r} resolved to an empty (= no-op) filter"


def test_table_declares_a_constraint_for_every_non_any_type():
    for t, spec in _TYPE_FILTERS.items():
        if t == "any":
            continue
        assert spec["langs"] or spec["tags"], \
            f"{t!r} declares neither langs nor tags — it can only no-op"


# --- live contract (opt-in) --------------------------------------------------
# These are the tests whose absence let the original bug ship green.

def test_live_mangadex_still_has_the_format_tags_we_depend_on():
    if not _LIVE:
        print("    (skipped — set ZARA_LIVE_CONTRACT=1)")
        return
    from tools.manga_tools import _tag_map
    tmap = _tag_map()
    needed = {n.lower() for s in _TYPE_FILTERS.values() for n in s["tags"]}
    missing = sorted(n for n in needed if n not in tmap)
    assert not missing, f"MangaDex no longer publishes tag(s): {missing}"


def test_live_mangadex_has_no_manhwa_tag_so_origin_is_the_only_way():
    """Pins the finding itself. If MangaDex ever ADDS a manhwa tag this
    fails, prompting a deliberate re-think — not a silent divergence."""
    if not _LIVE:
        print("    (skipped — set ZARA_LIVE_CONTRACT=1)")
        return
    from tools.manga_tools import _tag_map
    tmap = _tag_map()
    for absent in ("manhwa", "webtoon", "manhua"):
        assert absent not in tmap, (
            f"MangaDex now HAS a {absent!r} tag — _TYPE_FILTERS may want it")


def test_live_original_language_actually_filters():
    if not _LIVE:
        print("    (skipped — set ZARA_LIVE_CONTRACT=1)")
        return
    from tools.manga_tools import _get
    d = _get("/manga", {"limit": 5, "originalLanguage[]": ["ko"],
                        "contentRating[]": ["safe"]})
    rows = d.get("data") or []
    assert rows, "no Korean titles came back at all"
    langs = {r["attributes"].get("originalLanguage") for r in rows}
    assert langs == {"ko"}, f"originalLanguage[] leaked non-ko rows: {langs}"


def test_live_manga_random_still_rejects_original_language():
    """_random_from_list exists solely because /manga/random 400s on
    originalLanguage. If MangaDex starts accepting it, delete that helper."""
    if not _LIVE:
        print("    (skipped — set ZARA_LIVE_CONTRACT=1)")
        return
    import urllib.request
    import urllib.error
    url = ("https://api.mangadex.org/manga/random"
           "?contentRating%5B%5D=safe&originalLanguage%5B%5D=ko")
    try:
        urllib.request.urlopen(url, timeout=20)
    except urllib.error.HTTPError as e:
        assert e.code == 400, f"expected 400, got {e.code}"
        return
    raise AssertionError(
        "/manga/random now accepts originalLanguage — _random_from_list "
        "can be replaced with a plain /manga/random call")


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
