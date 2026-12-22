"""Consolidation must never mistake Zara's words for facts about Owner.

All data below is invented. A word that only appears in Zara's own turns of
phrase must stay attributed to her, so the extractor needs a speaker on every line.
"""
import sys

sys.path.insert(0, __file__.rsplit("/", 2)[0])

from memory_layer.consolidation import _label_speakers  # noqa: E402

# The real shape of a day file.
DAY = """# 2030-01-01

## 08:00:00 — user

> find me something new to try

## 08:00:09 — assistant

> Lining them up now, they will land like a shower of comets.

## 08:05:00 — user

> my locker number is 4417
""".splitlines()


def test_zaras_comets_line_is_attributed_to_zara():
    out = _label_speakers(DAY)
    comets = [l for l in out if "comets" in l.lower()]
    assert len(comets) == 1, comets
    assert comets[0].startswith("Zara:"), comets[0]


def test_owners_own_statement_is_attributed_to_owner():
    out = _label_speakers(DAY)
    locker = [l for l in out if "4417" in l]
    assert locker and locker[0].startswith("Owner:"), locker


def test_every_line_carries_a_speaker():
    """An unlabelled line is the exact ambiguity that caused the bug."""
    out = _label_speakers(DAY)
    assert out, "no lines returned"
    for line in out:
        assert line.split(":", 1)[0] in ("Owner", "Zara", "unknown"), line


def test_headings_are_not_emitted_as_content():
    out = _label_speakers(DAY)
    assert not any("##" in l for l in out), out


def test_quote_before_any_heading_is_not_guessed():
    """Attributing an orphan line to Owner would reintroduce the bug."""
    out = _label_speakers(["> orphan line with no heading above it"])
    assert out and out[0].startswith("unknown:"), out


def test_blank_quotes_dropped():
    assert _label_speakers(["## 01:00:00 — user", ">", ">   "]) == []


def _run_all():
    fails = 0
    for n, f in sorted(globals().items()):
        if n.startswith("test_") and callable(f):
            try:
                f()
                print(f"  PASS {n}")
            except AssertionError as e:
                fails += 1
                print(f"  FAIL {n}: {e}")
    print("all green" if not fails else f"{fails} FAILURE(S)")
    return fails


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
