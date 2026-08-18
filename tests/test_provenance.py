"""tests/test_provenance.py — source_class provenance on memory writes.

Zara's turns recorded only role=user|assistant, which conflates three very
different things under "assistant": her own words, a sub-agent's report,
and system-generated lines. Sub-agent reports routinely embed scraped web
pages verbatim, and every stored turn is rehydrated into a later prompt as
privileged context — so that conflation is the memory-poisoning surface
(OWASP ASI06 / MITRE ATLAS AML.T0080).
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory_layer.provenance import (  # noqa: E402
    VALID, SourceClass, coerce, for_role, label,
)
from memory_layer.store import IndexEntry, Store  # noqa: E402


def _store():
    return Store(Path(tempfile.mkdtemp()))


# ── the vocabulary ─────────────────────────────────────────────────────────

def test_classes_match_owasp_agent_memory_guard():
    """Named to match AMG's SourceClass so a policy layer can be adopted
    later without re-labelling the corpus."""
    assert {"user_input", "agent_authored", "external_tool", "system"} <= VALID


def test_external_tool_and_unknown_are_untrusted():
    assert SourceClass.EXTERNAL_TOOL.is_trusted is False
    assert SourceClass.UNKNOWN.is_trusted is False
    for sc in (SourceClass.USER_INPUT, SourceClass.AGENT_AUTHORED,
               SourceClass.SYSTEM):
        assert sc.is_trusted is True


def test_coerce_is_permissive_and_fails_closed():
    """A label we cannot parse must never read as trusted."""
    for bad in (None, "", "  ", "nonsense", "EXTERNAL_TOOLS", 42, object()):
        assert coerce(bad) is SourceClass.UNKNOWN, bad
    assert coerce("EXTERNAL_TOOL") is SourceClass.EXTERNAL_TOOL   # case
    assert coerce(" user_input ") is SourceClass.USER_INPUT       # whitespace
    assert coerce(SourceClass.SYSTEM) is SourceClass.SYSTEM       # idempotent


def test_for_role_fallback():
    assert for_role("user") is SourceClass.USER_INPUT
    assert for_role("assistant") is SourceClass.AGENT_AUTHORED
    assert for_role("tool") is SourceClass.UNKNOWN
    assert for_role("") is SourceClass.UNKNOWN


def test_only_external_tool_gets_a_rendered_label():
    """UNKNOWN is untrusted but deliberately NOT rendered: many of many
    legacy turns are UNKNOWN, so marking it would fire on ~99.5% of recalled
    lines — no signal, ~20 wasted tokens a turn, and it teaches the model to
    skip provenance markers so the one that matters stops landing."""
    assert label(SourceClass.EXTERNAL_TOOL)
    assert label(SourceClass.UNKNOWN) == ""
    assert label(SourceClass.AGENT_AUTHORED) == ""
    assert label(SourceClass.USER_INPUT) == ""
    assert label(SourceClass.SYSTEM) == ""


def test_unknown_is_still_untrusted_even_though_it_is_unlabelled():
    """The asymmetry must not leak into policy: rendering and trust are
    separate decisions."""
    assert SourceClass.UNKNOWN.is_trusted is False
    assert label(SourceClass.UNKNOWN) == ""


def test_enum_round_trips_as_a_plain_string():
    """It goes into sqlite as TEXT; the str mixin must survive that."""
    assert SourceClass.EXTERNAL_TOOL.value == "external_tool"
    assert f"{SourceClass.EXTERNAL_TOOL.value}" == "external_tool"


# ── the store ──────────────────────────────────────────────────────────────

def test_explicit_source_class_persists():
    s = _store()
    s.append_turn("2026-08-18", "2026-08-18T10:00:00", "assistant",
                  "Zoya found this on the web", SourceClass.EXTERNAL_TOOL)
    e = s.get_entry("2026-08-18", "2026-08-18T10:00:00", "assistant")
    assert e.source_class == "external_tool"


def test_omitted_source_class_falls_back_to_role():
    s = _store()
    s.append_turn("2026-08-18", "2026-08-18T10:00:00", "user", "hi")
    s.append_turn("2026-08-18", "2026-08-18T10:00:01", "assistant", "hello")
    assert s.get_entry("2026-08-18", "2026-08-18T10:00:00",
                       "user").source_class == "user_input"
    assert s.get_entry("2026-08-18", "2026-08-18T10:00:01",
                       "assistant").source_class == "agent_authored"


def test_append_returns_the_class_it_wrote():
    s = _store()
    e = s.append_turn("2026-08-18", "2026-08-18T10:00:00", "assistant",
                      "x", SourceClass.SYSTEM)
    assert e.source_class == "system"


def test_a_bad_label_is_stored_as_unknown_not_rejected():
    s = _store()
    s.append_turn("2026-08-18", "2026-08-18T10:00:00", "assistant",
                  "x", "not_a_real_class")
    e = s.get_entry("2026-08-18", "2026-08-18T10:00:00", "assistant")
    assert e.source_class == "unknown"


def test_provenance_survives_every_read_path():
    """iter_entries, keyword_search and relevance_search must all carry it,
    not just get_entry — recall uses the search paths."""
    s = _store()
    s.append_turn("2026-08-18", "2026-08-18T10:00:00", "assistant",
                  "quantum widget benchmark results", SourceClass.EXTERNAL_TOOL)
    got = [e for e in s.iter_entries()]
    assert got and got[0].source_class == "external_tool", "iter_entries"

    kw = s.keyword_search("quantum widget")
    assert kw and kw[0].source_class == "external_tool", "keyword_search"

    rel = s.relevance_search("quantum widget")
    assert rel and rel[0][0].source_class == "external_tool", "relevance_search"


def test_indexentry_still_builds_positionally_without_the_column():
    """Old call sites construct IndexEntry(*row) with 6 values."""
    e = IndexEntry("2026-08-18", "2026-08-18T10:00:00", "user", 1, 2, "p")
    assert e.source_class == "unknown"


def test_migration_adds_the_column_to_an_existing_db():
    """The live index.sqlite predates the column; opening must migrate it."""
    import sqlite3
    d = Path(tempfile.mkdtemp())
    s1 = _store()
    s1 = Store(d)
    s1.append_turn("2026-08-18", "2026-08-18T10:00:00", "user", "hi")
    s1.close()
    # simulate a pre-provenance DB by dropping the column
    conn = sqlite3.connect(str(d / "index.sqlite"))
    conn.execute("ALTER TABLE turns DROP COLUMN source_class")
    conn.commit(); conn.close()
    s2 = Store(d)                       # must re-add it, not crash
    cols = {r[1] for r in s2._conn.execute("PRAGMA table_info(turns)")}
    assert "source_class" in cols
    # and the pre-existing row reads back as UNKNOWN, not a guess
    assert s2.get_entry("2026-08-18", "2026-08-18T10:00:00",
                        "user").source_class == "unknown"


def test_migration_is_idempotent():
    d = Path(tempfile.mkdtemp())
    for _ in range(3):
        Store(d).close()
    s = Store(d)
    cols = [r[1] for r in s._conn.execute("PRAGMA table_info(turns)")]
    assert cols.count("source_class") == 1


def test_idempotent_append_does_not_change_the_class():
    s = _store()
    s.append_turn("2026-08-18", "2026-08-18T10:00:00", "assistant", "x",
                  SourceClass.EXTERNAL_TOOL)
    s.append_turn("2026-08-18", "2026-08-18T10:00:00", "assistant", "x",
                  SourceClass.AGENT_AUTHORED)          # re-try, same triple
    assert s.get_entry("2026-08-18", "2026-08-18T10:00:00",
                       "assistant").source_class == "external_tool"


# ── rendering ──────────────────────────────────────────────────────────────

def test_recall_block_marks_untrusted_and_not_trusted():
    from memory_layer.recall import render_prompt_block_rich
    trusted = IndexEntry("2026-08-18", "2026-08-18T10:00:00", "assistant",
                         1, 2, "p", "agent_authored")
    untrusted = IndexEntry("2026-08-18", "2026-08-18T11:00:00", "assistant",
                           1, 2, "p", "external_tool")
    legacy = IndexEntry("2026-07-01", "2026-07-01T11:00:00", "assistant",
                        1, 2, "p", "unknown")
    block = render_prompt_block_rich([
        (trusted, "she said this herself", 1.0),
        (untrusted, "a sub-agent pasted this", 0.9),
        (legacy, "written before provenance", 0.8),
    ])
    assert "via tool/sub-agent, unverified" in block
    # the trusted line must NOT carry a marker
    line = [l for l in block.splitlines() if "she said this herself" in l][0]
    assert "_(" not in line, line
    # nor the legacy backlog — see test_only_external_tool_gets_a_label
    line = [l for l in block.splitlines() if "before provenance" in l][0]
    assert "_(" not in line, line


def _run_all():
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    ok = 0
    for name, fn in fns:
        try:
            fn(); print(f"ok    {name}"); ok += 1
        except Exception as e:
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{ok}/{len(fns)} tests passed")
    return ok == len(fns)


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)
