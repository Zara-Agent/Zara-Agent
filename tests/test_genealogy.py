"""Tests for genealogy tracking — parent/child lineage for evolved skills."""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gateway.mutation import (
    MutationLog, MutationRecord, next_child_name,
)
from gateway.registry import SkillRegistry
from gateway.skill import Skill


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_log(tmp: Path) -> MutationLog:
    return MutationLog(tmp / "mutations.jsonl")


def _no_op(args, *, ctx):
    return "ok"


def _skill(name: str, *, parent: str = None, evolved_at: float = None) -> Skill:
    return Skill(
        name=name,
        description=f"test skill {name}",
        parameters={"type": "object", "properties": {}},
        fn=_no_op,
        parent=parent,
        evolved_at=evolved_at,
    )


# ---------------------------------------------------------------------------
# Skill: parent/children wiring
# ---------------------------------------------------------------------------

def test_skill_default_parent_is_none():
    """A freshly-built Skill has no parent and no children."""
    s = Skill("foo", "x", {"type": "object"}, _no_op)
    assert s.parent is None
    assert s.children == []


def test_registry_add_wires_parent_children():
    """Adding foo_v2 with parent=foo should add 'foo_v2' to foo.children."""
    reg = SkillRegistry()
    reg.add(_skill("foo"))
    reg.add(_skill("foo_v2", parent="foo"))
    foo = reg.get("foo")
    assert foo is not None
    assert "foo_v2" in foo.children
    assert reg.get("foo_v2").parent == "foo"


def test_registry_remove_drops_child_link():
    """Removing a child should clean up the parent's children list."""
    reg = SkillRegistry()
    reg.add(_skill("foo"))
    reg.add(_skill("foo_v2", parent="foo"))
    reg.remove("foo_v2")
    assert reg.get("foo").children == []


def test_registry_replace_updates_children_link():
    """Replacing a skill by re-adding it shouldn't leave stale children
    links on the old parent (when the new skill has a different parent
    or none)."""
    reg = SkillRegistry()
    reg.add(_skill("foo"))
    reg.add(_skill("foo_v2", parent="foo"))
    # Re-add foo_v2 with no parent
    reg.add(_skill("foo_v2", parent=None))
    assert reg.get("foo").children == []
    assert reg.get("foo_v2").parent is None


def test_registry_lineage_walks_ancestors():
    """lineage(foo_v3) with chain foo -> foo_v2 -> foo_v3 should return
    ancestors [foo_v2, foo]."""
    reg = SkillRegistry()
    reg.add(_skill("foo"))
    reg.add(_skill("foo_v2", parent="foo"))
    reg.add(_skill("foo_v3", parent="foo_v2"))
    info = reg.lineage("foo_v3")
    assert info["self"] == "foo_v3"
    assert info["ancestors"] == ["foo_v2", "foo"]
    assert info["descendants"] == []


def test_registry_lineage_returns_descendants():
    """lineage(foo) should list all direct children."""
    reg = SkillRegistry()
    reg.add(_skill("foo"))
    reg.add(_skill("foo_v2", parent="foo"))
    reg.add(_skill("foo_v3", parent="foo"))
    info = reg.lineage("foo")
    assert sorted(info["descendants"]) == ["foo_v2", "foo_v3"]


def test_registry_lineage_handles_unknown_skill():
    """lineage for a name not in the registry should return empty + None."""
    reg = SkillRegistry()
    reg.add(_skill("foo"))
    info = reg.lineage("nonexistent")
    assert info == {"ancestors": [], "descendants": [], "self": None}


def test_registry_lineage_breaks_cycles():
    """If a cycle exists (A.parent=B, B.parent=A), the walk must
    terminate — don't hang."""
    reg = SkillRegistry()
    # Direct cycle
    reg.add(_skill("A"))
    reg.add(_skill("B"))
    reg._skills["A"].parent = "B"
    reg._skills["B"].parent = "A"
    # Must return without hanging
    info = reg.lineage("A")
    # Both names should appear in the ancestors list (we walk until we
    # hit a seen node, so we'll have visited B then break on seeing A
    # again — meaning A itself is NOT in the ancestors list)
    assert "B" in info["ancestors"]
    assert "A" not in info["ancestors"]
    # And the total walk is bounded
    assert len(info["ancestors"]) < 100


def test_registry_evolutions_lists_evolved_skills():
    """evolutions() returns only skills that have a parent, sorted by
    evolved_at."""
    reg = SkillRegistry()
    reg.add(_skill("base"))
    t1 = time.time() - 100
    t2 = time.time() - 50
    t3 = time.time()
    reg.add(_skill("base_v2", parent="base", evolved_at=t1))
    reg.add(_skill("base_v3", parent="base", evolved_at=t2))
    reg.add(_skill("unrelated"))
    evs = reg.evolutions()
    names = [s.name for s in evs]
    assert "base" not in names
    assert "unrelated" not in names
    assert names == ["base_v2", "base_v3"]  # sorted by evolved_at


# ---------------------------------------------------------------------------
# MutationLog: lineage walking from disk
# ---------------------------------------------------------------------------

def test_mutation_log_lineage_finds_children():
    """If we record 'evolve_skill' with parent=foo and path=foo_v2,
    lineage(foo) should list foo_v2 in children."""
    tmp = Path(tempfile.mkdtemp(prefix="genealogy_"))
    try:
        log = _make_log(tmp)
        log.append(MutationRecord(
            ts=time.time(),
            actor="agent",
            kind="register_skill",
            path="foo",
            summary="initial",
            success=True,
        ))
        log.append(MutationRecord(
            ts=time.time(),
            actor="agent",
            kind="evolve_skill",
            path="foo_v2",
            summary="evolved from foo",
            success=True,
            parent="foo",
        ))
        info = log.lineage("foo")
        assert "foo_v2" in info["children"]
    finally:
        for p in tmp.glob("*"):
            try: p.unlink()
            except Exception: pass
        try: tmp.rmdir()
        except Exception: pass


def test_mutation_log_lineage_walks_ancestors():
    """A chain foo -> foo_v2 -> foo_v3 in the log should let
    lineage(foo_v3) walk back to foo."""
    tmp = Path(tempfile.mkdtemp(prefix="genealogy_chain_"))
    try:
        log = _make_log(tmp)
        t = time.time()
        log.append(MutationRecord(
            ts=t, actor="agent", kind="register_skill",
            path="foo", summary="initial", success=True,
        ))
        log.append(MutationRecord(
            ts=t+1, actor="agent", kind="evolve_skill",
            path="foo_v2", summary="evolved", success=True, parent="foo",
        ))
        log.append(MutationRecord(
            ts=t+2, actor="agent", kind="evolve_skill",
            path="foo_v3", summary="evolved", success=True, parent="foo_v2",
        ))
        info = log.lineage("foo_v3")
        paths = info["ancestors"]
        assert "foo" in paths
        assert "foo_v2" in paths
    finally:
        for p in tmp.glob("*"):
            try: p.unlink()
            except Exception: pass
        try: tmp.rmdir()
        except Exception: pass


def test_mutation_log_lineage_handles_no_records():
    """A fresh log with no records should return empty children + ancestors."""
    tmp = Path(tempfile.mkdtemp(prefix="genealogy_empty_"))
    try:
        log = _make_log(tmp)
        info = log.lineage("anything")
        assert info == {"ancestors": [], "children": []}
    finally:
        for p in tmp.glob("*"):
            try: p.unlink()
            except Exception: pass
        try: tmp.rmdir()
        except Exception: pass


def test_mutation_log_lineage_matches_skill_layout_path():
    """A record with path='skills/foo_v2/tools.py' and parent='foo' should
    still be discovered by lineage('foo') (basename matching)."""
    tmp = Path(tempfile.mkdtemp(prefix="genealogy_layout_"))
    try:
        log = _make_log(tmp)
        log.append(MutationRecord(
            ts=time.time(), actor="agent", kind="evolve_skill",
            path="skills/foo_v2/tools.py", summary="evolved", success=True,
            parent="foo",
        ))
        info = log.lineage("foo")
        assert "skills/foo_v2/tools.py" in info["children"]
    finally:
        for p in tmp.glob("*"):
            try: p.unlink()
            except Exception: pass
        try: tmp.rmdir()
        except Exception: pass


# ---------------------------------------------------------------------------
# next_child_name
# ---------------------------------------------------------------------------

def test_next_child_name_simple():
    """With no prior children, should return '<parent>_v2'."""
    tmp = Path(tempfile.mkdtemp(prefix="childname_simple_"))
    try:
        log = _make_log(tmp)
        assert next_child_name("foo", log) == "foo_v2"
    finally:
        for p in tmp.glob("*"):
            try: p.unlink()
            except Exception: pass
        try: tmp.rmdir()
        except Exception: pass


def test_next_child_name_avoids_existing():
    """If foo_v2 is already taken (in log or in `taken` set), should
    skip to foo_v3."""
    tmp = Path(tempfile.mkdtemp(prefix="childname_skip_"))
    try:
        log = _make_log(tmp)
        log.append(MutationRecord(
            ts=time.time(), actor="agent", kind="evolve_skill",
            path="foo_v2", summary="x", success=True, parent="foo",
        ))
        # foo_v2 in log -> next is v3
        assert next_child_name("foo", log) == "foo_v3"
        # Force a higher one
        log.append(MutationRecord(
            ts=time.time(), actor="agent", kind="evolve_skill",
            path="foo_v3", summary="x", success=True, parent="foo",
        ))
        assert next_child_name("foo", log) == "foo_v4"
    finally:
        for p in tmp.glob("*"):
            try: p.unlink()
            except Exception: pass
        try: tmp.rmdir()
        except Exception: pass


def test_next_child_name_respects_taken_set():
    """`taken` set should also block — useful for live registry names."""
    tmp = Path(tempfile.mkdtemp(prefix="childname_taken_"))
    try:
        log = _make_log(tmp)
        # Nothing in log, but foo_v2 is registered live
        assert next_child_name("foo", log, taken={"foo_v2"}) == "foo_v3"
    finally:
        for p in tmp.glob("*"):
            try: p.unlink()
            except Exception: pass
        try: tmp.rmdir()
        except Exception: pass


def test_next_child_name_handles_unrelated_logs():
    """Other skills in the log don't pollute foo's name space."""
    tmp = Path(tempfile.mkdtemp(prefix="childname_unrelated_"))
    try:
        log = _make_log(tmp)
        log.append(MutationRecord(
            ts=time.time(), actor="agent", kind="evolve_skill",
            path="bar_v2", summary="x", success=True, parent="bar",
        ))
        # foo has no records -> v2 is free
        assert next_child_name("foo", log) == "foo_v2"
    finally:
        for p in tmp.glob("*"):
            try: p.unlink()
            except Exception: pass
        try: tmp.rmdir()
        except Exception: pass


# ---------------------------------------------------------------------------
# End-to-end: registry + log together
# ---------------------------------------------------------------------------

def test_end_to_end_evolve_skill_simulation():
    """Simulate the full flow: parent in registry, agent writes a new
    skill file, log records it with parent=foo, registry adds it, both
    registry and log agree on lineage."""
    tmp = Path(tempfile.mkdtemp(prefix="genealogy_e2e_"))
    try:
        reg = SkillRegistry()
        reg.add(_skill("parser"))
        log = _make_log(tmp)

        # 1. propose child name
        child_name = next_child_name("parser", log, taken={s.name for s in reg.all()})
        assert child_name == "parser_v2"

        # 2. write tools.py (we'll just log the mutation, not actually
        # write the file — this test is about lineage, not IO)
        log.append(MutationRecord(
            ts=time.time(),
            actor="agent",
            kind="evolve_skill",
            path=child_name,
            summary="parser v2: handles nested arrays",
            success=True,
            parent="parser",
        ))

        # 3. register it
        reg.add(Skill(
            name=child_name,
            description="parser v2: handles nested arrays",
            parameters={"type": "object", "properties": {}},
            fn=_no_op,
            parent="parser",
            evolved_at=time.time(),
        ))

        # 4. both views agree
        reg_info = reg.lineage("parser_v2")
        log_info = log.lineage("parser_v2")
        assert reg_info["ancestors"] == ["parser"]
        assert log_info["ancestors"] == ["parser"]

        # 5. parent sees the child in both
        assert "parser_v2" in reg.children_of("parser")
        assert "parser_v2" in log.lineage("parser")["children"]
    finally:
        for p in tmp.glob("*"):
            try: p.unlink()
            except Exception: pass
        try: tmp.rmdir()
        except Exception: pass


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"  ok  {fn.__name__}")
            passed += 1
        except Exception as e:
            import traceback
            print(f"  FAIL {fn.__name__}: {e}")
            traceback.print_exc()
            failed += 1
    print(f"\n{passed}/{passed+failed} tests passed")
    sys.exit(1 if failed else 0)
