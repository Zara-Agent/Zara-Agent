"""Anthropic-style Agent Skills: folder-based SKILL.md loader.

Standalone test (repo convention)."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import agent_skills as ag


class FakeRegistry:
    def __init__(self):
        self.skills = {}

    def add(self, skill):
        self.skills[skill.name] = skill


def test_slug_is_registry_safe():
    assert ag._slug("commit-message") == "commit_message"
    assert ag._slug("Last 30 Days!") == "Last_30_Days"
    # result must satisfy the Skill name rule ([A-Za-z0-9_], alnum sans _)
    s = ag._slug("a-b c/d")
    assert s.replace("_", "").isalnum()


def test_parse_frontmatter():
    text = "---\nname: foo\ndescription: bar baz\n---\n\nDo the thing."
    name, desc, body = ag._parse_frontmatter(text)
    assert name == "foo"
    assert desc == "bar baz"
    assert body == "Do the thing."


def test_parse_skill_md_falls_back_to_dir_name():
    d = Path(tempfile.mkdtemp()) / "my-skill"
    d.mkdir()
    (d / "SKILL.md").write_text("no frontmatter, just body", encoding="utf-8")
    name, desc, body = ag.parse_skill_md(d / "SKILL.md")
    assert name == "my-skill"
    assert "just body" in body


def test_load_registers_skills():
    root = Path(tempfile.mkdtemp())
    for n in ("alpha", "beta-skill"):
        d = root / n
        d.mkdir()
        (d / "SKILL.md").write_text(
            f"---\nname: {n}\ndescription: the {n} procedure\n---\nstep 1\nstep 2",
            encoding="utf-8")
    reg = FakeRegistry()
    count = ag.load_agent_skills(reg, skills_dir=str(root))
    assert count == 2, count
    assert "beta_skill" in reg.skills            # slugified
    s = reg.skills["beta_skill"]
    assert s.always_on is False                  # long-tail / progressive
    assert s.category == "agent-skill"


def test_loaded_skill_returns_its_instructions():
    root = Path(tempfile.mkdtemp())
    d = root / "howto"
    d.mkdir()
    (d / "SKILL.md").write_text(
        "---\nname: howto\ndescription: x\n---\nINSTRUCTION BODY HERE",
        encoding="utf-8")
    reg = FakeRegistry()
    ag.load_agent_skills(reg, skills_dir=str(root))
    out = reg.skills["howto"].fn({}, ctx=None)
    assert "INSTRUCTION BODY HERE" in out


def test_create_agent_skill_roundtrip():
    root = Path(tempfile.mkdtemp())
    path = ag.create_agent_skill(
        "Release Notes", "summarise a release", "List the changes.",
        skills_dir=str(root))
    assert path.exists()
    name, desc, body = ag.parse_skill_md(path)
    assert name == "Release Notes"
    assert "List the changes." in body
    # and it loads back
    reg = FakeRegistry()
    n = ag.load_agent_skills(reg, skills_dir=str(root))
    assert n == 1
    assert "Release_Notes" in reg.skills


def _run_all():
    passed = failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
                passed += 1
            except Exception as e:
                import traceback
                print(f"FAIL {name}: {e}")
                traceback.print_exc()
                failed += 1
    print(f"\n{passed} passed, {failed} failed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
