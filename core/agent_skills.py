"""
agent_skills — Anthropic-style "Agent Skills": folder-based SKILL.md
instruction packets, loaded into the gateway registry.

An agent skill is a directory under ``AGENT_SKILLS_DIR`` with a SKILL.md:

    ---
    name: commit-message
    description: write a clean conventional-commit message from a diff
    ---
    <markdown instructions the model follows when this skill is invoked>

Unlike Zara's evolved skills (which are Python ``tools.py`` functions),
these are PROCEDURE / knowledge skills — the popular "Agent Skills"
format. Invoking one returns its instruction body for the orchestrator
to follow, so capabilities can be packaged as plain markdown and dropped
into a folder (no code). Progressive disclosure: only the one-line
description sits in the prompt via search_tools; the full instructions
load when the skill is called.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)


def _slug(name: str) -> str:
    """Registry-safe skill name: the Skill dataclass only allows
    [A-Za-z0-9_]. Hyphens/spaces → underscores."""
    s = re.sub(r"[^A-Za-z0-9_]+", "_", (name or "").strip()).strip("_")
    return s or "agent_skill"


def _parse_frontmatter(text: str) -> tuple[str | None, str | None, str]:
    """Return (name, description, body) from YAML-ish frontmatter."""
    m = re.match(r"^\s*---\s*\n(.*?)\n---\s*\n?(.*)$", text, re.DOTALL)
    if not m:
        return None, None, text.strip()
    fm, body = m.group(1), m.group(2)
    name = desc = None
    for line in fm.splitlines():
        if ":" not in line:
            continue
        k, _, v = line.partition(":")
        k, v = k.strip().lower(), v.strip().strip("'\"")
        if k == "name":
            name = v
        elif k == "description":
            desc = v
    return name, desc, body.strip()


def parse_skill_md(path: Path) -> tuple[str, str, str]:
    text = Path(path).read_text(encoding="utf-8")
    name, desc, body = _parse_frontmatter(text)
    name = name or Path(path).parent.name
    desc = desc or f"agent skill: {name}"
    return name, desc, body


def load_agent_skills(registry, skills_dir: str | None = None) -> int:
    """Scan ``skills_dir`` for ``*/SKILL.md`` and register each as a
    long-tail skill that returns its instruction body. Returns the count.
    Best-effort: a bad file is logged and skipped, never fatal."""
    from gateway.skill import Skill
    if skills_dir is None:
        from core.config import AGENT_SKILLS_DIR
        skills_dir = AGENT_SKILLS_DIR
    root = Path(skills_dir)
    if not root.exists():
        return 0
    count = 0
    for md in sorted(root.glob("*/SKILL.md")):
        try:
            name, desc, body = parse_skill_md(md)
        except Exception:
            logger.exception(f"agent_skills: failed to parse {md}")
            continue

        def make_fn(_body):
            def fn(args, *, ctx):
                # invoking the skill hands the model its instructions
                return _body
            return fn

        try:
            skill = Skill(
                name=_slug(name),
                description=(desc + " — agent skill: call to get the "
                            "step-by-step instructions, then follow them."),
                parameters={"properties": {}, "required": []},
                fn=make_fn(body),
                source=str(md),
                category="agent-skill",
                always_on=False,   # progressive disclosure via search_tools
                tags=["agent-skill", "skill-md", "procedure"],
            )
            registry.add(skill)
            count += 1
        except Exception:
            logger.exception(f"agent_skills: failed to register {name}")
    logger.info(f"agent_skills: loaded {count} SKILL.md skill(s) from {root}")
    return count


def create_agent_skill(name: str, description: str, body: str,
                       skills_dir: str | None = None) -> Path:
    """Author a new SKILL.md on disk (used by the create_agent_skill
    gateway skill so Zara can add procedures from chat)."""
    if skills_dir is None:
        from core.config import AGENT_SKILLS_DIR
        skills_dir = AGENT_SKILLS_DIR
    slug = _slug(name).lower()
    d = Path(skills_dir) / slug
    d.mkdir(parents=True, exist_ok=True)
    md = f"---\nname: {name}\ndescription: {description}\n---\n\n{body.strip()}\n"
    path = d / "SKILL.md"
    path.write_text(md, encoding="utf-8")
    logger.info(f"agent_skills: wrote {path}")
    return path
