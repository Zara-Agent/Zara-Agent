"""
registry — the SkillRegistry: list, get, search, describe, hot-reload.

This is the central catalog of what the agent can do.  The AgentLoop
reads from it to build the <tools> block.  The MutationLog uses it to
audit changes.  The Session references it to record what tools were
used per turn.

Hot-reload works like this:
  1. Agent calls edit_file(path, old, new) — a mutation tool
  2. Gateway writes the change via MutationLog (which validates first)
  3. Agent calls reload_skill(name) — this looks up the skill's source
     file, runs a syntax check, then `importlib.reload`s the module,
     and re-binds the function in the registry
  4. If anything fails, the MutationLog auto-rolls back

The registry does NOT scan the filesystem on every call — that would
be expensive.  Instead, the Gateway primes the registry at startup
and on every reload.
"""

from __future__ import annotations

import importlib
import json
import logging
import re
import traceback
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from .skill import Skill


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

class SkillRegistry:
    """A name -> Skill mapping with search and reload."""

    # Aliases for renamed skills - maps OLD name -> NEW name.
    # Loaded from settings at construction; lets the LLM use either
    # the new canonical name (e.g. "search_pages") or the legacy
    # name (e.g. "notion_search") without us breaking.
    _ALIASES: dict[str, str] = {
        # notion: legacy "notion_*" -> verb-based
        "notion_search":   "search_pages",
        "notion_read":     "read_page",
        "notion_create":   "draft_page",
        "notion_append":   "append_to_page",
        "notion_save":     "save_to_inbox",
        # git: legacy "github_*" -> verb-based
        "github_create_repo":   "create_repo",
        "github_publish_dir":   "publish_directory",
        "github_commit_push":   "commit_and_push",
        "github_clone":         "clone_repository",
        "github_list_repos":    "list_repositories",
        "github_open_pr":       "open_pull_request",
        "github_create_issue":  "open_issue",
    }

    def __init__(self):
        self._skills: dict[str, Skill] = {}

    # ---- CRUD ----

    def add(self, skill: Skill):
        if skill.name in self._skills:
            logger.info(f"registry: replacing existing skill {skill.name!r}")
            # If the old skill had us in its children, drop it
            old = self._skills[skill.name]
            if old.parent and old.parent in self._skills:
                p = self._skills[old.parent]
                if skill.name in p.children:
                    p.children.remove(skill.name)
        self._skills[skill.name] = skill
        # Maintain parent.children link in-memory
        if skill.parent and skill.parent in self._skills:
            parent_skill = self._skills[skill.parent]
            if skill.name not in parent_skill.children:
                parent_skill.children.append(skill.name)

    def remove(self, name: str) -> bool:
        skill = self._skills.pop(name, None)
        if skill is None:
            return False
        # If we had a parent, drop us from its children list
        if skill.parent and skill.parent in self._skills:
            parent_skill = self._skills[skill.parent]
            if name in parent_skill.children:
                parent_skill.children.remove(name)
        # If we had children, clear their parent pointer
        for child_name in list(skill.children):
            if child_name in self._skills:
                self._skills[child_name].parent = None
        return True

    def get(self, name: str) -> Optional[Skill]:
        # Resolve legacy aliases transparently: if the caller asks for
        # an old name we still know (e.g. "notion_search") and it isn't
        # registered, look up the canonical new name (e.g.
        # "search_pages") instead. This lets the LLM, logs, and any
        # saved tool_calls use either name without us breaking.
        skill = self._skills.get(name)
        if skill is not None:
            return skill
        canonical = self._ALIASES.get(name)
        if canonical is not None:
            return self._skills.get(canonical)
        return None

    def has(self, name: str) -> bool:
        return name in self._skills

    def all(self) -> list[Skill]:
        return list(self._skills.values())

    def __iter__(self):
        return iter(self._skills.values())

    def __len__(self):
        return len(self._skills)

    def __contains__(self, name: str) -> bool:
        return name in self._skills

    # ---- selection ----

    def always_on(self) -> list[Skill]:
        return [s for s in self._skills.values() if s.always_on]

    def long_tail(self) -> list[Skill]:
        return [s for s in self._skills.values() if not s.always_on]

    def with_category(self, cat: str) -> list[Skill]:
        return [s for s in self._skills.values() if s.category == cat]

    def with_tag(self, tag: str) -> list[Skill]:
        return [s for s in self._skills.values() if tag in s.tags]

    # ---- genealogy ----

    def evolved_from(self, name: str) -> Optional[str]:
        """The direct parent of `name`, or None."""
        s = self.get(name)
        return s.parent if s else None

    def children_of(self, name: str) -> list[str]:
        """Direct children (skills that have `name` as parent)."""
        s = self.get(name)
        return list(s.children) if s else []

    def lineage(self, name: str) -> dict[str, list]:
        """For a given skill name, return its ancestry chain and direct
        descendants.

        Shape:
            {
              "ancestors":  [name, ...],   # parent -> grandparent -> ...
              "descendants": [name, ...],  # children (one level) — not recursive
              "self":       name or None,
            }

        Walks the parent chain in-memory (no log scan needed — the
        registry already has parent/children on each Skill).  Cycles
        are broken at the start node, so a skill never appears in
        its own ancestors.
        """
        if name not in self._skills:
            return {"ancestors": [], "descendants": [], "self": None}
        ancestors: list[str] = []
        seen = {name}
        current = self._skills[name].parent
        while current and current not in seen:
            ancestors.append(current)
            seen.add(current)
            parent_skill = self._skills.get(current)
            if parent_skill is None:
                break
            current = parent_skill.parent
        return {
            "ancestors": ancestors,
            "descendants": list(self._skills[name].children),
            "self": name,
        }

    def evolutions(self) -> list[Skill]:
        """Every skill that has a parent set.  Sorted oldest-first by
        `evolved_at` (None sorts last).  Used to render a "skill tree"
        for the model and the /mutations command."""
        out = [s for s in self._skills.values() if s.parent]
        out.sort(key=lambda s: (s.evolved_at or float("inf"), s.name))
        return out

    def search(self, query: str, *, limit: int = 10) -> list[Skill]:
        """Token-substring match across name, description, tags, category.
        Returns ranked list (most relevant first)."""
        q = query.lower().strip()
        if not q:
            return list(self._skills.values())[:limit]
        tokens = re.findall(r"\w+", q)
        scored: list[tuple[int, Skill]] = []
        for s in self._skills.values():
            hay = " ".join([s.name, s.description, s.category, *s.tags]).lower()
            score = 0
            for tok in tokens:
                if tok in s.name.lower():
                    score += 5
                if tok in s.description.lower():
                    score += 3
                if tok in s.category.lower():
                    score += 2
                if any(tok in t.lower() for t in s.tags):
                    score += 2
            if score > 0:
                scored.append((score, s))
        scored.sort(key=lambda p: (-p[0], p[1].name))
        return [s for _, s in scored[:limit]]

    def describe(self, name: str) -> Optional[dict[str, Any]]:
        """Return a structured description of a skill for the model."""
        s = self.get(name)
        if s is None:
            return None
        params = s.parameters or {}
        required = params.get("required", s.required)
        return {
            "name": s.name,
            "description": s.description,
            "category": s.category,
            "tags": list(s.tags),
            "version": s.version,
            "source": s.source,
            "always_on": s.always_on,
            "parameters": params,
            "required": required,
        }

    # ---- bulk operations for building the system prompt ----

    def specs_for_always_on(self) -> list[dict[str, Any]]:
        return [s.spec() for s in self.always_on()]

    #: Skills Zara keeps while she is CHATTING rather than working. The test
    #: for membership is "would a casual message plausibly need this without
    #: it being a work request?" — so anime/manga/book/shop lookups stay in
    #: (asking for an anime rec is conversation, and demoting it would cost a
    #: search_tools round on a common casual ask), while file editing, resume
    #: building, n8n authoring and task queues drop out until a work-shaped
    #: turn flips the session to task mode.
    #:
    #: search_tools and run_agent are non-negotiable members: together they
    #: are the escape hatch, so nothing is ever truly unreachable from chat —
    #: worst case it costs one extra round to find the tool.
    CHAT_MODE_SKILLS: frozenset[str] = frozenset({
        # escape hatches — never remove these two
        "search_tools", "run_agent",
        # mode + expression
        "set_mode", "set_voice_mode", "send_sticker", "speak",
        # memory, as it comes up mid-conversation
        "recall_facts", "recall_markdown", "save_fact", "read_memory_file",
        "memory_never_remember", "read_intentions", "add_intention",
        # reminders — the most common casual ask there is
        "schedule_reminder", "list_reminders", "cancel_reminder",
        # light lookups
        "reach_search", "reach_read", "share_file", "list_skills",
        # casual content
        "anime_recommend", "anime_popular", "manga_search", "manga_chapters",
        # 2026-11-07: "send the manga" is a chat-mode ask; without these she had no way to send one
        "manga_download", "factory_manga_videos",
        "book_lookup", "shop_search",
    })

    def chat_mode_skills(self) -> list[Skill]:
        """Always-on skills that survive into chat mode (see CHAT_MODE_SKILLS)."""
        return [s for s in self.always_on() if s.name in self.CHAT_MODE_SKILLS]

    def specs_for_chat_mode(self) -> list[dict[str, Any]]:
        return [s.spec() for s in self.chat_mode_skills()]

    def specs_for_mode(self, mode: str) -> list[dict[str, Any]]:
        """Tool specs for a conversation mode. Unknown modes get the full
        always-on set — failing toward MORE capability, never less."""
        if mode == "chat":
            specs = self.specs_for_chat_mode()
            if specs:
                return specs
            # A registry with no chat-core members would silently strip every
            # tool; fall back rather than leave her unable to act.
            logger.warning("chat mode matched no skills — using full always-on set")
        return self.specs_for_always_on()

    def summary(self) -> str:
        """One-line-per-skill summary for the model (used by search_tools)."""
        lines = []
        for s in self._skills.values():
            mark = "*" if s.always_on else " "
            lines.append(f"{mark} {s.name} ({s.category}): {s.description}")
        return "\n".join(sorted(lines))

    # ---- hot-reload ----

    def reload_skill(self, name: str) -> tuple[bool, str]:
        """Reload a skill from its source file.  Returns (ok, message).

        The source file must be a Python file with a function matching
        the skill's name.  We do a syntax check first; on failure we
        return the error without touching the live skill.
        """
        skill = self.get(name)
        if skill is None:
            return False, f"no such skill: {name!r}"
        if not skill.source:
            return False, f"skill {name!r} has no source file (not hot-reloadable)"
        path = Path(skill.source)
        if not path.exists():
            return False, f"source file missing: {path}"

        # Syntax check (read + ast.parse, doesn't execute)
        try:
            src = path.read_text(encoding="utf-8")
            compile(src, str(path), "exec")
        except SyntaxError as e:
            return False, f"syntax error in {path}: {e}"

        # Invalidate any .pyc cache for this file.  importlib.reload
        # sometimes trusts a cached pyc over re-reading the source —
        # safer to delete it and force a fresh compile.
        pyc = path.parent / "__pycache__" / f"{path.stem}.cpython-313.pyc"
        if pyc.exists():
            try:
                pyc.unlink()
            except OSError:
                pass

        # Find the module the source file belongs to
        mod_name = _module_name_for_path(path)
        if mod_name is None:
            return False, f"could not determine module name for {path}"
        try:
            mod = importlib.import_module(mod_name)
        except ImportError as e:
            return False, f"could not import {mod_name}: {e}"

        # Reload the module (this re-executes the file)
        try:
            mod = importlib.reload(mod)
        except Exception:
            return False, f"reload raised:\n{traceback.format_exc()}"

        # Find the new function (must match the skill name)
        new_fn = getattr(mod, name, None)
        if new_fn is None:
            return False, f"reloaded module {mod_name!r} has no function {name!r}"

        # Rebind
        old_fn = skill.fn
        skill.fn = new_fn
        skill.version += 1
        logger.info(f"reloaded {name} v{skill.version} from {path}")
        return True, f"reloaded {name} v{skill.version}"

    def hot_register_from_callable(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        fn: Callable,
        *,
        required: Iterable[str] = (),
        category: str = "general",
        source: Optional[str] = None,
        always_on: bool = False,
        tags: Iterable[str] = (),
    ) -> Skill:
        """Register a new skill at runtime.  Used by the self-evolution
        layer (Stage 2)."""
        skill = Skill(
            name=name,
            description=description,
            parameters=parameters,
            fn=fn,
            required=list(required),
            category=category,
            source=source,
            always_on=always_on,
            tags=list(tags),
        )
        self.add(skill)
        return skill


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _module_name_for_path(path: Path) -> Optional[str]:
    """Given a file path, return the importable module name.  Only works
    for files under the cwd or sys.path.  Returns None if can't figure out."""
    p = path.resolve()
    for base in [Path.cwd(), *map(Path, __import__("sys").path)]:
        try:
            rel = p.relative_to(base.resolve())
        except ValueError:
            continue
        parts = list(rel.parts)
        if parts[-1].endswith(".py"):
            parts[-1] = parts[-1][:-3]
        if parts[-1] == "__init__":
            parts.pop()
        return ".".join(parts) if parts else None
    return None
