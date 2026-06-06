"""
gateway — the top-level orchestrator.

Holds:
  - the LLM client (configured per model/temp)
  - the SkillRegistry
  - the active Sessions (one per chat_id)
  - the MutationLog
  - the AgentLoop

Public API:
  gw = Gateway.from_config()            # builds with sensible defaults
  await gw.handle_user_message(...)     # main entry: text in, text out
  await gw.start_cron(...)              # starts the cron package's runner
  await gw.shutdown()

The Gateway is the seam between the existing main.py / handlers.py and
the new architecture.  The existing live bot keeps running; once Stage 1d
refactors main.py, it just constructs a Gateway and hands incoming
Telegram messages to `handle_user_message`.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

from .registry import SkillRegistry
from .session import Session
from .skill import Skill, CallContext
from .mutation import MutationLog
from .agent_loop import (
    AgentLoop, LLMRequest, LLMResponse, LLMCallable,
    TurnResult,
)


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class GatewayConfig:
    model: str = "zara-local"
    temperature: float = 0.7
    num_ctx: int = 8192
    max_tool_rounds: int = 8
    owner: str = "Owner"
    # Either a static string (back-compat) or a callable(chat_id) -> str
    # that builds a per-chat persona. v1's build_system_prompt(chat_id)
    # is the canonical callable — passes chat_id in, gets the full
    # v1-style system prompt (mode overlay, sam/owner, tone tags,
    # DeepMind upgrade, ECC rules, German tutor) back.
    persona: str | Callable[[int], str] = ""
    data_dir: Path = field(default_factory=lambda: Path.home() / ".agent_data")
    ollama_url: str = "http://127.0.0.1:11434"

    def __post_init__(self):
        # Coerce str -> Path so callers can pass either
        if not isinstance(self.data_dir, Path):
            self.data_dir = Path(self.data_dir)


# ---------------------------------------------------------------------------
# Built-in LLM client (Ollama)
# ---------------------------------------------------------------------------

async def ollama_llm(url: str) -> LLMCallable:
    """Return an LLMCallable that POSTs to Ollama's /api/chat.

    Uses the chat endpoint (not /api/generate) so we can pass messages
    and tool calls natively.  Falls back to /api/generate if /api/chat
    is missing.

    The ``url`` may be either:
      - a base URL like ``http://localhost:11434``  → we append
        ``/api/chat``
      - a full chat URL like ``http://localhost:11434/api/chat``  → we
        use it as-is (this is what config.OLLAMA_URL gives us; the
        recall ranker also expects this shape)

    Imported lazily (requests/aiohttp) so tests that use the mock don't
    need them.
    """
    import aiohttp

    base = url.rstrip("/")
    if not base.endswith("/api/chat"):
        base = base + "/api/chat"
    chat_url = base

    async def call(req: LLMRequest) -> LLMResponse:
        payload = {
            "model": req.model,
            "messages": req.messages,
            "stream": False,
            "options": req.options,
        }
        async with aiohttp.ClientSession() as s:
            async with s.post(chat_url, json=payload, timeout=300) as r:
                r.raise_for_status()
                data = await r.json()
        msg = data.get("message", {})
        return LLMResponse(
            content=msg.get("content", ""),
            tool_calls_raw=msg.get("tool_calls", []) or [],
            model=req.model,
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
            duration_ms=data.get("total_duration", 0) // 1_000_000,
        )
    return call


# ---------------------------------------------------------------------------
# Built-in skills (the always-on self-analysis toolkit)
# ---------------------------------------------------------------------------

def _builtin_skills() -> list[Skill]:
    """The skills every agent gets, no config needed.  These are the
    'analyze your own code' toolkit."""
    skills: list[Skill] = []

    def list_skills_fn(args, *, ctx):
        cat = args.get("category")
        if cat:
            names = [s.name for s in ctx.gateway.registry.with_category(cat)]
        else:
            names = [s.name for s in ctx.gateway.registry.all()]
        return [ctx.gateway.registry.describe(n) for n in names]

    def search_tools_fn(args, *, ctx):
        q = args.get("query", "")
        hits = ctx.gateway.registry.search(q, limit=args.get("limit", 10))
        return [{
            "name": s.name, "description": s.description,
            "category": s.category, "tags": s.tags,
        } for s in hits]

    def describe_skill_fn(args, *, ctx):
        desc = ctx.gateway.registry.describe(args["name"])
        if desc is None:
            return f"[error] no such skill: {args['name']!r}"
        return desc

    def reload_skill_fn(args, *, ctx):
        ok, msg = ctx.gateway.registry.reload_skill(args["name"])
        return msg if ok else f"[error] {msg}"

    def read_file_fn(args, *, ctx):
        p = Path(args["path"]).expanduser()
        if not p.exists():
            return f"[error] no such file: {p}"
        if not p.is_file():
            return f"[error] not a file: {p}"
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            return f"[error] {e}"
        limit = args.get("limit", 5000)
        if len(text) > limit:
            return text[:limit] + f"\n\n... [truncated {len(text) - limit} chars, total {len(text):,}]"
        return text

    def list_dir_fn(args, *, ctx):
        from pathlib import Path as P
        p = P(args.get("path", ".")).expanduser()
        if not p.exists():
            return f"[error] no such directory: {p}"
        if not p.is_dir():
            return f"[error] not a directory: {p}"
        entries = []
        for child in sorted(p.iterdir()):
            kind = "d" if child.is_dir() else "f"
            size = child.stat().st_size if child.is_file() else 0
            entries.append(f"{kind} {size:>10} {child.name}")
        return "\n".join(entries) or "(empty)"

    def grep_fn(args, *, ctx):
        from pathlib import Path as P
        path = P(args["path"]).expanduser()
        if not path.exists():
            return f"[error] no such path: {path}"
        pat = args["pattern"]
        max_results = args.get("max_results", 50)
        results = []
        if path.is_file():
            files = [path]
        else:
            files = list(path.rglob("*"))
        for f in files:
            if not f.is_file():
                continue
            try:
                for i, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                    if pat in line:
                        results.append(f"{f}:{i}:{line.rstrip()}")
                        if len(results) >= max_results:
                            return "\n".join(results) + f"\n... [truncated at {max_results}]"
            except Exception:
                continue
        return "\n".join(results) or "(no matches)"

    def edit_file_fn(args, *, ctx):
        from pathlib import Path as P
        from .mutation import apply_text_change
        p = P(args["path"]).expanduser()
        ok, msg = apply_text_change(
            p, args["old"], args["new"],
            log=ctx.gateway.mutation_log,
            actor="agent",
            summary=args.get("summary", ""),
        )
        return msg if ok else f"[error] {msg}"

    def write_file_fn(args, *, ctx):
        from pathlib import Path as P
        from .mutation import apply_full_write
        p = P(args["path"]).expanduser()
        ok, msg = apply_full_write(
            p, args["content"],
            log=ctx.gateway.mutation_log,
            actor="agent",
            summary=args.get("summary", ""),
        )
        return msg if ok else f"[error] {msg}"

    def mutation_history_fn(args, *, ctx):
        return ctx.gateway.mutation_log.recent(args.get("limit", 20))

    def session_stats_fn(args, *, ctx):
        if ctx.session is None:
            return "[error] no active session"
        return ctx.session.stats()

    async def send_sticker_fn(args, *, ctx):
        """Send a Telegram sticker to the active chat.

        Reads the sticker document from ``agent._sticker_cache``
        (populated at boot by ``StickerCache.load()`` in main_v2.py)
        and sends it via ``agent.telethon_client.send_file``.  If
        the cache isn't loaded yet, or is empty, returns an error
        string rather than hallucinating a send.

        Previously the v2 path had no send_sticker skill at all, so
        the LLM got "unknown tool" back and hallucinated
        "(sticker sent!)" without sending anything.  This is the
        real send.
        """
        import importlib
        try:
            agent_mod = importlib.import_module("legacy.agent")
        except Exception as e:
            return f"[error] failed to import agent module: {e}"

        cache = getattr(agent_mod, "_sticker_cache", None)
        client = getattr(agent_mod, "telethon_client", None)
        if cache is None or client is None:
            return "[error] sticker cache or telethon client not initialized"
        if not getattr(cache, "loaded", False):
            return "[error] sticker cache not loaded yet — try again in a few seconds"
        category = args.get("category", "normal")
        doc = cache.get(category)
        if doc is None:
            return f"[error] no sticker available in category {category!r}"
        if ctx is None or ctx.chat_id is None:
            return "[error] no active chat_id in context"
        try:
            await client.send_file(ctx.chat_id, doc)
            return f"sticker sent (id={doc.id}, category={category!r})"
        except Exception as e:
            return f"[error] sticker send failed: {type(e).__name__}: {e}"

    async def run_agent_fn(args, *, ctx):
        """Run a registered sub-agent and return its output.

        Sub-agents are specialist workers (job_hunter, filesystem,
        etc.) registered in ``agents.subagent_base``.  If the agent
        produces files, they are sent to the current chat before the
        text result is returned.
        """
        import importlib
        agent_name = args.get("agent_name", "").strip()
        task = args.get("task", "").strip()
        if not agent_name:
            return "[error] agent_name is required"
        if not task:
            return "[error] task is required"
        try:
            sab = importlib.import_module("agents.subagent_base")
        except Exception as e:
            return f"[error] failed to import subagent_base: {e}"
        result = await sab.SubAgentRunner.run(agent_name, task, {}, ctx.chat_id)
        # Forward any files the sub-agent produced
        if result.files:
            try:
                agent_mod = importlib.import_module("legacy.agent")
                client = getattr(agent_mod, "telethon_client", None)
                if client and ctx.chat_id:
                    for fpath in result.files:
                        try:
                            await client.send_file(ctx.chat_id, fpath)
                        except Exception as fe:
                            logger.warning(f"run_agent: failed to send file {fpath}: {fe}")
            except Exception:
                pass
        status_prefix = f"[{result.status}] " if result.status != "success" else ""
        return f"{status_prefix}{result.output}" if result.output else f"{status_prefix}(no output)"

    def recall_facts_fn(args, *, ctx):
        """Recall facts the agent has stored about the user.
        Implementation reads from the existing memory store if attached."""
        mem = getattr(ctx.gateway, "memory", None)
        if mem is None:
            return []
        chat_id = ctx.chat_id
        try:
            facts = mem._conn.execute(
                "SELECT key, value, source, ts FROM facts WHERE chat_id=? ORDER BY ts DESC LIMIT ?",
                (chat_id, args.get("limit", 20)),
            ).fetchall()
            return [{"key": r[0], "value": r[1], "source": r[2], "ts": r[3]} for r in facts]
        except Exception as e:
            return f"[error] {e}"

    def save_fact_fn(args, *, ctx):
        mem = getattr(ctx.gateway, "memory", None)
        if mem is None:
            return "[error] no memory store attached"
        try:
            mem.upsert_fact(ctx.chat_id, args["key"], args["value"], args.get("source", "agent"))
            return f"saved fact: {args['key']!r}"
        except Exception as e:
            return f"[error] {e}"

    def recall_markdown_fn(args, *, ctx):
        """Long-tail, on-demand recall. Returns the same prompt-block
        format as the auto-injected recall (so a chat agent can pull
        extra context on demand), or ``(no matches)`` if nothing hits.

        Args:
            query: free-text query, e.g. "coffee shop meeting"
            limit: max entries to return (default 5, max 20)
        """
        store = getattr(ctx.gateway, "memory_store", None)
        if store is None:
            return "(memory store not attached to this gateway)"
        query = (args.get("query") or "").strip()
        if not query:
            return "(no query)"
        limit = int(args.get("limit", 5))
        limit = max(1, min(20, limit))
        from memory_layer.recall import recall_for_turn
        rr = recall_for_turn(
            store, query,
            ollama_url=ctx.gateway.config.ollama_url,
            final_limit=limit,
        )
        if not rr.entries:
            return "(no matches)"
        return rr.prompt_block.rstrip()


    def create_skill_fn(args, *, ctx):
        from gateway.skill_writer import SkillSpec, create_skill
        skills_dir = ctx.gateway.config.data_dir / "skills"
        spec = SkillSpec(
            name=args["name"],
            description=args.get("description", args["name"]),
            parameters=args.get("parameters", {"type": "object", "properties": {}}),
            tools_py=args["tools_py"],
            skill_md=args.get("skill_md", ""),
            required=args.get("required"),
            category=args.get("category", "evolved"),
            always_on=bool(args.get("always_on", False)),
            tags=args.get("tags", []),
        )
        ok, msg = create_skill(
            spec,
            skills_dir=skills_dir,
            mutation_log=ctx.gateway.mutation_log,
            registry=ctx.gateway.registry,
            actor="agent",
        )
        return msg if ok else f"[error] {msg}"

    def remove_skill_fn(args, *, ctx):
        from gateway.skill_writer import remove_skill
        skills_dir = ctx.gateway.config.data_dir / "skills"
        ok, msg = remove_skill(
            args["name"],
            skills_dir=skills_dir,
            mutation_log=ctx.gateway.mutation_log,
            registry=ctx.gateway.registry,
            actor="agent",
        )
        return msg if ok else f"[error] {msg}"

    def list_evolved_skills_fn(args, *, ctx):
        skills_dir = ctx.gateway.config.data_dir / "skills"
        if not skills_dir.exists():
            return "(no evolved skills yet)"
        out = []
        for d in sorted(skills_dir.iterdir()):
            if not d.is_dir():
                continue
            tools = d / "tools.py"
            md = d / "SKILL.md"
            if tools.exists() and md.exists():
                out.append(f"- {d.name} (tools.py: {tools.stat().st_size}B, SKILL.md: {md.stat().st_size}B)")
        return "\n".join(out) or "(no evolved skills yet)"

    def rollback_skill_fn(args, *, ctx):
        """Revert an evolved skill to its most recent backup.  Use this
        when a self-edit broke the skill and you want to go back to
        the last known-good version.  Hot-reloads the skill after
        rolling back so the live registry has the old version."""
        from .mutation import rollback_to_backup
        name = args["name"]
        skill = ctx.gateway.registry.get(name)
        if skill is None:
            return f"[error] no such skill: {name!r}"
        # Prefer the skill's `source` path; fall back to the skills-dir
        # layout (skills/<name>/tools.py).
        source = getattr(skill, "source", None)
        if not source:
            skills_dir = ctx.gateway.config.data_dir / "skills"
            source = str(skills_dir / name / "tools.py")
        source_path = Path(source)
        if not source_path.exists():
            return f"[error] source file missing: {source_path}"
        ok, msg = rollback_to_backup(
            source_path, ctx.gateway.mutation_log,
            actor="agent",
            summary=f"revert {name} via rollback_skill",
        )
        if not ok:
            return f"[error] rollback failed: {msg}"
        # Hot-reload the skill so the registry picks up the reverted
        # version.  If reload fails, the file is rolled back on disk
        # but the in-memory version is still the broken one — surface
        # that to the user so they know.
        reload_ok, reload_msg = ctx.gateway.registry.reload_skill(name)
        if not reload_ok:
            return (
                f"file rolled back to {source_path}, but hot-reload failed: "
                f"{reload_msg}.  Restart the agent to pick up the change."
            )
        return f"rolled back {name!r} and reloaded. {msg}"

    async def eval_skill_fn(args, *, ctx):
        """Run a skill in isolation with sample arguments and return its
        output.  Use this to test a skill's behavior before deciding to
        keep it, promote it, or roll it back.

        Common flow: after creating/updating a skill, call eval_skill
        with a few sample calls; if the output looks broken, call
        rollback_skill to revert to the previous version.
        """
        import json as _json
        name = args["name"]
        skill = ctx.gateway.registry.get(name)
        if skill is None:
            return f"[error] no such skill: {name!r}"
        # `call_args` is the JSON-encoded arguments to pass to the
        # skill's callable.  Parse loosely — if the model passes a
        # string that doesn't look like JSON, treat it as a single
        # string arg under the conventional key 'input'.
        raw = args.get("call_args", "")
        if isinstance(raw, dict):
            call_args = raw
        elif isinstance(raw, str):
            s = raw.strip()
            if not s:
                call_args = {}
            elif s.startswith("{") and s.endswith("}"):
                try:
                    call_args = _json.loads(s)
                except Exception as e:
                    return f"[error] call_args is not valid JSON: {e}"
            else:
                call_args = {"input": raw}
        else:
            call_args = {}
        try:
            out = await skill.call(call_args, ctx)
        except Exception as e:
            return f"[error] skill raised: {type(e).__name__}: {e}"
        # Coerce to a printable form
        if isinstance(out, (dict, list)):
            try:
                return _json.dumps(out, ensure_ascii=False, indent=2)
            except Exception:
                return repr(out)
        return str(out)

    def read_memory_file_fn(args, *, ctx):
        bs = getattr(ctx.gateway, "bootstrap_store", None)
        if bs is None:
            return "[error] bootstrap store not attached"
        name = args.get("file_name", "").strip()
        if not name:
            return "[error] file_name required"
        try:
            return bs.read_file(name)
        except ValueError as e:
            return f"[error] {e}"
        except Exception as e:
            return f"[error] failed to read {name}: {e}"

    def update_memory_file_fn(args, *, ctx):
        bs = getattr(ctx.gateway, "bootstrap_store", None)
        if bs is None:
            return "[error] bootstrap store not attached"
        name = args.get("file_name", "").strip()
        operation = args.get("operation", "").strip()
        old_text = args.get("old_text", "")
        new_text = args.get("new_text", "")
        if not name or not operation:
            return "[error] file_name and operation required"
        try:
            ok = bs.update_file(name, operation, old_text, new_text)
            return f"updated {name} ({operation})" if ok else f"[blocked] PII guard blocked update to {name}"
        except ValueError as e:
            return f"[error] {e}"
        except Exception as e:
            return f"[error] failed to update {name}: {e}"

    skills.extend([
        Skill("list_skills", "List all skills the agent currently has. Optionally filter by category.",
              {"properties": {"category": {"type": "string"}}, "required": []},
              list_skills_fn, category="meta", tags=["skills", "introspect"]),
        Skill("search_tools", "Search the long-tail tool catalog by free-text query. Use this when the always-on tools don't cover your need.",
              {"properties": {"query": {"type": "string"}, "limit": {"type": "integer", "default": 10}}, "required": ["query"]},
              search_tools_fn, category="meta", always_on=True, tags=["skills", "search"]),
        Skill("describe_skill", "Return the full schema (name, description, parameters, required fields) for a named skill.",
              {"properties": {"name": {"type": "string"}}, "required": ["name"]},
              describe_skill_fn, category="meta", tags=["skills", "schema"]),
        Skill("reload_skill", "Hot-reload a skill from its source file. Use after editing the source with edit_file.",
              {"properties": {"name": {"type": "string"}}, "required": ["name"]},
              reload_skill_fn, category="meta", tags=["skills", "self-modify"]),
        Skill("read_file", "Read a file's content. Path is relative to cwd or absolute. Limit truncates long files.",
              {"properties": {"path": {"type": "string"}, "limit": {"type": "integer", "default": 5000}}, "required": ["path"]},
              read_file_fn, category="code", always_on=True, tags=["introspect", "read"]),
        Skill("list_directory", "List the contents of a directory with kind and size.",
              {"properties": {"path": {"type": "string", "default": "."}}, "required": []},
              list_dir_fn, category="code", always_on=True, tags=["introspect", "list"]),
        Skill("grep", "Substring search across one file or recursively across a directory.",
              {"properties": {"path": {"type": "string"}, "pattern": {"type": "string"}, "max_results": {"type": "integer", "default": 50}}, "required": ["path", "pattern"]},
              grep_fn, category="code", always_on=True, tags=["introspect", "search"]),
        Skill("edit_file", "Replace exact text in a file. Validates Python syntax before/after, backs up, rolls back on failure. Every change is logged to the mutation audit.",
              {"properties": {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}, "summary": {"type": "string"}}, "required": ["path", "old", "new"]},
              edit_file_fn, category="code", always_on=True, tags=["self-modify", "write"]),
        Skill("write_file", "Overwrite a file with new content. Same safety net as edit_file (syntax check, backup, rollback, audit).",
              {"properties": {"path": {"type": "string"}, "content": {"type": "string"}, "summary": {"type": "string"}}, "required": ["path", "content"]},
              write_file_fn, category="code", tags=["self-modify", "write"]),
        Skill("mutation_history", "Show the recent self-modification audit log (most recent first).",
              {"properties": {"limit": {"type": "integer", "default": 20}}, "required": []},
              mutation_history_fn, category="meta", tags=["audit", "self-modify"]),
        Skill("session_stats", "Show statistics about the current conversation session.",
              {"properties": {}, "required": []},
              session_stats_fn, category="meta", tags=["debug", "session"]),
        Skill("recall_facts", "Recall facts the agent has previously stored about the current user.",
              {"properties": {"limit": {"type": "integer", "default": 20}}, "required": []},
              recall_facts_fn, category="memory", always_on=True, tags=["memory", "recall"]),
        Skill("save_fact", "Persist a fact about the current user. Key is normalized to lowercase, max 60 chars. Value max 300 chars.",
              {"properties": {"key": {"type": "string"}, "value": {"type": "string"}, "source": {"type": "string", "default": "agent"}}, "required": ["key", "value"]},
              save_fact_fn, category="memory", tags=["memory", "write"]),
        Skill("recall_markdown", "Long-tail, on-demand search of the long-form markdown memory. Returns a block of relevant past turns with date + preview + file:line citation. Use when you need extra context the auto-recall didn't surface.",
              {"properties": {"query": {"type": "string"}, "limit": {"type": "integer", "default": 5}}, "required": ["query"]},
              recall_markdown_fn, category="memory", tags=["memory", "recall", "long-tail"]),
        Skill("create_skill", "Create a new self-evolving skill. Writes tools.py + SKILL.md to the skills directory, syntax-checks, imports, and registers it on the gateway. Function name must match the skill name. The 'tools_py' arg is the full Python source for tools.py (must define one top-level async or sync function).",
              {"properties": {
                  "name": {"type": "string", "description": "snake_case skill name"},
                  "description": {"type": "string"},
                  "parameters": {"type": "object", "description": "JSON Schema dict for the function's parameters"},
                  "tools_py": {"type": "string", "description": "Python source for tools.py"},
                  "required": {"type": "array", "items": {"type": "string"}, "description": "override required list"},
                  "category": {"type": "string", "default": "evolved"},
                  "always_on": {"type": "boolean", "default": False},
                  "tags": {"type": "array", "items": {"type": "string"}},
              }, "required": ["name", "tools_py"]},
              create_skill_fn, category="meta", tags=["self-modify", "evolution", "write"]),
        Skill("remove_skill", "Remove an evolved skill (the ones in ~/.agent_data/skills/). The built-in skills can't be removed.",
              {"properties": {"name": {"type": "string"}}, "required": ["name"]},
              remove_skill_fn, category="meta", tags=["self-modify", "evolution", "delete"]),
        Skill("list_evolved_skills", "List all evolved skills in the skills directory.",
              {"properties": {}, "required": []},
              list_evolved_skills_fn, category="meta", tags=["self-modify", "evolution", "list"]),
        Skill("rollback_skill", "Revert an evolved skill to its most recent backup from the mutation log. Use after a self-edit broke the skill. The skill is hot-reloaded after rollback so the registry has the old version live. Built-in skills can't be rolled back.",
              {"properties": {"name": {"type": "string", "description": "name of the evolved skill to revert"}}, "required": ["name"]},
              rollback_skill_fn, category="meta", tags=["self-modify", "evolution", "rollback", "recovery"]),
        Skill("send_sticker", "Send a Telegram sticker to the current chat. If the sticker cache is empty, returns an error string — does not hallucinate a send. Use this when the user asks for a sticker, a reaction emoji feels too thin, or a playful response calls for one. By default picks from the 'normal' pack; pass category='flirty' to pick from the flirty pack if any are configured.",
              {"properties": {"category": {"type": "string", "default": "normal", "description": "which pack to draw from: 'normal' (default) or 'flirty'"}}, "required": []},
              send_sticker_fn, category="messaging", always_on=True, tags=["telegram", "sticker", "send"]),

        Skill("run_agent", "Run a registered sub-agent (specialist worker) with a task. Available agents can be discovered by the user with /agent. Common agents: job_hunter, filesystem, etc. Use this when the user asks to perform a complex task that has a dedicated agent (e.g. 'find me jobs', 'organize my files').",
              {"properties": {"agent_name": {"type": "string", "description": "snake_case agent name"}, "task": {"type": "string", "description": "the task description to pass to the agent"}}, "required": ["agent_name", "task"]},
              run_agent_fn, category="agents", always_on=True, tags=["subagent", "run", "delegate"]),

        Skill("eval_skill", "Run a skill in isolation with sample arguments and return its output. Use this to test a skill's behavior before deciding to keep, promote, or roll it back. The skill is invoked synchronously; async skills are awaited. Returns the skill's output as a string (or JSON if it returned a dict/list).",
              {"properties": {
                  "name": {"type": "string", "description": "name of the skill to test"},
                  "call_args": {"type": "string", "description": "JSON-encoded args dict to pass to the skill, OR a raw string (treated as {'input': <string>}). Example: {\"query\": \"hello\"}."},
              }, "required": ["name", "call_args"]},
              eval_skill_fn, category="meta", tags=["self-modify", "evolution", "eval", "test"]),

        Skill("read_memory_file", "Read one of the agent's structured bootstrap memory files. These files hold persistent context (identity, user profile, explicit facts, projects, tool conventions, cron jobs, life history, chat patterns) and are injected into every system prompt.",
              {"properties": {
                  "file_name": {"type": "string", "description": "One of: identity.md, user.md, explicit.md, projects.md, tools.md, cronjobs.md, history.md, chats.md"},
              }, "required": ["file_name"]},
              read_memory_file_fn, category="memory", tags=["memory", "read", "bootstrap"]),

        Skill("update_memory_file", "Update one of the agent's structured bootstrap memory files. The agent uses this to remember things across sessions. Operations: 'add' appends text, 'replace' swaps old_text for new_text, 'remove' deletes the paragraph containing old_text. All writes are PII-guarded.",
              {"properties": {
                  "file_name": {"type": "string", "description": "One of: identity.md, user.md, explicit.md, projects.md, tools.md, cronjobs.md, history.md, chats.md"},
                  "operation": {"type": "string", "enum": ["add", "replace", "remove"], "description": "add | replace | remove"},
                  "old_text": {"type": "string", "description": "For replace/remove: the substring to find"},
                  "new_text": {"type": "string", "description": "For add/replace: the text to insert"},
              }, "required": ["file_name", "operation"]},
              update_memory_file_fn, category="memory", tags=["memory", "write", "bootstrap"]),
    ])
    return skills


# ---------------------------------------------------------------------------
# Gateway
# ---------------------------------------------------------------------------

class Gateway:
    def __init__(
        self,
        config: GatewayConfig,
        llm: LLMCallable,
        *,
        memory: Any = None,
        memory_store: Any = None,
        bootstrap_store: Any = None,
        write_gates: Optional[dict[int, Any]] = None,
        recall_fn: Optional[Any] = None,
    ):
        """Construct a Gateway.

        Parameters
        ----------
        config, llm, memory
            Existing — see Stage 1c.
        memory_store
            Optional :class:`memory_layer.store.Store`. When set, the
            Gateway runs recall on every user turn (injects the top
            matches into the session's ``system_extras``) and writes
            user/assistant turns after the LLM (via the write gate).
        bootstrap_store
            Optional :class:`memory_layer.bootstrap.BootstrapStore`.
            When set, its snapshot is injected into every system prompt.
        write_gates
            Optional ``{chat_id: WriteGate}``. If supplied, the
            Gateway uses the gate to decide whether to write each
            turn. If not supplied and ``memory_store`` is set, a
            per-chat gate is created on demand and stored in this
            dict by the caller.
        recall_fn
            Optional ``callable(store, user_text) -> RecallResult``.
            Defaults to :func:`memory_layer.recall.recall_for_turn`.
        """
        self.config = config
        self.llm = llm
        self.registry = SkillRegistry()
        self.mutation_log = MutationLog(config.data_dir / "mutations.jsonl")
        self.memory = memory
        self.memory_store = memory_store
        self.write_gates: dict[int, Any] = write_gates if write_gates is not None else {}
        self._recall_fn = recall_fn
        if self._recall_fn is None and memory_store is not None:
            from memory_layer.recall import recall_for_turn as _default_recall
            self._recall_fn = _default_recall
        self.sessions: dict[int, Session] = {}
        self.loop = AgentLoop(
            self.registry, llm,
            model=config.model,
            temperature=config.temperature,
            num_ctx=config.num_ctx,
            max_tool_rounds=config.max_tool_rounds,
            owner=config.owner,
            persona=config.persona,
            bootstrap_store=bootstrap_store,
        )
        # Register built-in skills
        for s in _builtin_skills():
            self.registry.add(s)
        logger.info(f"gateway initialized: {len(self.registry)} skills, model={config.model}")

    # ---- factories ----

    @classmethod
    def from_config(cls, config: Optional[GatewayConfig] = None) -> "Gateway":
        """Build with sensible defaults.  Pulls OLLAMA_URL from env if present."""
        cfg = config or GatewayConfig()
        try:
            import os
            if os.environ.get("OLLAMA_URL"):
                cfg.ollama_url = os.environ["OLLAMA_URL"].rstrip("/")
        except Exception:
            pass
        llm = asyncio.get_event_loop().run_until_complete(ollama_llm(cfg.ollama_url))
        return cls(cfg, llm)

    # ---- session management ----

    def session_for(self, chat_id: int) -> Session:
        s = self.sessions.get(chat_id)
        if s is None:
            s = Session(chat_id)
            self.sessions[chat_id] = s
        return s

    # ---- public entry points ----

    async def handle_user_message(self, chat_id: int, text: str) -> TurnResult:
        """Main entry: a user said something.  Return the agent's reply
        and metadata.

        Side effects when ``memory_store`` is set:

        - Before the LLM: run recall on ``text`` and inject the
          prompt block into ``session.system_extras["memory_recall"]``.
          Bounded by the recall timeout. Failures are swallowed.
        - Before the LLM: if there's a pending PII write for this
          chat, ``write_gates[chat_id].resolve(text)`` may consume
          the user's reply (y/n) and write the held turn.
        - After the LLM: ``write_gates[chat_id].offer(text, reply)``
          writes the turn (or holds it for approval). The PII
          approval message is NOT shown to the user here — the
          caller (main_v2's handler) is expected to surface it via
          ``session.system_extras["memory_pending_pii"]`` which the
          caller can check after ``handle_user_message`` returns.
        """
        session = self.session_for(chat_id)
        ctx = CallContext(gateway=self, session=session, chat_id=chat_id)

        # ---- write_gate: resolve any previous pending PII turn ----
        if self.memory_store is not None and chat_id in self.write_gates:
            try:
                self.write_gates[chat_id].resolve(text)
            except Exception as e:
                logger.exception(f"write_gate.resolve failed for {chat_id}: {e}")

        # ---- recall (inject into session.system_extras) ----
        if self.memory_store is not None and self._recall_fn is not None:
            try:
                rr = self._recall_fn(
                    self.memory_store, text,
                    ollama_url=self.config.ollama_url,
                )
                if rr.prompt_block:
                    session.set_extra("memory_recall", rr.prompt_block)
            except Exception as e:
                logger.exception(f"recall failed for {chat_id}: {e}")

        result = await self.loop.run_turn(session, text, ctx=ctx)

        # ---- write_gate: offer the new turn for write ----
        if self.memory_store is not None:
            try:
                if chat_id not in self.write_gates:
                    from memory_layer.write_gate import WriteGate
                    self.write_gates[chat_id] = WriteGate(
                        self.memory_store, chat_id,
                    )
                blocked, msg = self.write_gates[chat_id].offer(
                    text, result.assistant_text,
                )
                if blocked:
                    session.set_extra("memory_pending_pii", msg)
            except Exception as e:
                logger.exception(f"write_gate.offer failed for {chat_id}: {e}")

        logger.info(
            f"turn chat={chat_id} rounds={result.rounds} "
            f"tools={len(result.tool_calls)} dur={result.duration_ms}ms"
        )
        return result

    # ---- shutdown ----

    async def shutdown(self):
        # Drain sessions — anything in turn_facts should be persisted
        for s in self.sessions.values():
            for f in s.drain_facts():
                if self.memory is not None:
                    try:
                        self.memory.upsert_fact(
                            s.chat_id, f["key"], f["value"], f.get("source", "turn"),
                        )
                    except Exception:
                        logger.exception("failed to persist turn fact")
        self.sessions.clear()
        logger.info("gateway shut down")
