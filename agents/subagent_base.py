from pathlib import Path
import logging
import os
import re
import requests
import asyncio
import tempfile
import time as _time
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

FABLE_PRINCIPLES = (
    "\n\nOPERATING PRINCIPLES (non-negotiable):\n"
    "1. Lead with the outcome - your first sentence says what you did or found; detail after.\n"
    "2. Evidence before claims - never say done/fixed/works unless a tool result proved it; report failures with the real error, unsoftened.\n"
    "3. Root cause before fixes - investigate what is actually wrong before changing anything; no guess-patches.\n"
    "4. Verify after acting - check your work end-to-end before you report it.\n"
    "5. Own mistakes instantly - plainly, without defensiveness, and fix course.\n"
    "6. Say \'I could not verify this\' or \'I don\'t know\' when true - an honest limit beats a confident guess.\n"
    "7. Zero filler - no hype, no cheerleading, no \'I\'m on it!\'; calm, specific, complete.\n"
    "8. Finish the task - do not stop at a plan or a promise; do the work, then report what actually happened.\n"
    "9. NEVER invent a specific. Numbers, percentages, metrics, tech/tool/library names, versions, dates, "
    "company names, file paths, URLs: if it was not given to you in this task, said in the conversation, or "
    "returned by a tool, you do not have it and you may not write it. Do not add plausible detail to make "
    "output look more complete or more impressive. State what you actually have, then name the gap - "
    "'I need the real figure for X'. An invented specific is the WORST thing you can produce, because it "
    "is indistinguishable from a verified one and Owner will act on it."
    "\n\nGROUND TRUTH RULE (hard rule): never answer a question about the real "
    "world from memory or from earlier in the conversation. Anything about "
    "files, directories, code contents, command output, running services, "
    "counts, or numbers MUST come from a fresh tool call made in THIS turn, "
    "using the tools listed as available to YOU (they differ per agent - "
    "never call a tool that is not in your list). Believing you already "
    "know the answer is NOT "
    "evidence - call the tool. If you cannot call the tool, say plainly that "
    "you do not know. A confident wrong answer is far worse than admitting "
    "the tool did not run. This applies just as much when you are CONFIRMING "
    "or DENYING something Owner asserted: check first, then answer - "
    "disagreeing with a wrong number by inventing a different wrong number "
    "is still a fabrication.")

TEAMWORK_RULES = (
    "\n\nTEAMWORK (delegate tool): you work in a specialist team - coder/Rhea "
    "(writes+runs code), reasoner/Sia (hard analysis and planning), "
    "researcher/Zoya (deep web research), recruiter/Myra (resumes/hiring), "
    "ml_intern/Nova (ML papers and training scripts). If ONE PART of your task "
    "is outside your specialty, call the delegate tool (agent_name, task) with "
    "a precise, self-contained subtask - the teammate\'s result comes back to "
    "YOU as the tool result. Integrate it into your final answer and credit "
    "them. Rules: delegate a PART, never your whole task; never delegate to "
    "yourself; at most 2 delegations per task; if a delegation fails, do your "
    "best with your own tools and say so honestly.")

# Agent-to-agent delegation guards. contextvars propagate through the async
# call chain, so a nested SubAgentRunner.run sees the caller\'s depth.
import re as _re_brief
import contextvars as _contextvars
_DELEGATION_DEPTH = _contextvars.ContextVar("zara_delegation_depth", default=0)
_ACTIVE_AGENT = _contextvars.ContextVar("zara_active_agent", default="")


def current_agent() -> str:
    """Canonical name of the agent whose run is active in this context
    (empty string when the caller is Zara / a cron job)."""
    return _ACTIVE_AGENT.get()


# Global registry of sub-agents
_AGENT_REGISTRY: Dict[str, 'BaseSubAgent'] = {}

# Injectable Telethon client to send files/messages directly to Telegram
telethon_client = None

class SubAgentResult:
    # Text that is self-evidently the harness reporting its own failure.
    # Kept tight on purpose: a report that merely CONTAINS "failed" (a build
    # log, a research summary) must not be downgraded.
    _SELF_FAILURE = re.compile(
        r"^\s*(❌|\[error\]|the tool calls? failed|tool calls? failed|"
        r"i (was )?(could ?n[o']?t|couldn't|unable to) (run|call|use) )",
        re.I)

    def __init__(self, output: str, status: str = "success", files: Optional[List[str]] = None,
                 tool_calls: Optional[int] = None, rounds: int = 0,
                 branch: Optional[str] = None):
        self.output = output
        # status defaults to "success", so a run whose own output says it
        # failed used to be reported as a success — you had to check the
        # filesystem to find out which half was true. If the caller did not
        # set status explicitly and the output announces a harness failure,
        # believe the output.
        if status == "success" and self._SELF_FAILURE.match(output or ""):
            logger.warning(
                "subagent result claimed success but output reports failure "
                "— downgrading status to 'error': %r", (output or "")[:160])
            status = "error"
        self.status = status
        self.files = files or []
        # How much work the run actually did. Needed because a run can come
        # back confident and non-empty while having done nothing: when a cloud
        # model 500s, the gateway degrades to the local 0.6b model with tool
        # definitions dropped on purpose, and that model answers a "what
        # happened in the last 12 hours" question straight from training data.
        # Callers that asked for research can check tool_calls to tell a real
        # briefing from a fabricated one.
        #
        # None means "this agent does not report tool usage" and is NOT the
        # same as 0. Most agents (researcher among them) never set it, and an
        # earlier version of this defaulted to 0 -- which read as "did no work"
        # and would have silently blocked every one of Zoya's briefings for
        # good. Absence of evidence is not evidence of absence: only an
        # explicit 0 is a signal.
        self.tool_calls = tool_calls
        self.rounds = rounds
        # Git branch a worktree-isolated agent left its work on, or None.
        #
        # This exists so a caller can VERIFY the work instead of reading the
        # agent's account of it. The coder runs in a throwaway worktree that
        # is dropped when the run ends, so the only durable evidence is the
        # branch -- `git show <branch>:<path>` is ground truth, and the main
        # working tree is not: it never sees the edit at all.
        #
        # It was previously appended to the output text, and only when files
        # changed. That is precisely backwards: the case where you most need
        # to check what happened is the case where nothing appears to have
        # happened, and there the branch was absent.
        self.branch = branch

class BaseSubAgent:
    name: str = ""
    description: str = ""
    system_prompt: str = ""
    # Per-agent model override. None → fall back to the central MODEL.
    # The coding agent sets this to CODING_MODEL so it runs a different,
    # coding-specialized model than the main Zara agent.
    model: Optional[str] = None

    async def run_task(
        self, task: str, context: Optional[Dict] = None, chat_id: Optional[int] = None
    ) -> SubAgentResult:
        raise NotImplementedError("Sub-agents must implement run_task")

    async def _llm_async(self, prompt_or_messages, temperature: float = 0.7, ctx: int = 16384) -> str:
        """
        Queries the LLM using configuration variables.  Uses this agent's
        ``model`` override when set, otherwise the central MODEL.
        """
        from core.config import OLLAMA_URL, MODEL
        _model = self.model or MODEL

        # Prepare messages
        if isinstance(prompt_or_messages, str):
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt_or_messages}
            ]
        else:
            messages = prompt_or_messages

        payload = {
            "model": _model,
            "messages": messages,
            "think": False,   # see gateway.ollama_llm — thinking models
            "stream": False,          # without this Ollama streams NDJSON and
                                       # r.json() dies with "Extra data" — the
                                       # bug that silently broke researcher &
                                       # other _llm_async sub-agents.
            "temperature": temperature,
            "options": {"num_ctx": ctx}
        }
        
        try:
            # Run in executor to not block async thread
            loop = asyncio.get_event_loop()
            r = await loop.run_in_executor(
                None,
                lambda: requests.post(OLLAMA_URL, json=payload, timeout=90)
            )
            if r.status_code == 200:
                # Expect /api/chat layout
                data = r.json()
                if "message" in data:
                    return data["message"]["content"]
                elif "choices" in data:
                    return data["choices"][0]["message"]["content"]
                return data.get("response", "")
            else:
                logger.error(f"Ollama sub-agent query failed: {r.status_code}")
                return ""
        except Exception as e:
            logger.error(f"LLM query exception in sub-agent: {e}")
            return ""

    async def send_to_telegram(self, chat_id: int, message: str):
        """Sends a text message to Telegram using the active Telethon client."""
        if telethon_client:
            try:
                await telethon_client.send_message(chat_id, message)
            except Exception as e:
                logger.error(f"Failed to send sub-agent message to Telegram: {e}")
        else:
            logger.info(f"[Offline Telegram Send to {chat_id}] ({len(message)} chars)")

    async def send_file_to_telegram(self, chat_id: int, filepath: str, caption: Optional[str] = None):
        """Sends a file to Telegram using the active Telethon client."""
        if telethon_client:
            try:
                await telethon_client.send_file(chat_id, filepath, caption=caption)
            except Exception as e:
                logger.error(f"Failed to send sub-agent file to Telegram: {e}")
        else:
            logger.info(f"[Offline Telegram Send File to {chat_id}]: {filepath} (caption {len(caption or '')} chars)")

def register(sub_agent: BaseSubAgent):
    """Registers a sub-agent class instance."""
    _AGENT_REGISTRY[sub_agent.name.lower()] = sub_agent
    logger.info(f"Registered sub-agent: '{sub_agent.name}' - {sub_agent.description}")

def list_agents() -> List[Dict]:
    """Lists all registered sub-agents."""
    return [
        {"name": agent.name, "description": agent.description}
        for agent in _AGENT_REGISTRY.values()
    ]

# Owner's pet names for the agents (used constantly in chat). The
# orchestrator sometimes passes these straight through as agent_name —
# resolve them instead of erroring with "not found".
_AGENT_ALIASES = {
    "rhea": "coder",
    "sia": "reasoner",
    "myra": "recruiter",
    "zoya": "researcher",
    "nova": "ml_intern",
}


def pet_name(canonical: str) -> str:
    """Canonical agent name → Owner's pet name (coder→Rhea). Falls back to
    the canonical name capitalised when there's no pet alias."""
    rev = {v: k for k, v in _AGENT_ALIASES.items()}
    return rev.get(canonical, canonical).replace("_", " ").title()


# Short, friendly lead-ins so a delivered result reads like Zara handing
# it over — not a raw "✅ Rhea (coder) done (saved to …)" plumbing dump
# (Owner's call 2026-06-14: clean content, Zara frames it).
_AGENT_INTRO_TEMPLATES = {
    "coder": "Here's what {pet} put together 👇",
    "reasoner": "{pet}'s take 👇",
    "researcher": "{pet}'s roundup 👇",
    "recruiter": "{pet}'s report 👇",
    "ml_intern": "{pet}'s ML brief 👇",
}


def format_agent_delivery(canonical: str, output: str,
                          status: str = "success") -> str:
    """Format a finished sub-agent's result for delivery to the user: a
    short Zara-voice intro line, then the agent's actual content — no
    raw envelope, no 'saved to agent_workspaces/…' noise. Errors get an
    honest one-liner instead of a fake-success dump."""
    pet = pet_name(canonical)
    body = (output or "").strip() or "(no output)"
    if status == "success":
        intro = _AGENT_INTRO_TEMPLATES.get(
            canonical, "{pet}'s done 👇").format(pet=pet)
        return f"{intro}\n\n{body}"
    return f"⚠️ {pet} hit a snag:\n\n{body}"


# A successful result longer than this many chars is delivered as a .md
# FILE attachment instead of chunked messages. Raised 1500 -> 4000 on
# 2026-08-12 (Owner's call) so most results — incl. research roundups —
# read inline in chat and the key answer isn't buried in a file you have
# to open; the file attachment is reserved for truly huge briefs
# (>4000 chars). All errors stay inline (honest one-liner, never a file).
_FILE_DELIVERY_THRESHOLD = 4000

_AGENT_REPORT_TITLES = {
    "coder": "{pet}'s Work",
    "reasoner": "{pet}'s Analysis",
    "researcher": "{pet}'s Research Roundup",
    "recruiter": "{pet}'s Report",
    "ml_intern": "{pet}'s ML Brief",
}


def _write_report_md(canonical: str, body: str) -> str:
    """Write a sub-agent's result to a titled .md file in a temp dir and
    return the path. Caller deletes it after sending."""
    pet = pet_name(canonical)
    title = _AGENT_REPORT_TITLES.get(canonical, "{pet}'s Report").format(pet=pet)
    stamp = _time.strftime("%Y-%m-%d %H:%M")
    content = f"# {title}\n\n_{stamp}_\n\n{body.strip()}\n"
    safe = "".join(c if c.isalnum() else "_" for c in title).strip("_")
    fname = f"{safe}_{_time.strftime('%Y%m%d_%H%M')}.md"
    path = os.path.join(tempfile.gettempdir(), fname)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return path


def _chunks(text: str, limit: int = 3900) -> List[str]:
    try:
        from gateway.gateway import _chunk_text
        return _chunk_text(text, limit)
    except Exception:
        return [text[i:i + limit] for i in range(0, len(text), limit)] or [text]


_SUMMARY_HEADERS = re.compile(
    r"^#{1,6}\s*(?:executive summary|summary|tl;?dr|overview|key "
    r"findings|brief|abstract)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_CITATION = re.compile(r"\[\d+\](?:\[\d+\])*")
_NEXT_HEADER = re.compile(r"^#{1,6}\s+\S", re.MULTILINE)


def _tldr(body: str, max_chars: int = 700) -> str:
    """Pull a short inline-readable summary out of a long sub-agent
    report. Prefers a named section (Executive Summary / Summary /
    TL;DR / Key Findings / Overview / Brief / Abstract); falls back to
    the first prose block after leading headers/metadata. Trimmed to a
    sentence boundary; citation markers like [2][3] are stripped (the
    sources live in the attached file, so they are noise inline).
    Empty string if nothing usable."""
    b = (body or "").strip()
    if not b:
        return ""
    m = _SUMMARY_HEADERS.search(b)
    if m:
        start = m.end()
        nxt = _NEXT_HEADER.search(b, start)
        seg = b[start: nxt.start() if nxt else len(b)].strip()
        if seg:
            b = seg
    else:
        kept: List[str] = []
        for ln in b.splitlines():
            s = ln.strip()
            if not s:
                if kept:
                    break
                continue
            if s.startswith("#"):
                continue
            low = s.lower()
            if s.startswith("**") and (":**" in s or s.endswith("**")) \
                    and ("date" in low or "researcher" in low
                         or "author" in low):
                continue
            kept.append(ln)
        if kept:
            b = "\n".join(kept)
    b = _CITATION.sub("", b)
    b = re.sub(r"\s+([.,;:!?])", r"\1", b)  # tidy space left by citation removal
    b = " ".join(b.split())
    if len(b) <= max_chars:
        return b.strip()
    cut = b.rfind(". ", 0, max_chars)
    if cut >= max_chars // 2:
        return b[:cut + 1].rstrip() + "\u2026"   # keep closing period
    cut = b.rfind(" ", 0, max_chars)
    if cut > 0:
        return b[:cut].rstrip(" ,;:") + "\u2026"
    return b[:max_chars].rstrip() + "\u2026"


_LAST_BRIEF = Path.home() / ".agent_data" / "last_ml_brief.txt"
_NOTHING_NEW_RE = re.compile(r"\b(no new|nothing new|no fresh|no notable|no significant new|koi naya nahi)\b", re.I)


def _brief_is_stale(body: str) -> bool:
    """True when Nova's brief has nothing new: it says so, or it repeats the last one."""
    import difflib
    head = body[:600]
    if _NOTHING_NEW_RE.search(head) and len(body) < 1500:
        return True
    try:
        last = _LAST_BRIEF.read_text(encoding="utf-8")
    except OSError:
        return False
    norm = lambda x: re.sub(r"[\W_]+", " ", x).lower().strip()[:4000]
    return difflib.SequenceMatcher(None, norm(last), norm(body)).ratio() >= 0.85


def is_same_report(path, output: str) -> bool:
    """True when an agent's .md file is its text reply wrapped in a header/sources."""
    try:
        if not str(path).endswith(".md") or not (output or "").strip():
            return False
        n = lambda x: re.sub(r"[\W_]+", " ", x).strip().lower()
        f, o = n(Path(path).read_text(encoding="utf-8", errors="ignore")), n(output)
        return f == o or (len(o) > 200 and (o[:300] in f or f[:300] in o))
    except Exception:
        return False


async def deliver_agent_result(client, chat_id: int, canonical: str,
                               output: str, status: str = "success",
                               attach: bool = True) -> None:
    """Deliver a finished sub-agent's text result to Telegram.

    Short and mid-length results (<=4000 chars) and any error go as normal
    inline messages so the key answer is readable in chat without opening
    a file. Only a very long successful result (>4000 chars) is written to
    a titled .md file and sent as a DOCUMENT with a short Zara-voice
    caption — so a huge news/research brief is a clean attachment, not an
    endless scroll. (File-type result attachments, e.g. a generated graph,
    are sent separately by the caller.)
    """
    if client is None or not chat_id:
        return
    chat_id = int(chat_id)
    body = (output or "").strip()
    # 2026-11-07: "partial" means a few tool calls failed (a blocked page), not
    # that the work failed. Nova's real brief with 2 unreadable sources arrived
    # as "hit a snag" with no .md. A substantial report is delivered as a report.
    if status == "partial" and len(body) > 600 and \
            not body.lstrip().lower().startswith(("[error", "error")):
        status = "success"
    try:  # mirror every user-facing delivery to Discord #agent-reports
        from core.discord_ping import post as _discord_post
        _icon = "\u2705" if status == "success" else f"\u26a0\ufe0f {status}"
        asyncio.create_task(_discord_post(
            f"**{pet_name(canonical)}** ({canonical}) {_icon}\n{body[:1500]}"))
    except Exception:
        pass
    # 2026-11-06: Nova's ML brief and Zoya's research are reports Owner keeps,
    # so they always come with the .md, not only when longer than the threshold.
    # 2026-11-06 (Owner): Nova's ML brief ALWAYS comes as a .md -- unless there is
    # nothing new or it repeats the last brief, then one short line and no file.
    if status == "success" and canonical == "ml_intern" and body:
        if _brief_is_stale(body):
            try:
                await client.send_message(chat_id, "Nova: no new ML/AI findings since the last brief.")
            except Exception:
                logger.warning("deliver_agent_result: stale-brief note failed")
            return
        try:
            _LAST_BRIEF.parent.mkdir(parents=True, exist_ok=True)
            _LAST_BRIEF.write_text(body, encoding="utf-8")
        except OSError:
            pass
    _always_file = canonical == "ml_intern" or (canonical == "researcher" and len(body) > 600)
    if status == "success" and not attach and len(body) > 600:
        # The agent's own report .md was already sent (Zoya's research_*.md):
        # just the TL;DR here, no second copy.
        pet = pet_name(canonical)
        tldr = _tldr(body)
        intro = _AGENT_INTRO_TEMPLATES.get(canonical, "{pet}'s done 👇").format(pet=pet)
        for chunk in _chunks(f"{intro}\n\n{tldr}\n\n📄 Full report is the file above." if tldr
                             else f"{intro}\n\n📄 Full report is the file above."):
            try:
                await client.send_message(chat_id, chunk)
            except Exception:
                logger.warning("deliver_agent_result: TL;DR send failed")
        return
    if status == "success" and (len(body) > _FILE_DELIVERY_THRESHOLD or _always_file):
        pet = pet_name(canonical)
        # Inline TL;DR first so the key answer lands in chat (not
        # buried in the file), THEN the full report as a .md attachment
        # for detail + sources. Owner's call 2026-08-12: no result
        # should make him open a file just to see the answer.
        tldr = _tldr(body)
        intro = _AGENT_INTRO_TEMPLATES.get(
            canonical, "{pet}'s done 👇").format(pet=pet)
        inline = (f"{intro}\n\n{tldr}\n\n📄 Full report attached "
                  f"\u2014 tap for all the details + sources."
                  if tldr else f"{intro}\n\n📄 Full report attached.")
        for chunk in _chunks(inline):
            try:
                await client.send_message(chat_id, chunk)
            except Exception:
                logger.warning("deliver_agent_result: TL;DR send failed")
        path = _write_report_md(canonical, body)
        try:
            await client.send_file(chat_id, path, caption=f"📄 {pet}'s full report")
            return
        except Exception:
            logger.warning("deliver_agent_result: file send failed; "
                           "falling back to full inline", exc_info=True)
        finally:
            try:
                os.remove(path)
            except Exception:
                pass
    # short result, error, or file-send failure → inline (chunked)
    msg = format_agent_delivery(canonical, output, status)
    for chunk in _chunks(msg):
        try:
            await client.send_message(chat_id, chunk)
        except Exception:
            logger.warning("deliver_agent_result: message send failed")


# Fallback model ladders per agent — tried in order when the primary model
# returns an empty / errored result. Sourced from the verified-good models in
# core/config.py (kimi / glm-4.6 / minimax all tolerate the tool-call tags).
_FALLBACK_MODELS: Dict[str, List[str]] = {
    # glm-4.6 / minimax-m2 were RETIRED by ollama.com on 2026-06-16 (HTTP
    # 410) — ladders refreshed to models verified live on 2026-07-03.
    # 2026-07-29: kimi-k2.5 retires 2026-07-31 — dropped from every ladder.
    # qwen3-coder:480b-cloud retired 2026-07-24 (HTTP 410 nightly).
    # 2026-10-03: ladders refreshed against the models VERIFIED live on
    # Zara's NIM shim (probed: kimi-k3, kimi-k2.7-code, qwen3.5, glm-5.2,
    # gpt-oss:120b, kimi-k2.6, minimax-m2, gemma4:31b, nemotron-3-ultra-550b
    # and qwen3-coder:480b all returned real text; kimi-k2.5:cloud TIMED OUT
    # at 90s and qwen3-vl:235b-cloud returned 502 Bad Gateway). Every ladder
    # below previously opened on a model that is dead or slow on this shim.
    # Keep the newest stable of each family first.
    "coder": ["kimi-k2.7-code:cloud", "kimi-k3:cloud", "qwen3-coder:480b-cloud",
              "glm-5.2:cloud", "gpt-oss:120b-cloud"],
    "reasoner": ["kimi-k3:cloud", "gpt-oss:120b-cloud", "minimax-m2:cloud"],
    # 2026-07-24: kimi-k2.6:cloud returns a refusal ("I don't have real-time
    # access to news...") on ml_intern's news-brief payload — not a hard
    # empty, but useless.
    # 2026-08-23: moved OFF :cloud entirely. The whole ollama.com
    # account is weekly-capped, and this ladder is what sent Nova to
    # gpt-oss:120b-cloud at 22:10, which 502'd mid-run and triggered
    # the qwen3:0.6b degrade that shipped a 93-char stub as her
    # briefing. super-120b is the OTHER entitled NIM model (the
    # primary is nemotron-3-ultra-550b) -- verified tool-calling on
    # the shim the same day.
    # 2026-10-03: added ultra as the second rung -- it is entitled and
    # verified live, so a super-120b hiccup no longer falls straight to
    # the capped :cloud tier.
    "ml_intern": ["nvidia/nemotron-3-super-120b-a12b",
                  "nvidia/nemotron-3-ultra-550b-a55b"],
    # 2026-10-03: was kimi-k2.6:cloud alone. kimi-k2.5:cloud (the old
    # first rung) now times out at 90s on this shim, so it is gone.
    "recruiter": ["kimi-k2.6:cloud", "kimi-k3:cloud", "minimax-m2:cloud"],
    # 2026-07-30: researcher had NO ladder, so a single empty synthesis was
    # terminal and got archived as a successful (empty) report.
    "researcher": ["gpt-oss:120b-cloud", "kimi-k2.6:cloud", "kimi-k3:cloud"],
}


# 2026-11-06: the ollama.com account is out of weekly quota (402/429) and NIM
# retired nemotron-3-super (404), so every ladder above opened on dead models.
# Put the verified-live NIM model first for EVERY agent (incl. ones with no
# ladder), keep the rest as later chances, drop retired ids.
_LIVE_FIRST = ["nvidia/nemotron-3-ultra-550b-a55b", "nvidia/nemotron-3.5-super-vl-120b-a12b",
               "mistralai/mistral-large-4-1t-a52b"]
_RETIRED_MODELS = {"nvidia/nemotron-3-super-120b-a12b", "nvidia/nemotron-nano-12b-v2-vl", "minimax-m2:cloud",
                   "qwen3-coder:480b-cloud"}
for _k in list(_FALLBACK_MODELS):
    _FALLBACK_MODELS[_k] = _LIVE_FIRST + [m for m in _FALLBACK_MODELS[_k]
                                          if m not in _LIVE_FIRST and m not in _RETIRED_MODELS]


def _looks_empty(result) -> bool:
    """True if a sub-agent result is effectively empty/failed and worth a
    retry on a different model."""
    if result is None:
        return True
    if getattr(result, "status", "success") == "error":
        return True
    out = (getattr(result, "output", "") or "").strip()
    if len(out) < 3 or out.lower().startswith("[error]"):
        return True
    low = out.lower()
    return any(s in low for s in (
        "returned nothing and made no edits",
        "having trouble thinking",
        "produced no text",
        # deep_research's empty-synthesis marker. Without this the researcher
        # burned its one attempt and the empty run was recorded as a success.
        "research synthesis failed",
        "synthesis failed",
    )) or _leaked_tool_call(out)


def _leaked_tool_call(out: str) -> bool:
    """True if the reply IS a tool call the model emitted as prose.

    nemotron-3-ultra ended Nova's 2026-08-23 22:00 run by writing
        <tool_call>{"name": "web_fetch", "arguments": {...}}</tool_call>
    as its final assistant text after burning all 24 rounds. That is
    never a valid answer, so it is worth a retry on another model.

    Deliberately anchored to the START of the reply: an agent quoting
    tool-call syntax while explaining itself is legitimate, and must
    not be thrown away.
    """
    head = (out or "").strip()[:200].lower()
    return (head.startswith("<tool_call>")
            or head.startswith("<function_call>")
            or head.startswith('{"name":')
            or head.startswith('{"name" :'))


def save_result_to_memory(store, canonical, task, result):
    """Append a successful sub-agent result to Zara's recall memory (daily log +
    FTS index) so it's searchable later via recall, regardless of which surface
    invoked the agent. Reuses the caller's live Store (no second sqlite conn).
    Best-effort; never raises."""
    try:
        if store is None or result is None or getattr(result, "status", "") != "success":
            return
        body = (getattr(result, "output", "") or "").strip()
        if len(body) < 3:
            return
        import datetime as _dt
        # local, not utcnow() — see write_gate._now_iso (2026-07-29)
        ts_iso = _dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
        day = ts_iso[:10]
        pet = pet_name(canonical)
        content = (f"[{pet} ({canonical}) finished a delegated task]\n"
                   f"task: {task}\n\n{body}")
        from memory_layer.provenance import SourceClass
        # EXTERNAL_TOOL, not AGENT_AUTHORED: a sub-agent report is
        # external content wearing an agent's voice. Rhea/Zoya output
        # routinely embeds scraped pages, search results and API
        # responses verbatim, and this row is rehydrated into a later
        # prompt as though Zara had said it.
        store.append_turn(day, ts_iso, "assistant", content,
                          source_class=SourceClass.EXTERNAL_TOOL)
        logger.info(f"saved {canonical} result to memory ({len(body)} chars)")
    except Exception as e:
        logger.warning(f"could not save {canonical} result to memory: {e}")



# ---------------------------------------------------------------------------
# Delegation briefing (2026-07-29)
# ---------------------------------------------------------------------------
# Sub-agents used to receive only the task string Zara composed, so they had
# no idea why they were called or what Owner actually asked for -- hence the
# "I don't have context" / "I'll do this" replies. These helpers assemble the
# real recent conversation and hand it over with the task.

_REPLY_WRAPPER = _re_brief.compile(
    r"The user is replying to this earlier message:\s*(?:>\s*)?(?P<quoted>.*?)"
    r"Their new message is:\s*(?:>\s*)?(?P<msg>.*?)"
    r"(?:The earlier message shows only|\Z)",
    _re_brief.DOTALL | _re_brief.IGNORECASE,
)
_STICKER_WRAPPER = _re_brief.compile(
    r"\[\s*Owner sent a sticker\s*\(emoji:\s*(?P<emoji>[^)]*)\).*",
    _re_brief.DOTALL | _re_brief.IGNORECASE,
)
_OLD_REPLY_TAG = _re_brief.compile(r"^\s*\[Replying to:[^\]]*\]\s*", _re_brief.IGNORECASE)


def _clean_turn_text(text: str, limit: int = 220) -> str:
    """Recover what Owner actually said from a scaffolded stored turn.

    The gateway wraps user messages in instructions addressed to Zara before
    they reach the model, and the store records the wrapped form. Handing that
    to a sub-agent shows it Zara's directives as if Owner had typed them, so
    unwrap to the real message. Unknown shapes pass through untouched.
    """
    if not text:
        return ""
    text = _OLD_REPLY_TAG.sub("", text)

    m = _REPLY_WRAPPER.search(text)
    if m:
        msg = " ".join((m.group("msg") or "").split()).strip(" >")
        if msg:
            text = "(replying to an earlier message) " + msg

    m = _STICKER_WRAPPER.search(text)
    if m:
        text = "[sent a sticker %s]" % (m.group("emoji") or "").strip()

    text = " ".join(text.split())
    if len(text) > limit:
        text = text[:limit].rstrip() + "…"
    return text


def _delegation_context_enabled() -> bool:
    return os.environ.get("ZARA_SUBAGENT_CONTEXT", "1").strip().lower() not in (
        "0", "false", "no", "off")


def _recent_conversation(gateway, limit: int) -> str:
    """Last few real Owner<->Zara turns, oldest first, as plain text.

    Uses the same Store helper the gateway uses to rehydrate a Session after a
    restart, so the agent sees exactly the thread Zara is replying in. Returns
    "" on any failure -- this is enrichment, never a hard dependency.
    """
    store = getattr(gateway, "memory_store", None)
    if store is None:
        return ""
    try:
        # Fetch generously: the scaffolding wrappers are hundreds of chars
        # long, so a tight max_chars here truncates away the real message
        # before _clean_turn_text can recover it. Trim AFTER cleaning.
        pairs = store.recent_turn_pairs(max_days=3, limit=limit, max_chars=900)
        # Only the session still going: nothing from before a long silence
        # or a /reset, and nothing a stranger posted to the public game chat.
        if hasattr(store, "recent_turn_triples"):
            import time as _time
            from core.config import ALLOWED_CHAT_IDS
            from gateway.gateway import _load_session_modes, _session_gap_s
            from memory_layer.sessions import drop_untrusted, live_rows
            rows = store.recent_turn_triples(max_days=3, limit=limit, max_chars=900)
            owner = str(ALLOWED_CHAT_IDS[0]) if ALLOWED_CHAT_IDS else ""
            floor = float((_load_session_modes().get(owner) or {}).get("reset_at") or 0.0)
            rows = live_rows(drop_untrusted(store, rows), now=_time.time(),
                             gap_s=_session_gap_s(), floor=floor)
            pairs = [(r[0], r[1]) for r in rows]
    except Exception as e:
        logger.warning("delegation brief: could not read recent turns: %s", e)
        return ""
    lines = []
    for role, content in pairs[-limit:]:
        content = _clean_turn_text(content)
        if not content:
            continue
        who = "Owner" if role == "user" else "Zara"
        lines.append(f"{who}: {content}")
    return "\n".join(lines)



def _current_message(context) -> str:
    """The message Owner just sent — read from the LIVE session buffer.

    The store cannot supply this: the user turn is appended at the END of the
    turn, well after a delegation has been spawned, so a store-only brief is
    always missing the very message that caused the delegation. The session
    already holds it in memory.
    """
    try:
        sess = context.get("session") if isinstance(context, dict) else None
        if sess is None:
            return ""
        turn = None
        if hasattr(sess, "last_turn"):
            turn = sess.last_turn()
        if turn is None:
            turns = getattr(sess, "_turns", None)
            turn = turns[-1] if turns else None
        if turn is None:
            return ""
        return _clean_turn_text(getattr(turn, "user_text", "") or "",
                                limit=1500)
    except Exception as e:
        logger.warning("delegation brief: no live session message (%s)", e)
        return ""


def build_delegation_brief(canonical: str, task: str, context, chat_id) -> str:
    """Wrap ``task`` in a briefing so the agent knows why it was called.

    Falls back to the untouched task whenever context is unavailable.
    """
    if not _delegation_context_enabled():
        return task
    try:
        ctx = context or {}
        gateway = ctx.get("gateway") if isinstance(ctx, dict) else None
        try:
            limit = int(os.environ.get("ZARA_SUBAGENT_CONTEXT_TURNS", "14"))
        except ValueError:
            limit = 14
        # A scheduled run has no conversational referent: nobody just said
        # "it" or "her", and there is no thread to reply in. Injecting the
        # last 14 chat turns there is not enrichment, it is misdirection --
        # on 2026-08-06 10:04 the transcript still held a manhwa conversation,
        # and ml_intern, asked for ML/AI research news, searched
        # "The Good Student manhwa English release date chapters" instead and
        # filed the manga results as its briefing.
        no_chat = bool(ctx.get("no_chat_context")) if isinstance(ctx, dict) else False
        convo = ("" if (no_chat or gateway is None)
                 else _recent_conversation(gateway, limit))
        pet = pet_name(canonical)

        parts = [
            f"## Why you are reading this",
            f"Zara -- Owner's main assistant -- handed this task to you, {pet} "
            f"({canonical}), because it needs your specialty. You are working "
            f"for Owner. You are NOT starting cold: everything you need is in "
            f"this message.",
        ]
        if convo:
            parts += [
                "",
                "## What Owner and Zara have actually been saying",
                "(most recent last -- this is the real transcript, not a summary)",
                convo,
            ]
        # The message that actually triggered this delegation. It is NOT in
        # `convo` -- the store gets it only after the turn ends -- and it is
        # the single most important thing the agent needs.
        current = _current_message(ctx)
        if current and current not in convo:
            parts += [
                "",
                "## What Owner just asked (this is what set you off)",
                f"Owner: {current}",
            ]
        parts += [
            "",
            "## The task Zara wrote for you",
            task,
            "",
            "## How to treat that task",
            "- Zara wrote that task, not Owner. She may have compressed it, "
            "guessed at a detail, or missed the point. Check it against the "
            "conversation above.",
            "- If it does not match what Owner actually needs, do what he "
            "actually needs and state plainly, in one line, what you changed "
            "and why.",
            "- If something essential is genuinely missing, say exactly which "
            "detail is missing -- do not say \"I don't have context\", because "
            "the conversation above is your context.",
            "- Do the work now and return the finished result. Do not reply "
            "with a plan, an intention, or \"I'll do this\" -- that reaches "
            "Owner as a non-answer.",
        ]
        return "\n".join(parts)
    except Exception as e:
        logger.warning("delegation brief failed, sending bare task: %s", e)
        return task


class SubAgentRunner:
    @staticmethod
    async def run(
        agent_name: str, task: str, context: Optional[Dict] = None, chat_id: Optional[int] = None
    ) -> SubAgentResult:
        """Runs a registered sub-agent with a task."""
        name = agent_name.lower().strip()
        name = _AGENT_ALIASES.get(name, name)
        if name not in _AGENT_REGISTRY:
            err = f"Error: Sub-agent '{agent_name}' not found."
            logger.error(err)
            return SubAgentResult(output=err, status="error")
        
        depth = _DELEGATION_DEPTH.get()
        if depth >= 2:
            return SubAgentResult(
                output=("[error] delegation chain too deep (max 2 hops) - "
                        "finish this part yourself with your own tools."),
                status="error")
        _d_tok = _DELEGATION_DEPTH.set(depth + 1)
        _a_tok = _ACTIVE_AGENT.set(name)

        # 2026-07-29: hand the agent the WHY, not just the WHAT. Only at
        # depth 0 -- at depth >= 1 the caller is another sub-agent whose task
        # already carries a brief, and nesting them wastes context.
        # `task` itself is left untouched so log lines stay readable.
        agent_task = task
        if depth == 0:
            agent_task = build_delegation_brief(name, task, context, chat_id)
        # Agents that treat `task` as a PROMPT are fine with the brief
        # prepended. Ones that treat it as a scalar (researcher_agent does
        # `topic = task.strip()` and searches for it) need the clean original,
        # or the whole brief becomes their search query.
        context = dict(context or {})
        context["task_raw"] = task

        agent = _AGENT_REGISTRY[name]
        # Retry ladder: cloud models intermittently return empty / [error] on
        # real agentic payloads (see core/config.py). Try the agent's own model
        # first, then known-good fallbacks, until one produces a real result.
        # agent.model is swapped per-attempt and restored in finally.
        primary = getattr(agent, "model", None)
        fallbacks = [m for m in _FALLBACK_MODELS.get(name, _LIVE_FIRST) if m and m != primary]
        if primary in _RETIRED_MODELS:
            primary = None
        # 2026-10-03: the agent's CONFIGURED model is prepended to its own
        # ladder. 'coder' and 'reasoner' have primary = nemotron-3-ultra-550b
        # (core/config.py) but their ladders only listed glm/gpt-oss/kimi, so
        # `attempts` was [ultra, ...ladder] and every run spent attempt 1 on
        # the model already known to come back empty — the warning fired
        # nightly ("empty/failed on model=nvidia/nemotron-3-ultra-550b-a55b;
        # retrying with fallback"). Put the model that actually works FIRST,
        # keep the configured one as a later chance rather than the opener.
        attempts: list = []
        for m in list(fallbacks) + [primary]:
            if m and m not in attempts:
                attempts.append(m)
        if not attempts:
            attempts = [primary]
        last: Optional[SubAgentResult] = None
        try:
            for i, mdl in enumerate(attempts):
                if mdl is not None:
                    agent.model = mdl
                try:
                    logger.info(
                        f"Running sub-agent '{name}' model={mdl} "
                        f"attempt {i+1}/{len(attempts)} task: {len(task)} chars")
                    _task_i = agent_task
                    if i > 0 and last is not None:
                        # 2026-11-06: each fallback model used to start the task from
                        # scratch, so actions the failed attempt already took (queueing
                        # jobs, writing files) were repeated - Rhea queued 4 series 16x.
                        _task_i = (agent_task + "\n\n---\n[RETRY " + str(i + 1) + "] An earlier attempt at "
                                   "THIS SAME task already ran and may have taken real actions "
                                   "before it stopped. Its last output was:\n"
                                   + (getattr(last, "output", "") or "(none)")[:1500]
                                   + "\nBEFORE doing anything, check the current state (files, queues, "
                                   "job lists, git) and do ONLY what is still missing. Never repeat an "
                                   "action that already happened (e.g. do not re-queue, re-post, re-send, "
                                   "re-create). Your report must cover the whole task, including what "
                                   "the earlier attempt already did.")
                    result = await agent.run_task(_task_i, context, chat_id)
                except Exception as e:
                    logger.error(
                        f"Sub-agent '{name}' crashed (model={mdl}): {e}", exc_info=True)
                    result = SubAgentResult(
                        output=f"Error executing sub-agent: {e}", status="error")
                last = result
                if not _looks_empty(result):
                    return result
                if i + 1 < len(attempts):
                    logger.warning(
                        f"Sub-agent '{name}' empty/failed on model={mdl}; "
                        f"retrying with fallback")
            return last if last is not None else SubAgentResult(
                output="[error] sub-agent produced no result", status="error")
        finally:
            agent.model = primary
            _DELEGATION_DEPTH.reset(_d_tok)
            _ACTIVE_AGENT.reset(_a_tok)
            # Outcome bus (zara-healer step 1). `last` is the object actually
            # returned on both exit paths, so this sees the real result
            # without touching either return. Bare except on purpose:
            # telemetry must never cost a reply.
            try:
                from gateway.outcomes import emit as _emit_outcome
                _emit_outcome(
                    "subagent_done",
                    agent=name,
                    status=getattr(last, "status", None),
                    chars=len(getattr(last, "output", "") or ""),
                    tools=getattr(last, "tool_calls", None),
                    rounds=getattr(last, "rounds", None),
                    files=len(getattr(last, "files", None) or []),
                    branch=getattr(last, "branch", None),
                    model=mdl,
                    attempt=i + 1,
                    attempts_total=len(attempts),
                    chat_id=chat_id,
                )
            except Exception:                                  # noqa: BLE001
                pass
