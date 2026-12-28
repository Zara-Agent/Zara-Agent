"""
proactive.py — Two background services:
    ProactiveMessenger  — randomly messages Owner throughout the day
    ChannelMonitor      — watches @PythonHub, forwards + AI-summarises posts
"""
import asyncio
import functools
import logging
import random
import time
from datetime import datetime
from typing import Dict, Optional

import requests

from core.config import (
    ALLOWED_CHAT_IDS, OLLAMA_URL, MODEL,
    PROACTIVE_ENABLED, PROACTIVE_MIN_HOURS, PROACTIVE_MAX_HOURS,
    PYTHONHUB_CHANNEL, DATA_DIR,
)
from utils import strip_actions

logger = logging.getLogger(__name__)

# Filled at startup by main.py
telethon_client = None


# ══════════════════════════════════════════════════════════════════════════════
# Proactive Messenger
# ══════════════════════════════════════════════════════════════════════════════
_PROACTIVE_PROMPTS = [
    (
        "You haven't heard from Owner in a while. Send a short, casual check-in message. "
        "Keep it under 2 sentences. Be natural, not robotic. "
        "Vary between: asking what he's up to, sharing a random thought, a quick question, "
        "or a useful tip. Don't start with 'Hey' every time."
    ),
    (
        "It's {timeofday}. Send Owner a short, relevant message for this time of day. "
        "Could be a morning greeting, afternoon focus tip, or evening wind-down. Under 2 sentences."
    ),
    (
        "Based on recent conversation topics, send Owner a short follow-up thought or question. "
        "Be curious and genuine. Under 2 sentences."
    ),
    (
        "Share a random interesting thought, tech fact, or quick question with Owner. "
        "Keep it very short — one or two sentences max. Make it feel spontaneous."
    ),
]


class ProactiveMessenger:
    QUIET_START = 23   # 11 PM
    QUIET_END   = 8    # 8 AM

    def __init__(self, memory):
        self.memory      = memory
        self.session     = requests.Session()
        self._next_ping: Dict[int, float] = {}
        self._running    = False
        # Live markdown store — proactive context must come from here
        # (recent, windowed) not the dead ConversationMemory SQLite,
        # which only holds stale 2026-06-04 stage pings. Lazily opened.
        self._mem_store = None

    def _recent_context(self) -> str:
        """Recent (last ~2 days) turns from the live markdown store,
        so a check-in references what was actually talked about — not
        week-old chatter. Falls back to the old summary only if the
        store is empty/unavailable."""
        try:
            if self._mem_store is None:
                from memory_layer.store import Store
                self._mem_store = Store()
            ctx = self._mem_store.recent_context(max_days=2, limit=12)
            if ctx:
                return ctx
        except Exception as e:
            logger.warning(f"proactive recent_context failed: {e}")
        # No recent talk → return nothing. We deliberately do NOT fall
        # back to ConversationMemory.get_summary_context (the dead SQLite
        # whose newest rows are week+-old stage pings — that's the bug
        # we're fixing). The prompt already handles an empty context with
        # a warm generic check-in.
        return ""

    def _is_quiet_hours(self) -> bool:
        h = datetime.now().hour
        return h >= self.QUIET_START or h < self.QUIET_END

    def _time_of_day(self) -> str:
        h = datetime.now().hour
        if 5  <= h < 12: return "morning"
        if 12 <= h < 17: return "afternoon"
        if 17 <= h < 21: return "evening"
        return "night"

    def _schedule_next(self, chat_id: int, initial: bool = False):
        if initial:
            # First ping after startup: schedule within 5 to 15 minutes
            gap_minutes = random.uniform(5, 15)
            self._next_ping[chat_id] = time.time() + (gap_minutes * 60)
            logger.info(f"Initial proactive ping for {chat_id} scheduled in {gap_minutes:.2f}m")
        else:
            # Stochastic Attention Drift: Gaussian distribution centered between MIN and MAX hours
            mean = (PROACTIVE_MIN_HOURS + PROACTIVE_MAX_HOURS) / 2.0
            std_dev = (PROACTIVE_MAX_HOURS - PROACTIVE_MIN_HOURS) / 4.0
            gap_hours = random.gauss(mean, std_dev)
            # Clip to ensure it stays strictly within the min/max bounds
            gap_hours = max(PROACTIVE_MIN_HOURS, min(PROACTIVE_MAX_HOURS, gap_hours))
            gap = gap_hours * 3600
            self._next_ping[chat_id] = time.time() + gap
            logger.info(f"Next proactive ping for {chat_id} in {gap_hours:.2f}h (stochastic attention drift applied)")

    def _generate_message(self, chat_id: int) -> str:
        try:
            prompt   = random.choice(_PROACTIVE_PROMPTS).format(timeofday=self._time_of_day())
            context  = self._recent_context()
            if context:
                prompt += (
                    "\n\nWhat you two actually talked about in the last day "
                    f"or two (reference THIS, recent — not old stuff):\n{context}"
                )
            # Add bootstrap context for personalization
            bootstrap_text = ""
            try:
                from memory_layer.bootstrap import BootstrapStore
                bs = BootstrapStore()
                # Pull the files that make a check-in feel personal: who he
                # is, explicit facts, current projects, chat patterns.
                for fname in ("user.md", "explicit.md", "projects.md", "chats.md"):
                    text = bs.read_file(fname)
                    if text:
                        bootstrap_text += f"\n\n--- {fname} ---\n{text[:1200]}"
            except Exception:
                pass
            if bootstrap_text:
                prompt += f"\n\nWhat you know about Owner's life right now:{bootstrap_text}"
            resp = self.session.post(
                OLLAMA_URL,
                json={
                    "model": MODEL,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "You are Zara, Owner's close friend (not a bot, never an "
                                "'assistant'). You're reaching out unprompted. Write ONE short, "
                                "natural message (1-2 sentences, like a text). The key: reference "
                                "something SPECIFIC and CURRENT from his life — a project he's on, "
                                "a deadline, something he mentioned recently, how a thing he was "
                                "doing went. Make it obvious you remember and care. If you "
                                "genuinely have nothing specific, a warm casual check-in is fine, "
                                "but prefer specificity. But don't repeat a topic you already pinged him about recently if he didn't reply about it — vary your topics, don't nag. The hardware list in your notes is just what he OWNS, not a project or order — never ask about ordering, fitting, or building it; only reference something he's actively doing right now. If the only specific thing is a one-off he mentioned once and then dropped, a warm generic check-in beats harping on it. No emoji-spam, no 'how can I help'. "
                                "Keep it warm but PLATONIC — a friend checking in. Never flirty, "
                                "romantic, spicy, or suggestive, regardless of any mode or stored "
                                "preferences."
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                    "stream": False,
                    "options": {"temperature": 0.85, "num_ctx": 16384},
                },
                timeout=120,
            )
            msg = resp.json().get("message", {}).get("content", "").strip()
            return msg[:300] if msg else ""
        except Exception as e:
            logger.error(f"Proactive generate error: {e}")
            return ""

    async def _ping(self, chat_id: int):
        msg = await asyncio.get_event_loop().run_in_executor(
            None, self._generate_message, chat_id
        )
        if not msg:
            return
        try:
            await telethon_client.send_message(chat_id, strip_actions(msg))
            self.memory.add(chat_id, "assistant", f"[Proactive] {msg}")
            logger.info(f"Proactive message sent to {chat_id}: {msg[:60]}...")
        except Exception as e:
            logger.error(f"Proactive send error: {e}")

    async def tick(self):
        """One iteration of the proactive pinger.  Checks each chat's
        scheduled time and sends a ping if due.  No sleep — caller
        controls the cadence (the cron Job fires this on a schedule).

        Honors PROACTIVE_ENABLED and quiet hours.  Reschedules the next
        ping only for chats that fired (so a chat that hasn't pinged
        yet keeps its existing schedule).
        """
        import core.config as config
        if not config.PROACTIVE_ENABLED or self._is_quiet_hours():
            return
        now = time.time()
        for chat_id in ALLOWED_CHAT_IDS:
            if now >= self._next_ping.get(chat_id, 0):
                await self._ping(chat_id)
                self._schedule_next(chat_id)

    async def tick_dream(self):
        """Run the dream / memory consolidation cycle.

        This is called by the cron scheduler during quiet hours (3 AM).
        It scans recent conversations and updates bootstrap files with
        durable facts.  No message is sent to the user — this is a silent
        background pass.
        """
        logger.info("dream: starting consolidation")
        try:
            from memory_layer.store import Store
            from memory_layer.bootstrap import BootstrapStore
            from memory_layer.consolidation import consolidate
            from core.config import OLLAMA_URL

            store = Store()
            bootstrap = BootstrapStore()
            result = consolidate(
                store, bootstrap,
                ollama_url=OLLAMA_URL,
                days_back=2,
                timeout_seconds=60.0,
                memory=self.memory,  # Row 4 C: facts decay sweep
            )
            logger.info(
                "dream: done — %d days, %d facts, %d applied, %d blocked, %dms",
                result.get("days_scanned", 0),
                result.get("facts_extracted", 0),
                result.get("updates_applied", 0),
                result.get("updates_blocked", 0),
                result.get("duration_ms", 0),
            )
        except Exception as e:
            logger.exception(f"dream consolidation failed: {e}")

    async def run(self):
        self._running = True
        for chat_id in ALLOWED_CHAT_IDS:
            self._schedule_next(chat_id, initial=True)
        # Back-compat: if not driven by cron, poll every 60s ourselves.
        # When start_cron() is wired in, this run() is no longer called
        # — the cron Runner calls tick() once per fire.
        while self._running:
            await asyncio.sleep(60)
            await self.tick()

    def stop(self):
        self._running = False


# ══════════════════════════════════════════════════════════════════════════════
# Channel Monitor
# ══════════════════════════════════════════════════════════════════════════════
from pathlib import Path
import json
import os


class ChannelMonitor:
    """
    Watches @PythonHub for new posts.
    For each post: forwards it to Owner's DM + sends an AI summary.
    Toggle with /channel on|off.
    """
    STATE_FILE = Path.home() / ".channel_monitor_state.json"

    def __init__(self):
        self.session = requests.Session()
        self._state  = self._load_state()

    def _load_state(self) -> dict:
        try:
            if self.STATE_FILE.exists():
                return json.loads(self.STATE_FILE.read_text())
        except Exception:
            pass
        return {"enabled": True}

    def _save_state(self):
        try:
            self.STATE_FILE.write_text(json.dumps(self._state))
        except Exception:
            pass

    @property
    def enabled(self) -> bool:
        return self._state.get("enabled", True)

    def toggle(self, on: bool):
        self._state["enabled"] = on
        self._save_state()

    def _ai_analyse(self, post_text: str) -> str:
        prompt = (
            "You are Zara, Owner's personal AI assistant. "
            "Owner is a developer who likes Python, AI, automation, and building cool stuff. "
            "A new post just appeared in the @PythonHub Telegram channel.\n\n"
            f"POST:\n{post_text[:1500]}\n\n"
            "Reply in exactly this format (no markdown, no extra lines):\n"
            "SUMMARY: <one sentence summary>\n"
            "TIP: <one sentence on whether/how Owner could use this — be specific>"
        )
        try:
            resp = self.session.post(
                OLLAMA_URL,
                json={
                    "model": MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "options": {"temperature": 0.5, "num_ctx": 16384},
                },
                timeout=60,
            )
            raw = resp.json().get("message", {}).get("content", "").strip()
            if "SUMMARY:" in raw and "TIP:" in raw:
                return raw
            return f"SUMMARY: {raw[:200]}\nTIP: Might be worth a look."
        except Exception as e:
            logger.warning(f"ChannelMonitor AI error: {e}")
            return "SUMMARY: New post from @PythonHub\nTIP: Check it out when you get a chance."

    def _research_post(self, post_text: str, links: list) -> str:
        """Fetches link details and compiles a concise and actionable Research Brief."""
        link_url = links[0]
        fetched_summary = ""
        try:
            from utils.web_utils import web_fetch
            fetched_summary = web_fetch(link_url)
        except Exception as e:
            logger.warning(f"Failed to fetch {link_url}: {e}")
            
        prompt = (
            "You are Zara, Owner's personal AI assistant. "
            "Owner is a software developer who loves Python, AI, automation, and tech tools. "
            "A new post just appeared in the @PythonHub Telegram channel containing a link. "
            "You have fetched and summarized the contents of that link to help you do deeper research.\n\n"
            f"POST TEXT:\n{post_text}\n\n"
            f"LINK URL: {link_url}\n"
            f"LINK RESEARCH SUMMARY:\n{fetched_summary}\n\n"
            "Analyze the post and your research summary. Write a highly valuable, concise, and professional Research Brief for Owner.\n"
            "Format your reply in markdown exactly as follows (keep it short, under 150 words total, punchy, and actionable):\n\n"
            "📊 **Research Brief: [Topic/Title]**\n\n"
            "🔍 **Summary:** <1-2 sentences explaining what this is and what the link reveals>\n"
            "💡 **Key Takeaway:** <1-2 bullet points highlighting critical tech details, features, or updates>\n"
            "🛠️ **Action Plan for Owner:** <1 sentence showing exactly how Owner can build/use this in his workflow>"
        )
        try:
            resp = self.session.post(
                OLLAMA_URL,
                json={
                    "model": MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "options": {"temperature": 0.4, "num_ctx": 16384},
                },
                timeout=60,
            )
            brief = resp.json().get("message", {}).get("content", "").strip()
            if brief:
                return brief
        except Exception as e:
            logger.error(f"Failed to generate AI Research Brief: {e}")
            
        return (
            f"📊 **Research Brief**\n\n"
            f"🔍 **Summary:** A new Python/AI resource was posted on @PythonHub.\n"
            f"🔗 [Link Resource]({link_url})\n"
            f"📝 *Quick Summary of page:*\n{fetched_summary[:300]}..."
        )

    async def handle_post(self, event):
        if not self.enabled:
            return
        client   = telethon_client
        owner_id = ALLOWED_CHAT_IDS[0] if ALLOWED_CHAT_IDS else None
        if not client or not owner_id:
            return

        msg       = event.message
        post_text = msg.text or msg.caption or ""
        if not post_text.strip() and not msg.media:
            return

        try:
            # 1. Forward the original channel post
            await client.forward_messages(owner_id, msg, PYTHONHUB_CHANNEL)
            
            # 2. Extract links
            import re
            found_urls = re.findall(r"https?://\S+", post_text)
            links = [re.sub(r"[.,;\)\]]+$", "", url) for url in found_urls]
            
            loop = asyncio.get_event_loop()
            if links:
                logger.info(f"ChannelMonitor: Found links {links} in post. Initiating deep research...")
                # 3. Perform research and generate a comprehensive Research Brief
                brief = await loop.run_in_executor(
                    None, self._research_post, post_text, links
                )
                note = f"📡 @PythonHub Link Research\n\n{brief}"
            else:
                logger.info("ChannelMonitor: No links found. Generating normal AI summary...")
                # Fallback to standard summary if no links are in the post
                analysis = await loop.run_in_executor(
                    None, self._ai_analyse, post_text or "[media post — no text]"
                )
                summary_line = tip_line = ""
                for line in analysis.splitlines():
                    if line.startswith("SUMMARY:"):
                        summary_line = line[len("SUMMARY:"):].strip()
                    elif line.startswith("TIP:"):
                        tip_line = line[len("TIP:"):].strip()

                note = f"📡 @PythonHub\n\n{summary_line}"
                if tip_line:
                    note += f"\n\n💡 {tip_line}"
            
            # 4. Send the brief/summary to the user
            await client.send_message(owner_id, note)
            logger.info(f"ChannelMonitor: processed post ({len(post_text)} chars)")
        except Exception as e:
            logger.error(f"ChannelMonitor.handle_post error: {e}", exc_info=True)


# ══════════════════════════════════════════════════════════════════════════════
# Nightly Job Applier Daemon (Automatic Nightly Applications Generator)
# ══════════════════════════════════════════════════════════════════════════════

class NightlyJobApplier:
    """
    Background daemon that automatically runs every night (between 12:00 AM and 5:00 AM).
    1. Reads target roles and locations from job_profile.json
    2. Searches for new job postings across LinkedIn, Indeed, Naukri, Glassdoor
    3. Runs the job_applier sub-agent in the background to dynamically solve forms
       and compile Playwright bridge scripts.
    4. Delivers the scripts and a comprehensive application report straight to Owner's Telegram!
    """
    # The run marker lives in AGENT_DATA_DIR (on /mnt, 916G) rather than
    # $HOME (on /, a 6.9G SD card). On 2026-08-04 the root filesystem hit
    # 100% and this write failed, which is what let the nightly run fire
    # five times. Keeping state off the small volume removes the trigger;
    # claiming-before-work below removes the fragility.
    STATE_FILE = Path(
        os.environ.get("AGENT_DATA_DIR") or str(Path.home())
    ) / ".nightly_applier_state.json"

    def __init__(self):
        self._running = False
        self._migrate_legacy_state()

    def _migrate_legacy_state(self) -> None:
        """Carry a pre-existing marker over from $HOME. Without this the
        first run after the move would see an unclaimed night and fire a
        duplicate on the very night of the upgrade."""
        legacy = Path.home() / ".nightly_applier_state.json"
        try:
            if legacy.exists() and not self.STATE_FILE.exists() \
                    and legacy.resolve() != self.STATE_FILE.resolve():
                self.STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
                self.STATE_FILE.write_text(legacy.read_text())
                logger.info("nightly applier: migrated run marker %s -> %s",
                            legacy, self.STATE_FILE)
        except Exception as e:  # noqa: BLE001
            logger.warning("nightly applier: state migration failed: %s", e)

    def _load_state(self) -> dict:
        try:
            if self.STATE_FILE.exists():
                return json.loads(self.STATE_FILE.read_text())
        except Exception:
            pass
        return {"last_run": ""}

    def _save_state(self, state: dict) -> bool:
        """Persist the run marker. Returns False if it could not be written.

        This used to swallow every error. On 2026-08-04 the root filesystem
        was 100% full, so the write failed silently on four consecutive
        nightly runs — the marker never landed, every 30m tick thought the
        night was still unclaimed, and the applier ran five times
        (00:00, 00:30, 01:00, 01:30, 02:00), mailing a report each time.
        A marker that cannot be written has to be loud.
        """
        try:
            self.STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.STATE_FILE.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(state))
            tmp.replace(self.STATE_FILE)
            return True
        except Exception as e:  # noqa: BLE001
            logger.error("nightly applier: could not persist run marker to %s: %s",
                         self.STATE_FILE, e)
            return False

    async def tick(self):
        """One iteration of the nightly job applier.  Only does the
        nightly run when called during 00:00-04:00 and we haven't
        already run today.  No sleep — caller controls cadence.

        Designed to be called by cron at e.g. @every 30m; the gating
        logic inside the tick keeps us from running more than once
        per night.

        The night is CLAIMED BEFORE the work starts, not after it
        finishes. The run searches four portals and drives the applier
        sub-agent over two postings, which takes minutes and can raise
        anywhere along the way; with the marker written only on success,
        any failure meant the whole thing re-ran on the next 30m tick,
        all night. This job sends mail and submits applications, so
        repeats are not harmless — a missed night is much cheaper than
        eight duplicate applications.
        """
        now = datetime.now()
        if not (0 <= now.hour < 4):
            return  # outside the nightly window
        today_str = now.strftime("%Y-%m-%d")
        state = self._load_state()
        if state.get("last_run") == today_str:
            return  # already ran tonight

        # Re-entrancy guard. A run can outlast the 30m tick interval, and
        # `_running` existed on this class but was never checked — every
        # other loop in this module uses it.
        if self._running:
            logger.info("nightly applier: previous run still in progress, skipping")
            return

        # Claim the night up front. If the marker can't be persisted we
        # must NOT proceed: the next tick would find the night unclaimed
        # and start all over again, which is exactly tonight's bug.
        state["last_run"] = today_str
        if not self._save_state(state):
            logger.error("nightly applier: refusing to run — the run marker "
                         "could not be saved, so this would repeat every tick")
            return

        logger.info(f"🌙 Starting Nightly Job Application run for {today_str}...")
        owner_id = ALLOWED_CHAT_IDS[0] if ALLOWED_CHAT_IDS else None
        if not telethon_client or not owner_id:
            return

        self._running = True
        try:
            await telethon_client.send_message(
                owner_id,
                "🌙 **Initiating Automated Nightly Job Applier Loop...**\n"
                "Searching for new job postings matching your profile..."
            )

            from agents.job_applier_agent import load_profile
            profile = load_profile()
            roles = profile.get("target_roles", ["Python Developer"])
            locs = profile.get("target_locs", ["Remote"])

            role = random.choice(roles)
            loc = random.choice(locs)

            from agents.job_agent import search_all_portals
            loop = asyncio.get_event_loop()
            jobs = await loop.run_in_executor(None, search_all_portals, role, loc, 5)

            if not jobs:
                await telethon_client.send_message(
                    owner_id,
                    f"🌙 **Nightly Search Report**\nNo new postings found tonight for `{role}` in `{loc}`."
                )
                return  # night already claimed before the run started

            jobs_to_apply = jobs[:2]

            await telethon_client.send_message(
                owner_id,
                f"🌙 Found **{len(jobs)}** new matching postings!\n"
                f"Preparing application drafts for the top **{len(jobs_to_apply)}** (you review + submit)..."
            )

            from agents.subagent_base import SubAgentRunner
            apply_results = []
            for i, job in enumerate(jobs_to_apply):
                title = job.get("title", "Developer")
                source = job.get("source", "Indeed")
                company = "a matching firm"
                url = job.get("url", "")

                await telethon_client.send_message(
                    owner_id,
                    f"🔄 [{i+1}/{len(jobs_to_apply)}] Preparing application for **{title}** ({source}) at {company}...\n"
                    f"🔗 {url}"
                )

                task_desc = f"Apply for the job '{title}' at company '{company}' at URL '{url}'"
                result = await SubAgentRunner.run("job_applier", task_desc, {}, owner_id)
                apply_results.append((title, result.status, (result.output or "")[:120]))

                await asyncio.sleep(5)

            # Honest completion report — on 2026-06-13 both applications
            # crashed yet the old message still said "Completed!".
            ok_n = sum(1 for _, s, _ in apply_results if s == "success")
            if ok_n == len(apply_results):
                summary = (
                    f"🌙 **Nightly Job Applier Completed!**\n"
                    f"All {ok_n} application script(s) ready in your chat above. Sleep well, Owner! 😴"
                )
            else:
                fail_lines = "\n".join(
                    f"  • {t}: {o}" for t, s, o in apply_results if s != "success"
                )
                summary = (
                    f"🌙 **Nightly Job Applier finished: {ok_n}/{len(apply_results)} succeeded.**\n"
                    f"Failed:\n{fail_lines}"
                )
            await telethon_client.send_message(owner_id, summary)
            try:
                from core.discord_ping import post as _discord_post
                await _discord_post(summary, ping_owner=True)
            except Exception:
                pass

        except Exception as ex:
            logger.error(f"Nightly applier loop error: {ex}", exc_info=True)
            try:
                await telethon_client.send_message(owner_id, f"❌ Nightly Job Applier Error: {ex}")
            except Exception:
                pass
        finally:
            # Always release the re-entrancy guard, including on the error
            # path — otherwise one crash would wedge the applier until the
            # next process restart.
            self._running = False

    async def run(self):
        self._running = True
        logger.info("🌙 Nightly Job Applier Daemon active and monitoring...")
        # Back-compat: poll every 60s and call tick.  When start_cron()
        # is wired, this run() is no longer called.
        while self._running:
            await asyncio.sleep(60)
            await self.tick()


# ══════════════════════════════════════════════════════════════════════════════
# Sensory Autonomy & Self-Healing Telemetry Loop (Advanced Proactive Autonomy)
# ══════════════════════════════════════════════════════════════════════════════


async def _probe_http_ok(url: str, timeout: float, *, attempts: int = 3,
                         gap: float = 1.5) -> bool:
    """True iff `url` answers HTTP 200, with retries on transient failure.

    Two bugs this fixes: (1) the old probe was a bare blocking
    `requests.get(...) ; except Exception: pass` ON THE EVENT-LOOP THREAD
    that returned a single-shot verdict — one hiccup flagged a healthy
    service OFFLINE and triggered a *destructive* auto-heal (the PWA
    heal kill-sessions the live server) every 15m for hours; (2) it
    swallowed every exception, so there was no way to see why. Now we
    retry, run the blocking call off-loop via to_thread, and LOG the
    last failure reason so a real outage is diagnosable."""
    last = "no attempt"
    for i in range(attempts):
        try:
            r = await asyncio.to_thread(requests.get, url, timeout=timeout)
            if r.status_code == 200:
                return True
            last = f"HTTP {r.status_code}"
        except Exception as e:  # noqa: BLE001
            last = repr(e)
        if i + 1 < attempts:
            await asyncio.sleep(gap)
    logger.warning("telemetry probe failed: %s (%s) after %d tries",
                   url, last, attempts)
    return False


class SensoryAutonomyLoop:
    """
    Advanced event-driven telemetry and stochastic attention drift daemon.
    1. Periodically wakes up using stochastic (randomized) sleep cycles.
    2. Runs predictive self-healing checks on essential servers (Ollama, PWA Dashboard).
    3. Gathers real-world context data (Termux battery, storage, weather).
    4. Evaluates via LLM in 'Autonomous Advisor' mode whether she should self-assign and run a task.
    """
    def __init__(self, memory):
        self.memory = memory
        self._running = False
        # Cooldown for storage guardian auto-clean to prevent spamming (6 hours)
        self._last_storage_clean = 0

    async def tick(self):
        """One iteration of the sensory autonomy loop.  Runs telemetry
        checks, gathers sensory context, and (during waking hours) asks
        the LLM whether to self-assign a task.  No sleep — caller
        controls the cadence.

        Originally this loop had a stochastic 15-45 minute sleep INSIDE
        the body.  Now the schedule is handled by the cron Job (e.g.
        @every 15m) and the random drift is gone.  This is intentional:
        cron gives us reliable scheduling and a /cron list view; the
        stochastic 15-45 wasn't load-bearing.
        """
        logger.info("🌀 Zara waking up spontaneously to evaluate environment and system health...")

        # --- 1. PREDICTIVE & AUTO-HEALING TELEMETRY CHECK ---
        telemetry_alerts = []

        # A. Check Ollama Server
        from core.config import OLLAMA_URL
        ollama_up = await _probe_http_ok(
            OLLAMA_URL.replace("/api/chat", "/api/tags"), 5)

        if not ollama_up:
            logger.warning("🩺 Predictive Telemetry: Ollama server detected OFFLINE! Triggering auto-healing...")
            telemetry_alerts.append("🩺 **Auto-Healing**: Ollama server was detected offline. Reviving daemon...")
            import subprocess
            subprocess.Popen("nohup ollama serve > ollama_nohup.log 2>&1 &", shell=True)
            await asyncio.sleep(5)  # wait for startup

        # B. Check PWA Dashboard
        pwa_up = await _probe_http_ok("http://localhost:8090/ping", 3)

        if not pwa_up:
            logger.warning("🩺 Predictive Telemetry: Zara Dashboard PWA detected OFFLINE! Triggering auto-healing...")
            telemetry_alerts.append("🩺 **Auto-Healing**: Dashboard PWA was offline. Booting server session...")
            import subprocess
            subprocess.Popen("bash scripts/start_server.sh", shell=True)
            await asyncio.sleep(3)

        # B2. Check MCP server (Claude + ChatGPT research connector). Only
        # heal when a token is configured — without it the server is
        # intentionally off, so probing/healing would be a false alarm.
        import os as _os
        if _os.environ.get("ZARA_MCP_TOKEN"):
            mcp_up = await _probe_http_ok("http://localhost:8765/healthz", 3)
            if not mcp_up:
                logger.warning("🩺 Predictive Telemetry: MCP server detected OFFLINE! Triggering auto-healing...")
                telemetry_alerts.append("🩺 **Auto-Healing**: MCP server was offline. Restarting...")
                import subprocess
                subprocess.Popen("bash scripts/start_mcp.sh", shell=True)
                await asyncio.sleep(3)

        # C. Check Termux Disk Storage Margins (Storage Guardian)
        try:
            from utils.storage_guardian import get_storage_info, run_auto_clean
            # Off the event loop: get_storage_info shells out to df and
            # run_auto_clean walks/deletes/truncates. Both are synchronous,
            # and this coroutine is the bot's heartbeat -- a sweep running
            # here stalls every turn and every cron tick until it finishes.
            _loop = asyncio.get_event_loop()
            s_info = await _loop.run_in_executor(None, get_storage_info)
            # 2026-08-24: 0.05 -> 0.4. At 50MB the auto-clean fires far
            # too late to matter -- the card sat at 126M free with
            # services degrading and the guardian stayed silent, because
            # 0.123GB is still above 0.05. 400MB leaves room to act.
            # (History: 5.0 was unreachable on a 7G card and alarmed
            # every 15m; 0.05 overcorrected past useful.)
            # Apply cooldown to prevent spamming (6 hours = 21600 seconds)
            current_time = time.time()
            if s_info.get("raw_avail_gb", 100.0) < 0.12 and (current_time - self._last_storage_clean) > 21600:
                logger.warning(f"🧹 Storage Guardian: Low space alert ({s_info['avail']} free). Triggering auto-clean...")
                clean_report = await _loop.run_in_executor(
                    None, functools.partial(run_auto_clean, max_age_days=14))
                telemetry_alerts.append(f"🧹 **Storage Guardian**: Available storage dropped below 120MB ({s_info['avail']}).\n{clean_report}")
                self._last_storage_clean = current_time
            elif s_info.get("raw_avail_gb", 100.0) < 0.12:
                # Still low space but in cooldown period - just log at debug level
                logger.debug(f"Storage Guardian: Low space ({s_info['avail']} free) but in cooldown period")
        except Exception as se:
            logger.error(f"Failed to execute Storage Guardian telemetry check: {se}")

        # --- 2. GATHER SENSORY CONTEXT ---
        battery_str = "Unknown"
        storage_str = "Unknown"
        battery_pct: Optional[int] = None
        battery_status: str = "unknown"
        try:
            import subprocess
            r = subprocess.run("termux-battery-status", shell=True, capture_output=True, text=True, timeout=5)
            if r.returncode == 0:
                import json
                bat = json.loads(r.stdout)
                battery_pct = bat.get('percentage')
                battery_status = bat.get('status', 'unknown')
                battery_str = f"{battery_pct}% ({battery_status})"
            else:
                # Not a Termux/phone device (e.g. Raspberry Pi on mains power):
                # no battery telemetry. Treat as AC-powered/"full" so the
                # self-assign guard below skips the pointless battery loop.
                battery_status = "full"
                battery_str = "N/A (AC-powered device)"
        except Exception:
            # termux-battery-status not installed → AC-powered host
            battery_status = "full"
            battery_str = "N/A (AC-powered device)"

        try:
            import subprocess
            r = subprocess.run("df -h /mnt", shell=True, capture_output=True, text=True, timeout=5)
            if r.returncode == 0:
                lines = r.stdout.strip().splitlines()
                if len(lines) >= 2:
                    storage_str = lines[1].split()[4] + " used"
        except Exception:
            pass

        # --- 3. AUTONOMOUS SELF-ASSIGNED TASK EVALUATION ---
        owner_id = ALLOWED_CHAT_IDS[0] if ALLOWED_CHAT_IDS else None
        if not telethon_client or not owner_id:
            return

        if telemetry_alerts:
            alert_msg = "🩺 **Zara Telemetry Self-Healing Report**\n\n" + "\n".join(telemetry_alerts)
            # Rerouted (2026-06-12): ops/telemetry noise goes through a
            # dedicated telemetry BOT to a separate ops channel, NOT
            # Zara's main persona chat. Creds from ~/.agent_env. The
            # send is sync (requests) so run it off the event loop.
            from core.telemetry_notify import send_telemetry_alert
            ok = await asyncio.get_event_loop().run_in_executor(
                None, send_telemetry_alert, alert_msg
            )
            if not ok:
                logger.warning(
                    "telemetry self-healing report not delivered — set "
                    "TELEMETRY_BOT_TOKEN + TELEMETRY_CHAT_ID in ~/.agent_env"
                )

        # Respect the proactive off-switch: /proactive off silences ALL
        # unprompted DMs to Owner, including this self-assigned-task one.
        # (Silent ops telemetry above still goes to the ops bot.)
        import core.config as _cfg
        if not _cfg.PROACTIVE_ENABLED:
            return

        # Skip decision loop during late night hours
        h = datetime.now().hour
        if h >= 23 or h < 8:
            return

        # Battery-nag suppression: the operator knows their phone better
        # than we do.  Skip the LLM self-assign when:
        #   - phone is plugged in (status contains "charging" or "full")
        #   - battery is below 25% (LLM always says "charge" — useless)
        #   - operator has set a "battery_quiet_until" meta key
        # Self-healing alerts (ollama, pwa, storage) above are still sent.
        if battery_status and any(s in battery_status.lower() for s in ("charging", "full")):
            logger.info("🌀 sensory: skipping LLM self-assign (battery is charging/full)")
            return
        if battery_pct is not None and battery_pct < 25:
            logger.info(f"🌀 sensory: skipping LLM self-assign (battery {battery_pct}% — operator knows)")
            return
        try:
            from core.conversation_memory import ConversationMemory  # noqa: F401
            quiet_until = self.memory._meta_get(owner_id, "battery_quiet_until", "0")
            if quiet_until and quiet_until != "0":
                from datetime import datetime as _dt
                try:
                    qts = _dt.strptime(quiet_until, "%Y-%m-%d %H:%M:%S")
                    if _dt.now() < qts:
                        logger.info(f"🌀 sensory: skipping LLM self-assign (battery quiet until {quiet_until})")
                        return
                except ValueError:
                    pass
        except Exception as e:
            logger.debug(f"sensory: battery_quiet check failed (non-fatal): {e}")

        context_summary = (
            f"Current Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"Termux Phone Battery: {battery_str}\n"
            f"Storage Utilisation: {storage_str}\n"
            f"Ollama Server Status: {'ONLINE' if ollama_up else 'REVIVED'}\n"
            f"PWA Dashboard Status: {'ONLINE' if pwa_up else 'REVIVED'}\n"
        )

        prompt = (
            "You are Zara, Owner's highly advanced autonomous AI developer assistant. "
            "This is your background planning phase. Based on your current system telemetry, "
            "decide if there is a self-assigned task you should execute right now to help Owner, "
            "or if you should remain idle. "
            "Tasks can include: running system cleanups, checking for updates, reviewing logs, "
            "suggesting battery charging if low, or executing small test scripts.\n\n"
            f"[System Telemetry Context]\n{context_summary}\n\n"
            "If you decide a self-assigned task is necessary, return a JSON object with keys:\n"
            "- 'reason': Why this is helpful.\n"
            "- 'command': The shell/terminal command you will run to execute this task.\n"
            "- 'message': The notification message you will send to Owner in his Telegram DM.\n"
            "If no task is needed, return ONLY the word: IDLE"
        )

        try:
            import requests
            resp = requests.post(
                OLLAMA_URL,
                json={
                    "model": MODEL,
                    "messages": [
                        {"role": "system", "content": "You are a self-aware, proactive AI agent loop. Return JSON or IDLE only."},
                        {"role": "user", "content": prompt}
                    ],
                    "stream": False
                },
                timeout=60
            )
            if resp.status_code == 200:
                ans = resp.json().get("message", {}).get("content", "").strip()
                if ans != "IDLE" and "{" in ans:
                    import re
                    import json
                    match = re.search(r"\{.*\}", ans, re.DOTALL)
                    if match:
                        decision = json.loads(match.group(0))
                        cmd = decision.get("command")
                        msg = decision.get("message")
                        reason = decision.get("reason")

                        logger.info(f"🌀 Zara self-assigning task: {reason} | Running: {cmd}")

                        exec_out = "No command executed."
                        if cmd:
                            from core.security import sanitize_command
                            if sanitize_command(cmd):
                                exec_result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30)
                                exec_out = exec_result.stdout + "\n" + exec_result.stderr
                            else:
                                exec_out = "Command rejected by security."

                        full_dm = (
                            f"🌀 **Zara Proactive Self-Assigned Task**\n\n"
                            f"• **Reason**: {reason}\n"
                            f"• **Initiative**: Running `{cmd}`\n\n"
                            f"💬 **Update**: {msg}\n\n"
                            f"📦 **Output**:\n```\n{exec_out[:600] + '...' if len(exec_out) > 600 else exec_out}\n```"
                        )
                        await telethon_client.send_message(owner_id, full_dm)
        except Exception as e:
            logger.error(f"Error in Zara Sensory Autonomy decision turn: {e}")

    async def run(self):
        self._running = True
        logger.info("🌀 Sensory Autonomy & Self-Healing Telemetry Loop active!")
        # Back-compat: if not driven by cron, sleep 15-45m between ticks.
        # When start_cron() is wired, this run() is no longer called.
        while self._running:
            sleep_minutes = random.randint(15, 45)
            logger.info(f"🌀 Zara sleeping stochastically for {sleep_minutes} minutes before next sensory telemetry check...")
            await asyncio.sleep(sleep_minutes * 60)
            await self.tick()


# ══════════════════════════════════════════════════════════════════════════════
# Zara Dreaming & Memory Consolidation Daemon (Cognitive Reflection)
# ══════════════════════════════════════════════════════════════════════════════

class DreamingLoop:
    """
    Cognitive reflection and memory consolidation daemon.
    1. Monitors when Owner activates Sleep Mode (/sleep webhook).
    2. Ensures no messages have been sent since sleep mode was triggered (quiet sleep verification).
    3. Triggers the nightly "Dreaming" loop to parse agent logs and chat histories.
    4. Automatically consolidates facts, resolves contradictions, and caches a premium Morning Reflection.
    """
    def __init__(self, memory):
        self.memory = memory
        self._running = False

    async def tick(self):
        """One iteration of the dreaming loop.  Checks whether sleep
        was triggered and the user has been quiet for >= 15 minutes,
        and if so runs the cognitive consolidation.  No sleep — caller
        controls cadence.
        """
        owner_id = ALLOWED_CHAT_IDS[0] if ALLOWED_CHAT_IDS else None
        if not telethon_client or not owner_id:
            return

        last_sleep = self.memory._meta_get(owner_id, "last_sleep_trigger", "0")
        dream_done = self.memory._meta_get(owner_id, "dream_done", "0")

        if last_sleep != "0" and dream_done == "0":
            try:
                sleep_dt = datetime.strptime(last_sleep, "%Y-%m-%d %H:%M:%S")
                delta = datetime.now() - sleep_dt

                if delta.total_seconds() >= 15 * 60:
                    with self.memory._lock:
                        rows = self.memory._conn.execute(
                            "SELECT COUNT(*) FROM messages WHERE chat_id=? AND role='user' AND ts > ?",
                            (owner_id, last_sleep)
                        ).fetchone()
                        user_msgs_since = rows[0] if rows else 0

                    if user_msgs_since == 0:
                        logger.info("🌙 Zara has entered a deep dreaming state for cognitive consolidation...")
                        await self.perform_dream(owner_id)
            except Exception as e:
                logger.error(f"Error checking sleep state in DreamingLoop: {e}")

    async def run(self):
        self._running = True
        logger.info("🌙 Dreaming & Memory Consolidation Loop active!")
        # Back-compat: poll every 5 minutes and call tick.  When
        # start_cron() is wired, this run() is no longer called.
        while self._running:
            await asyncio.sleep(300)
            await self.tick()

    async def perform_dream(self, chat_id: int, manual: bool = False):
        try:
            # 1. Read last 150 lines of the live log. The v2 bot logs to
            #    ~/agent_v2.log (see restart_v2.sh); the legacy v1 path
            #    ~/.agent_data/agent.log is kept as a fallback. Pick the
            #    first that exists so the dream actually sees recent errors.
            log_candidates = [
                Path.home() / "agent_v2.log",
                Path(DATA_DIR) / "agent.log",
            ]
            log_path = next((p for p in log_candidates if p.exists()),
                            log_candidates[0])
            log_lines = []
            if log_path.exists():
                try:
                    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
                        lines = f.readlines()
                        log_lines = lines[-150:]
                except Exception:
                    pass
            log_text = "".join(log_lines)
            
            # 2. Extract errors / healing logs
            import re
            errors = re.findall(r".*(?:ERROR|WARNING|healing|offline|revived).*", log_text, re.IGNORECASE)
            telemetry_snippet = "\n".join(errors[-15:]) if errors else "No critical telemetry events reported."
            
            # 3. Retrieve yesterday's chat transcripts
            recent_convo = self.memory.get(chat_id, limit=15)  # 2026-07-24: 35 was timing out nightly
            convo_text = "\n".join(f"{m['role']}: {m['content']}" for m in recent_convo)
            
            # 4. Fetch active facts
            active_facts = self.memory.get_facts(chat_id)
            facts_str = json.dumps(active_facts, ensure_ascii=False)
            
            # 5. Call LLM turn
            prompt = (
                "You are Zara, Owner's advanced AI companion. You have entered your nightly dreaming (reflection) phase.\n"
                "Review the system telemetry logs, current facts, and yesterday's chat interactions below. "
                "Synthesize this raw operational context to build long-term memory updates.\n\n"
                f"[Recent System Telemetry Warnings/Healing]\n{telemetry_snippet}\n\n"
                f"[Current Active Facts]\n{facts_str}\n\n"
                f"[Yesterday's Conversation]\n{convo_text}\n\n"
                "Your objective is to return a JSON object with three precise fields:\n"
                "1. 'updated_facts': Flat JSON dictionary of new, revised, or corrected user facts (or empty {}).\n"
                "2. 'system_insights': Brief 1-sentence note of any resolved server/telemetry health matters.\n"
                "3. 'morning_reflection': A premium, deeply personalized, warm morning greeting (in Zara's feminine, conversational tone). "
                "It should reflect on what was done yesterday, share an inspiring or creative thought for the day, and show Zara's plans/tasks for today. Keep it beautiful and under 150 words.\n\n"
                "Return ONLY the valid JSON object. Do not include markdown code block characters."
            )
            
            loop = asyncio.get_event_loop()
            
            def call_ollama():
                resp = requests.post(
                    OLLAMA_URL,
                    json={
                        "model": MODEL,
                        "messages": [
                            {"role": "system", "content": "You are a dreaming AI consolidator. Return pure JSON only."},
                            {"role": "user", "content": prompt}
                        ],
                        "stream": False,
                        "options": {"temperature": 0.7, "num_ctx": 16384}
                    },
                    timeout=300  # 2026-07-24: was 180, was timing out nightly
                )
                return resp.json().get("message", {}).get("content", "").strip()
                
            ans = await loop.run_in_executor(None, call_ollama)
            
            # Clean response text
            ans_cleaned = re.sub(r"```[a-z]*\n?|```", "", ans).strip()
            match = re.search(r"\{.*\}", ans_cleaned, re.DOTALL)
            
            if match:
                res = json.loads(match.group(0))
                
                # A. Save morning reflection
                ref = res.get("morning_reflection", "Good morning Owner! Have an amazing day ahead. ☀️")
                self.memory._meta_set(chat_id, "morning_reflection", ref)
                
                # B. Save system health insights
                insights = res.get("system_insights", "All systems running optimally.")
                self.memory._meta_set(chat_id, "last_dream_insight", insights)
                
                # C. Upsert new/updated facts
                new_facts = res.get("updated_facts", {})
                for k, v in new_facts.items():
                    if k and v:
                        self.memory.upsert_fact(chat_id, str(k), str(v), source="dream")
                        
                # D. Mark dream as done
                if not manual:
                    self.memory._meta_set(chat_id, "dream_done", "1")
                    
                logger.info("🌙 Nightly dreaming consolidation completed successfully!")
                return ref, insights
            else:
                logger.warning(f"Could not parse valid JSON from dream response: {ans}")
                return None, None
        except Exception as e:
            logger.error(f"Error in dreaming loop execution: {e}", exc_info=True)
            return None, None


# ══════════════════════════════════════════════════════════════════════════════
# Routine Scheduler Loop
# ══════════════════════════════════════════════════════════════════════════════
class RoutineSchedulerLoop:
    def __init__(self, memory):
        self.memory = memory
        self._running = False

    async def tick(self):
        """One iteration of the routine scheduler.  Polls the schedules
        table and fires any that are due.  No sleep — caller controls
        cadence (cron @every 1m is appropriate).
        """
        try:
            schedules = self.memory.get_schedules()
            now = datetime.utcnow()
            for s in schedules:
                sid = s["id"]
                chat_id = s["chat_id"]
                cron_expr = s["cron_expression"].strip().lower()
                message = s["message"]
                last_run_str = s["last_run"]

                should_run = False
                if not last_run_str:
                    should_run = True
                else:
                    try:
                        last_run = datetime.strptime(last_run_str, "%Y-%m-%d %H:%M:%S")

                        if cron_expr.startswith("every "):
                            val_unit = cron_expr.replace("every ", "").strip()
                            unit = val_unit[-1]
                            val = float(val_unit[:-1])
                            delta = timedelta()
                            if unit == 's':
                                delta = timedelta(seconds=val)
                            elif unit == 'm':
                                delta = timedelta(minutes=val)
                            elif unit == 'h':
                                delta = timedelta(hours=val)
                            elif unit == 'd':
                                delta = timedelta(days=val)

                            if now - last_run >= delta:
                                should_run = True
                    except Exception as pe:
                        logger.warning(f"Error parsing schedule interval for {sid}: {pe}")
                        should_run = True

                if should_run:
                    logger.info(f"📅 Running schedule task {sid} in chat {chat_id} ({len(message)} chars)")
                    self.memory.update_schedule_last_run(sid)

                    if telethon_client:
                        try:
                            if message.startswith("/"):
                                import core.android_agent as agent_mod
                                agent_instance = agent_mod.AndroidAgent()

                                class MockEvent:
                                    def __init__(self, cid, msg):
                                        self.chat_id = cid
                                        self.text = msg
                                        self.is_private = True
                                    async def reply(self, txt, *args, **kwargs):
                                        await telethon_client.send_message(self.chat_id, txt)
                                    async def respond(self, txt, *args, **kwargs):
                                        await telethon_client.send_message(self.chat_id, txt)

                                mock_ev = MockEvent(chat_id, message)
                                asyncio.create_task(agent_instance.process_message(mock_ev, message))
                            else:
                                await telethon_client.send_message(chat_id, f"⏰ **Routine Reminder**:\n{message}")
                        except Exception as e:
                            logger.error(f"Failed to execute routine task {sid}: {e}")
        except Exception as e:
            logger.error(f"Error in RoutineSchedulerLoop: {e}")

    async def run(self):
        self._running = True
        logger.info("📅 Persistent Routine & Task Scheduler Loop active!")
        # Back-compat: poll every 15s and call tick.  When start_cron()
        # is wired, this run() is no longer called.
        while self._running:
            await asyncio.sleep(15)
            await self.tick()

