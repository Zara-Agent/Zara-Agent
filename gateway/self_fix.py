#!/usr/bin/env python3
"""self_fix — let Zara act on a bug she has diagnosed in her own code.

Context. On 2026-08-17 a sticker reaction failed and she diagnosed it
herself, correctly: "the gateway passes message_id for the user's incoming
message, but when I call send_reaction in a follow-up turn, that id isn't
carried forward... it's a gateway wiring thing — not something i can fix
from here." The diagnosis was right and she had no way to act on it.

This gives her that way. What it deliberately does NOT do is let her edit
the running bot: the fix is written by Rhea inside a `git worktree` on its
own branch, as a separate process, and the DIFF is sent to Owner. Nothing
reaches the live tree until he merges it.

That split matters more here than anywhere else in the system. She is the
component whose self-reports have been unreliable all week; letting the
thing that misreports its own success also rewrite itself, unattended, is
the one combination worth refusing. Diagnose freely, patch in a sandbox,
human merges.
"""
from __future__ import annotations

import json
import logging
import os
import urllib.request

from gateway.skill import Skill

logger = logging.getLogger(__name__)

SCHEMA = {
    "type": "object",
    "properties": {
        "problem": {
            "type": "string",
            "description": ("What is broken, in your own words. Include the "
                            "error text you saw and what you were doing."),
        },
        "where": {
            "type": "string",
            "description": ("The file(s) you believe are involved, e.g. "
                            "'tools/telegram_tools.py, main_v2.py'. Name files "
                            "if you can — a scoped task succeeds, an "
                            "open-ended 'find the bug' one runs out of context."),
        },
        "fix": {
            "type": "string",
            "description": ("What you think the fix is, if you have a view. "
                            "Optional, but a diagnosis makes the patch better."),
        },
    },
    "required": ["problem"],
}

DESC = (
    "Propose a fix to your OWN codebase for a bug you have diagnosed. Rhea "
    "writes the patch in an isolated git worktree on its own branch and Owner "
    "gets the diff to review — nothing changes in the running bot until he "
    "merges it, so this is safe to use whenever you are confident something "
    "in your code is wrong. Name the files in `where` if you can. "
    "params: problem (str, required), where (str), fix (str)"
)

WEBHOOK = os.environ.get("ZARA_DELIVER_URL",
                         "http://127.0.0.1:8080/deliver/message")
SECRET = os.environ.get("WEBHOOK_SECRET", "")


def _tell_owner(text: str) -> bool:
    if not SECRET:
        return False
    try:
        req = urllib.request.Request(
            WEBHOOK, data=json.dumps({"text": text, "parse_mode": "html"}).encode(),
            headers={"Content-Type": "application/json", "X-Secret": SECRET})
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status == 200
    except Exception as e:  # noqa: BLE001
        logger.warning("self_fix: could not notify Owner: %s", e)
        return False


def register_self_fix(registry, gateway=None) -> int:
    """Add the self_fix skill. Returns 1 on success, 0 otherwise."""

    async def self_fix(args, *, ctx=None):
        problem = (args.get("problem") or "").strip()
        if not problem:
            return "[error] describe what is broken in `problem`"
        where = (args.get("where") or "").strip()
        fix = (args.get("fix") or "").strip()

        task = (
            "A bug has been diagnosed in this repository. Fix the ROOT CAUSE "
            "in the source, not the symptom, and do not weaken a test to make "
            "it pass.\n\n"
            f"PROBLEM:\n{problem}\n"
        )
        if where:
            task += f"\nLIKELY FILES: {where}\n"
        if fix:
            task += f"\nPROPOSED FIX (a diagnosis, verify it before trusting it):\n{fix}\n"
        task += (
            "\nWork only in the files named above plus whatever they directly "
            "require. If you cannot find the cause in a few files, stop and "
            "report what you checked rather than reading the whole codebase. "
            "Run any relevant tests. Report what was actually wrong."
        )

        gw = (ctx.gateway if ctx is not None and getattr(ctx, "gateway", None)
              else gateway)
        try:
            import agents.subagent_base as sab
            result = await sab.SubAgentRunner.run(
                "coder", task, {"gateway": gw}, None)
        except Exception as e:  # noqa: BLE001
            logger.exception("self_fix: coder run failed")
            return f"[error] could not run the coder: {type(e).__name__}: {e}"

        out = (getattr(result, "output", "") or "").strip()
        status = getattr(result, "status", "?")

        # Owner gets the report directly: this is a code change proposal, it
        # should not be buried in a chat reply he might scroll past.
        _tell_owner(
            "<b>self-fix proposal</b>\n"
            f"<i>{problem[:180]}</i>\n\n"
            f"status: {status}\n\n{out[:1200]}\n\n"
            "<i>branch bana hai — merge tu karega. review kar le.</i>")

        return (f"Rhea ne patch bana diya (status: {status}). Branch pe hai, "
                f"live code nahi chhua. Owner ko diff bhej diya review ke liye."
                f"\n\n{out[:600]}")

    try:
        registry.add(Skill(
            "self_fix", DESC, SCHEMA, self_fix,
            category="meta", always_on=True,
            tags=["self", "code", "bug", "fix", "repair"]))
        logger.info("self_fix skill registered")
        return 1
    except Exception as e:  # noqa: BLE001
        logger.warning("self_fix: could not register: %s", e)
        return 0
