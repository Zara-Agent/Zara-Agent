"""sentinel_consume.py — gateway-side consumer for the zara-sentinel ledger.

Called at turn-start (gateway/agent_loop.py). Reads unconsumed entries from
changes.jsonl, live-adopts skills, builds a bounded "this happened" block to
prepend to the user turn, and marks entries consumed. Kill switch: ZARA_SENTINEL=0.

This module never watches files and never talks to n8n. The ledger is the only
contract. See ~/docs/superpowers/specs/2026-08-12-zara-sentinel-design.md.
"""
from __future__ import annotations
import importlib, json, logging, os

logger = logging.getLogger(__name__)
DEFAULT_LEDGER = os.path.expanduser("~/zara/files/.runtime/changes.jsonl")
MAX_LINES = 5
HEADER = ("[Internal context: code/skill/config changes landed since your last turn. These are for YOU, not to quote back. If one is worth mentioning to Owner, say it in your own words as one short human line (like 'got a new skill for X' or 'fixed the thing breaking Y') and ONLY if it is relevant to what he asked. NEVER list file paths, NEVER write 'files updated:' or a bullet-point dev log, NEVER use em-dashes. Then answer his message.]")

# classes that are report-only (no live adoption)
_REPORT_ONLY = {"code_edit", "config_edit", "prompt_edit", "bootstrap_fact",
                "upstream_release", "upstream_commit", "code_break"}


def _read_unconsumed(ledger_path: str) -> list[dict]:
    try:
        lines = open(ledger_path, encoding="utf-8").read().splitlines()
    except OSError:
        return []
    out = []
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        try:
            e = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if not e.get("consumed"):
            out.append(e)
    return out


def _mark_consumed(ledger_path: str, ids: set) -> None:
    """Rewrite the ledger with the given ids flagged consumed. Idempotent."""
    try:
        lines = open(ledger_path, encoding="utf-8").read().splitlines()
    except OSError:
        return
    rewritten = []
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        try:
            e = json.loads(ln)
        except json.JSONDecodeError:
            rewritten.append(ln)
            continue
        if e.get("id") in ids:
            e["consumed"] = True
        rewritten.append(json.dumps(e, ensure_ascii=False))
    with open(ledger_path, "w", encoding="utf-8") as f:
        f.write("\n".join(rewritten) + ("\n" if rewritten else ""))


def _adopt(registry, entries: list[dict]) -> None:
    """Live-adopt skills from ledger entries. Report-only classes are no-ops."""
    if registry is None:
        return
    for e in entries:
        cls = e.get("class")
        try:
            if cls == "free_api_spec":
                from gateway.free_api_register import register_free_api_specs
                n = register_free_api_specs(registry)
                logger.info("sentinel_consume: re-registered %d free_api specs", n)
            elif cls in ("new_skill", "edited_skill") and e.get("path"):
                rel = e["path"]
                if rel.startswith("tools/") and rel.endswith("_skill.py"):
                    mod_name = rel[:-3].replace("/", ".")  # tools.<x>_skill
                    try:
                        mod = importlib.import_module(mod_name)
                        mod = importlib.reload(mod)
                        build = getattr(mod, "build_skill", None)
                        if build is not None:
                            registry.add(build())
                            logger.info("sentinel_consume: live-adopted %s", mod_name)
                    except Exception as ex:
                        logger.warning("sentinel_consume: re-import %s failed: %s", mod_name, ex)
            # else: report-only — no adoption
        except Exception as ex:
            logger.warning("sentinel_consume: adopt entry %s failed: %s", e.get("id"), ex)


def consume_changes(registry, ledger_path: str = None) -> str:
    """Read unconsumed ledger entries, adopt skills, return the injection block.
    Returns '' (no block) if there are no entries or the kill-switch is set.
    On adoption failure: returns '' and leaves entries unconsumed (retry next turn)."""
    if os.environ.get("ZARA_SENTINEL", "1") == "0":
        return ""
    ledger_path = ledger_path or os.environ.get("ZARA_SENTINEL_LEDGER", DEFAULT_LEDGER)
    entries = _read_unconsumed(ledger_path)
    if not entries:
        return ""
    try:
        _adopt(registry, entries)
    except Exception as e:
        logger.warning("sentinel_consume: adoption failed (retry next turn): %s", e)
        return ""
    ids = {e.get("id") for e in entries if e.get("id")}
    _mark_consumed(ledger_path, ids)
    reports = [e.get("report", str(e)) for e in entries]
    if len(reports) <= MAX_LINES:
        body = "\n".join(f"- {r}" for r in reports)
    else:
        body = "\n".join(f"- {r}" for r in reports[:MAX_LINES])
        body += f'\n- …and {len(reports) - MAX_LINES} earlier changes (say "earlier X changes came in" if he asks).'
    return f"{HEADER}\n{body}"