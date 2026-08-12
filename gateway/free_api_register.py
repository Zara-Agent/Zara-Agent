"""free_api_register.py — (re-)register all free_api SPECs into a registry.

Used by the sentinel consumer (gateway/sentinel_consume.py) so a newly added
SPEC goes live with no restart. `registry.add()` replaces an existing skill of
the same name, so re-running is safe.

Critical: we `importlib.reload(tools.free_api)` before reading SPECS, so a SPEC
added to the file AFTER the gateway booted is picked up — that's the whole point
of no-restart live adoption. Without the reload, the running process's cached
SPECS list would be stale and new SPECs would never appear until a restart.

See ~/docs/superpowers/specs/2026-08-12-zara-sentinel-design.md.
"""
from __future__ import annotations
import importlib, logging
from gateway.skill import Skill

logger = logging.getLogger(__name__)


def register_free_api_specs(registry) -> int:
    """Reload tools.free_api, then (re-)register every SPEC. Returns count added."""
    try:
        import tools.free_api as _fa
        _fa = importlib.reload(_fa)
    except Exception as e:
        logger.warning("free_api_register: reload tools.free_api failed: %s", e)
        return 0
    SPECS, build_skill = _fa.SPECS, _fa.build_skill
    n = 0
    for spec in SPECS:
        try:
            fn, schema = build_skill(spec)
            registry.add(Skill(
                spec["name"], spec["description"], schema, fn,
                category=spec.get("category", "general"),
                always_on=spec.get("always_on", False),
                tags=spec.get("tags", [])))
            n += 1
        except Exception as e:
            logger.warning("free_api_register: spec %r failed: %s", spec.get("name"), e)
    return n