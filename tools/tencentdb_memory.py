"""tools/tencentdb_memory.py — Zara ↔ TencentDB-Agent-Memory bridge.

TencentDB-Agent-Memory (https://github.com/TencentCloud/TencentDB-Agent-Memory)
is a memory hub that exposes two read-only knowledge surfaces to agents:

  • LLM-Wiki   — uploaded docs auto-extracted into FTS5-searchable pages
  • Code-Graph — a `git clone`d repo indexed by symbol/file/call-edges

Both are accessed via the same two endpoints on the Knowledge Service
(default port 8421, API prefix /v3):

    POST /tools/list   { knowledge_id }      → list available tools + metadata
    POST /tools/call   { knowledge_id,       → execute one tool
                          tool_name, params }

Auth: an `x-tdai-service-id` header (no API key — the service ID is the
team/agent identity the upstream stores against the resource).

Rollout
-------
The whole bridge is env-gated. `ZARA_TENCENTDB_MEMORY=1` turns the skills
on; default is `0` (off). When off, every entry point returns
"[error] ZARA_TENCENTDB_MEMORY=0 — set to 1 to enable". This matches the
additive-rollout pattern used by ZARA_GATEWAY_PRIMARY, ZARA_CRON_PRIMARY,
ZARA_LANGGRAPH_PRIMARY, etc.

Env vars (all optional except none — none are required when the flag is off)
-------------------------------------------------------------------------
  ZARA_TENCENTDB_MEMORY      "0" (default) | "1"
  TENCENTDB_KNOWLEDGE_URL    default "http://localhost:8421/v3"
  TENCENTDB_SERVICE_ID       default "zara" — the upstream team/agent identity
  TENCENTDB_TIMEOUT          default "15"   — seconds per HTTP request

How a skill uses the bridge
---------------------------
The model can either (a) ask the gateway's `search_tools` for a tencentdb
skill and get a one-line description back, OR (b) be told by the system
prompt / tools.md that these exist and call them by name. The three
skills are intentionally long-tail (always_on=False) — they're power
tools, not everyday ones.

  tencentdb_list_tools(knowledge_id, kind="wiki"|"code-graph"|"any")
    → returns the upstream /tools/list payload (name, type, summary,
      tools[], status) so the model knows what's available.

  tencentdb_call_tool(knowledge_id, tool_name, params)
    → forwards to /tools/call and returns the result. `params` is a
      dict shaped per the upstream tool spec (see TencentDB docs).

  tencentdb_health()
    → GET /health on the upstream. Cheap connectivity probe; use this
      first if a call fails.

Why three skills, not one
-------------------------
A single "do everything" tool hides structure from the model. The
upstream API is a clean list-then-call pattern; mirroring it gives
gemma (Zara's primary orchestrator) two clean steps to follow and
makes failures diagnosable ("list succeeded but call failed: 404").
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------

# Public so other modules (main_v2, tests, gateway startup banner) can
# introspect without re-reading the env. The setter is the env var.
ZARA_TENCENTDB_MEMORY = os.environ.get("ZARA_TENCENTDB_MEMORY", "0") == "1"
TENCENTDB_KNOWLEDGE_URL = os.environ.get(
    "TENCENTDB_KNOWLEDGE_URL", "http://localhost:8421/v3").rstrip("/")
TENCENTDB_SERVICE_ID = os.environ.get("TENCENTDB_SERVICE_ID", "zara").strip()
TENCENTDB_TIMEOUT = float(os.environ.get("TENCENTDB_TIMEOUT", "15"))


def _disabled() -> str:
    """One-line error used by every entry point when the env flag is off.
    Phrased so the model tells Owner exactly what to do."""
    return ("[error] TencentDB-Agent-Memory bridge is OFF "
            "(ZARA_TENCENTDB_MEMORY=0). Set ZARA_TENCENTDB_MEMORY=1 in "
            "~/.agent_env + restart to enable, and make sure the upstream "
            "Knowledge Service is running on "
            f"{TENCENTDB_KNOWLEDGE_URL}.")


def _post(path: str, body: dict | None = None,
          timeout: float | None = None) -> dict:
    """POST JSON to the upstream Knowledge Service.

    `path` is the part after /v3, e.g. "tools/list". `body` may be None
    for GET-shaped endpoints (we still POST — that matches the upstream
    contract for /tools/list and /tools/call).

    Returns a dict on success. On HTTP / network errors returns a dict
    shaped like `{"_error": "...", "_status": N}` so the caller can pass
    it through verbatim — never raises (the LLM needs a string).
    """
    url = f"{TENCENTDB_KNOWLEDGE_URL}/{path.lstrip('/')}"
    payload = json.dumps(body or {}).encode("utf-8")
    req = Request(url, data=payload, method="POST", headers={
        "Content-Type": "application/json",
        "x-tdai-service-id": TENCENTDB_SERVICE_ID,
    })
    try:
        with urlopen(req, timeout=timeout or TENCENTDB_TIMEOUT) as r:
            raw = r.read().decode("utf-8", errors="replace")
    except HTTPError as e:
        # Read the upstream error body if any — it usually contains a
        # useful "unknown tool", "wiki not ready", etc.
        try:
            err_body = e.read().decode("utf-8", errors="replace")
        except Exception:
            err_body = ""
        return {"_error": f"HTTP {e.code} {e.reason}",
                "_status": e.code, "_body": err_body}
    except URLError as e:
        return {"_error": f"unreachable: {e.reason}", "_status": 0}
    except Exception as e:  # noqa: BLE001 — never break the agent loop
        return {"_error": f"{type(e).__name__}: {e}", "_status": 0}
    try:
        return json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        return {"_raw": raw}


def _get(path: str, timeout: float | None = None) -> dict:
    """GET-shaped call (only used by tencentdb_health — /health doesn't
    require the service-id header)."""
    url = f"{TENCENTDB_KNOWLEDGE_URL}/{path.lstrip('/')}"
    req = Request(url, method="GET")
    try:
        with urlopen(req, timeout=timeout or TENCENTDB_TIMEOUT) as r:
            raw = r.read().decode("utf-8", errors="replace")
        try:
            return json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            return {"_raw": raw}
    except HTTPError as e:
        return {"_error": f"HTTP {e.code} {e.reason}", "_status": e.code}
    except URLError as e:
        return {"_error": f"unreachable: {e.reason}", "_status": 0}
    except Exception as e:  # noqa: BLE001
        return {"_error": f"{type(e).__name__}: {e}", "_status": 0}


# ---------------------------------------------------------------------------
# entry points
# ---------------------------------------------------------------------------

def tencentdb_health_fn(args, *, ctx) -> str:
    """Probe the upstream TencentDB Knowledge Service.

    Use this FIRST when a tencentdb_* call fails — the upstream may be
    down, the URL may be wrong, or the docker stack may have died.
    Returns the upstream /health payload verbatim, plus our own
    connection details so the model can quote them to Owner.
    """
    if not ZARA_TENCENTDB_MEMORY:
        return _disabled()
    body = _get("health")
    if "_error" in body:
        return (f"[error] TencentDB upstream unreachable at "
                f"{TENCENTDB_KNOWLEDGE_URL} — {body['_error']} "
                f"(service_id={TENCENTDB_SERVICE_ID!r})")
    out = body if body else {"status": "ok"}
    out["_zara_url"] = TENCENTDB_KNOWLEDGE_URL
    out["_zara_service_id"] = TENCENTDB_SERVICE_ID
    return json.dumps(out, indent=2)


def tencentdb_list_tools_fn(args, *, ctx) -> str:
    """List the read-only tools available for one knowledge resource.

    Args:
      knowledge_id (str, REQUIRED) — the upstream resource id. Wiki ids
        look like `wiki_<something>`, code-graph ids like `cg_<something>`.
        You get these from your TencentDB Panel dashboard, not by guessing.

    The response includes: type (wiki | code-graph), name, summary,
    status (ready | indexing | failed), and a `tools` array with the
    tool names + JSON-Schema-shaped `params` so the model knows what
    each one accepts.
    """
    if not ZARA_TENCENTDB_MEMORY:
        return _disabled()
    kid = (args.get("knowledge_id") or "").strip()
    if not kid:
        return ("[error] knowledge_id is required. "
                "Get one from your TencentDB Panel dashboard — wiki ids "
                "look like 'wiki_<x>', code-graph ids like 'cg_<x>'.")
    body = _post("tools/list", {"knowledge_id": kid})
    if "_error" in body:
        return (f"[error] list failed for {kid!r}: {body['_error']} "
                f"(status={body.get('_status')}). Try tencentdb_health first.")
    return json.dumps(body, indent=2)


def tencentdb_call_tool_fn(args, *, ctx) -> str:
    """Execute one tool on a knowledge resource. Two-step pattern:

      1. tencentdb_list_tools(knowledge_id=X)  → see tool names + schemas
      2. tencentdb_call_tool(knowledge_id=X, tool_name='search',
                              params={'query': 'auth'})  → get results

    Args:
      knowledge_id (str, REQUIRED) — same id from the list call.
      tool_name    (str, REQUIRED) — exactly the `name` from the list
                                      response (case-sensitive).
      params       (dict, REQUIRED) — per the schema in the list response.
                                       For wiki: search needs {query, limit};
                                       read_page needs {refs: [...]}; etc.
                                       For code-graph: search needs {query};
                                       explore needs {query, maxFiles}; etc.

    Returns the upstream payload verbatim. When the wiki/code-graph is
    still indexing, the upstream returns an empty result — pass that
    through honestly, don't pretend success.
    """
    if not ZARA_TENCENTDB_MEMORY:
        return _disabled()
    kid = (args.get("knowledge_id") or "").strip()
    tool = (args.get("tool_name") or "").strip()
    params = args.get("params") or {}
    if not kid or not tool:
        return "[error] knowledge_id and tool_name are required."
    if not isinstance(params, dict):
        return f"[error] params must be a dict, got {type(params).__name__}"
    body = _post("tools/call",
                 {"knowledge_id": kid, "tool_name": tool, "params": params})
    if "_error" in body:
        return (f"[error] call failed ({kid!r}.{tool}): {body['_error']} "
                f"(status={body.get('_status')}). If status=403, the "
                "tool_name is wrong — re-run tencentdb_list_tools. If "
                "status=404, the knowledge_id is wrong.")
    return json.dumps(body, indent=2)