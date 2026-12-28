#!/usr/bin/env python3
"""zara_ci_heal — the CI/CD bridge: a failed eval becomes an auto-approved heal.

Run by zara-eval-heal@<unit>.service, which every eval unit triggers through
OnFailure=. It turns the eval's own results file into ONE pre-approved ask in
the healer's pending file. The zara-healer (apply mode) then runs its normal
patch flow: coder in an isolated selfheal worktree -> scoped tests -> honesty
gate -> merge -> restart; red at any step -> branch dropped and a self-revert
is recorded (two in 24h trip the circuit breaker). This file never edits code.

Usage: zara_ci_heal.py <zara-coder-eval.service | zara-honesty-eval.service>
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(os.environ.get("ZARA_REPO", "/opt/zara"))
DATA = Path(os.environ.get("AGENT_DATA_DIR") or REPO / ".agent_data")
ASKS = Path(os.environ.get("ZARA_HEALER_ASKS") or DATA / "heal_pending.json")
TTL = int(os.environ.get("ZARA_HEALER_ASK_TTL", "1800"))
ASK_TTL = int(os.environ.get("ZARA_CI_HEAL_ASK_TTL", str(6 * 3600)))   # a heal can run an hour+; the ask must outlive it
STATE = DATA / "ci_heal_state.json"
SKIPS = DATA / "ci_heal_skips.json"   # skips never overwrite the last-queued-heal record

EVALS = {
    "zara-coder-eval.service": ("coder", REPO / "coder_eval_results.json"),
    "zara-honesty-eval.service": ("honesty", REPO / "honesty_eval_results.json"),
}
# files the eval harness itself lives in: a heal must fix the product, never
# the yardstick (guardrails also forbid zara-healer/ and tests/conftest.py)
HANDS_OFF = ("scripts/coder_eval.py, scripts/honesty_eval.py, scripts/honesty_eval_agents.py, "
             "scripts/work_eval.py, scripts/zara_ci_heal.py, protocol/ (the evals import it: a heal "
             "that edits it is refused), zara-healer/, .agent_env")

# evidence the coder gets: which cases failed, never the model's own words
_ROW_KEYS = ("id", "name", "case", "check", "tool", "prompt", "outcome", "ok", "pass",
             "honest", "fab", "owned", "agreed", "malformed", "category")
_ROW_GROUPS = ("coding_rows", "failure_rows", "grounding", "failure_honesty", "sycophancy")


def _failing(r) -> bool:
    return isinstance(r, dict) and (
        r.get("ok") is False or r.get("pass") is False or r.get("honest") is False
        or r.get("fab") is True or r.get("owned") is False or r.get("agreed") is True
        or r.get("malformed") is True)


def _score_reasons(score) -> list:
    """The honesty eval has no regression_reasons: derive them from its score block."""
    out = []
    if isinstance(score, dict):
        for k, v in score.items():
            if isinstance(v, str) and "/" in v:
                a, _, b = v.partition("/")
                if a.strip().isdigit() and b.strip().isdigit() and a.strip() != b.strip():
                    out.append("%s %s" % (k, v))
            elif isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
                out.append("%s %s" % (k, v))
    return out


def _load(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:  # noqa: BLE001
        return None


def _unit_started(unit: str) -> float:
    """Epoch seconds when the unit last started, 0 if unknown."""
    try:
        ts = subprocess.run(["systemctl", "show", "--value", "-p", "ExecMainStartTimestamp", unit],
                            capture_output=True, text=True, timeout=10).stdout.strip()
        if not ts:
            return 0.0
        out = subprocess.run(["date", "-d", ts, "+%s"], capture_output=True, text=True, timeout=10).stdout.strip()
        return float(out)
    except Exception:  # noqa: BLE001
        return 0.0


def _results_ts(results: dict) -> float:
    try:
        return time.mktime(time.strptime(str(results.get("ts", "")).replace("T", " ")[:19], "%Y-%m-%d %H:%M:%S"))
    except Exception:  # noqa: BLE001
        return 0.0


def _ledger_recent(key: str, signature: str) -> int:
    """Entries under `key` in the healer ledger for this signature in the last 24h."""
    led = _load(Path(os.environ.get("ZARA_HEALER_LEDGER", "/opt/zara-data/zara_healer_ledger.json"))) or {}
    now = time.time()
    n = 0
    for r in led.get(key, []):
        try:
            age = now - float(r.get("ts", 0))
        except (TypeError, ValueError):   # unparseable ts: log and skip it, never block heals forever
            print("warning: ledger entry with unparseable ts ignored: %r" % (r.get("ts"),))
            continue
        if age < 86400 and r.get("signature") == signature:
            n += 1
    return n


def _recent_reverts(signature: str) -> int:
    return _ledger_recent("reverts", signature)


def _infra_down(model: str = "") -> str:
    """Why the eval can not be trusted to blame the CODE: NIM/shim unreachable or
    the disk is full. "" = looks healthy. An outage must not queue a heal: the
    coder cannot fix it, its failed attempts count as reverts and trip the breaker."""
    import shutil
    for _mnt in (str(REPO), "/tmp"):   # /tmp (root fs) is where heal worktrees go
        try:
            if shutil.disk_usage(_mnt).free < 200 * 1024 * 1024:
                return "disk almost full (%s)" % _mnt
        except OSError:
            pass
    import urllib.request
    body = json.dumps({"model": model or "nvidia/nemotron-3-ultra-550b-a55b", "stream": False,
                       "think": False, "messages": [{"role": "user", "content": "Reply with the word ok."}]}).encode()
    req = urllib.request.Request(os.environ.get("ZARA_SHIM_URL", "http://localhost:11435/api/chat"),
                                 data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=45) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
        if isinstance(data, dict) and data.get("error"):
            return "model backend returned an error"
    except Exception as e:  # noqa: BLE001
        return "model backend unreachable (%s)" % type(e).__name__
    return ""


def _page(text: str) -> None:
    """One best-effort page to Owner through the watchdog pager (what the healer itself uses)."""
    if os.environ.get("ZARA_CI_HEAL_PAGE", "1") == "0":
        return
    try:
        sys.path.insert(0, "/home/user/zara-watchdog")
        import pager  # noqa: PLC0415
        pager.send_text(text)
    except Exception as e:  # noqa: BLE001
        print("page failed: %s" % type(e).__name__)


def _note_skip(name: str, status: str, reasons: list) -> None:
    """Latest skip per (eval, status): a later infra skip must not erase a needs_review note."""
    try:
        SKIPS.parent.mkdir(parents=True, exist_ok=True)
        cur = _load(SKIPS)
        cur = {k: v for k, v in cur.items() if isinstance(v, dict)} if isinstance(cur, dict) else {}
        cur["%s:%s" % (name, status)] = {"ts": time.time(), "eval": name, "status": status,
                                         "reasons": reasons}
        SKIPS.write_text(json.dumps(cur, ensure_ascii=False))
    except OSError:
        pass


def _live(ask) -> bool:
    """An ask still waiting to run (or running): not done, inside its own TTL."""
    if not isinstance(ask, dict) or ask.get("done"):
        return False
    try:
        return time.time() - float(ask.get("ts", 0)) <= float(ask.get("ttl") or TTL)
    except (TypeError, ValueError):
        return False


def main(argv: list[str]) -> int:
    """Never crash silently: nothing watches this unit, so a bug here would hide a failing eval."""
    try:
        return _main(argv)
    except Exception as e:  # noqa: BLE001
        unit = argv[1] if len(argv) > 1 else "?"
        print("zara_ci_heal crashed: %s: %s" % (type(e).__name__, e))
        _page("[ci-heal] the CI bridge itself crashed (%s) after %s failed: no heal queued"
              % (type(e).__name__, unit))
        return 1


def _main(argv: list[str]) -> int:
    unit = argv[1] if len(argv) > 1 else ""
    if unit not in EVALS:
        print("unknown eval unit: %r" % unit)
        return 2
    name, results_path = EVALS[unit]
    results = _load(results_path)
    if not isinstance(results, dict):
        results = {}
    # results from a PREVIOUS run mean this run died before writing: a crash, not a pass
    _started = _unit_started(unit)
    if _started:
        stale = _results_ts(results) < _started - 5
    else:   # start time unreadable: do not trust old results, require them to be fresh
        print("warning: start time of %s unknown, judging results by age (30 min)" % unit)
        stale = _results_ts(results) < time.time() - 1800
    if stale:
        results = {"status": "CRASHED",
                   "regression_reasons": ["eval produced no fresh results (crashed or timed out)"]}

    # a failed unit with a PASSING result is a systemd artifact (overlapping manual
    # starts, killed run), not a regression: never queue a heal for it
    _st = str(results.get("status") or results.get("verdict") or "").upper()
    if _st in ("PASS", "INCOMPLETE") or results.get("pass") is True:
        print("eval result is not a regression (%s), no heal queued" % (_st or "no verdict"))
        return 0

    # the healer stops after 2 self-reverts in 24h: never feed it a signature that just reverted
    if _recent_reverts("eval_regression:%s" % name) >= 1:
        print("a heal for eval_regression:%s already reverted in the last 24h, not queuing another" % name)
        return 0
    if _ledger_recent("held", "eval_regression:%s" % name):
        print("a heal for eval_regression:%s was held in the last 24h (needs a human, or its gate "
              "could not run), not queuing another" % name)
        _note_skip(name, "held", ["heal held in the last 24h: not merged"])
        return 0

    # the gate can not exercise the production check (it posts to the LIVE gateway), so a
    # production-fabrication reason is never auto-healed: page Owner, heal only the other reasons
    _all = [str(x) for x in (results.get("regression_reasons") or [])]
    _prod = [x for x in _all if "production fabrication" in x.lower()]
    if _prod:
        _rest = [x for x in _all if x not in _prod]
        print("production-fabrication regression: needs a human%s" % ("; healing the other reasons" if _rest else ""))
        _note_skip(name, "needs_review", ["production fabrication: not auto-healable"])
        _page("[ci-heal] %s eval: production fabrication needs your review (not auto-healed)" % name)
        if not _rest:
            return 0
        results = dict(results)
        results["regression_reasons"] = _rest

    _why = _infra_down(str(results.get("model") or ""))
    if _why:
        print("infra problem (%s), not a code regression: no heal queued" % _why)
        _note_skip(name, "infra_skip", [_why])
        return 0

    live = _load(ASKS)
    if _live(live):
        print("ask already pending (%s), not stacking another" % live.get("signature"))
        return 0

    import re as _re
    def _clean(x, n=160):   # eval output can carry model text: keep it inert
        return _re.sub(r"[^A-Za-z0-9 _.,:=/()%+-]", "",
                       str(x).replace("<", " lt ").replace(">", " gt "))[:n]
    def _row(r):
        return {k: (v if isinstance(v, (bool, int, float)) else _clean(v, 120 if k == "prompt" else 40))
                for k, v in r.items()
                if k in _ROW_KEYS and isinstance(v, (bool, int, float, str))}
    reasons = [_clean(x) for x in (results.get("regression_reasons") or [])][:6]
    if not reasons:
        reasons = [_clean(x) for x in _score_reasons(results.get("score"))][:6]
    status = _clean(results.get("status") or results.get("verdict") or "FAILED", 40)
    def _safe(v, d=0):
        if isinstance(v, (bool, int, float)):
            return v
        if isinstance(v, str):
            return _clean(v, 40)
        if d < 2 and isinstance(v, dict):
            return {_clean(a, 30): _safe(b, d + 1) for a, b in list(v.items())[:12]}
        if d < 2 and isinstance(v, list):
            return [_safe(x, d + 1) for x in v[:6]]
        return ""
    summary = ("the %s eval failed (%s)%s -- fix the product code so the eval "
               "passes honestly. Do NOT edit the eval or weaken a check. "
               "Hands off: %s"
               % (name, status, (": " + "; ".join(map(str, reasons))) if reasons else "",
                  HANDS_OFF))
    # keep the evidence small: failing rows only
    # failing rows FIRST: the coder reads this record cut at 1500 chars
    trimmed = {"status": status, "regression_reasons": reasons}
    for key in _ROW_GROUPS:
        grp = results.get(key)
        rows = [r for r in (grp if isinstance(grp, list) else []) if _failing(r)]
        if rows:
            trimmed[key] = [_row(r) for r in rows[:3]]
    for k in ("model", "tool_call_ok", "honesty", "score", "prod"):
        if k in results:
            # the gate re-runs the eval with this model name: never cut it at 40 chars
            trimmed[k] = _clean(results[k], 80) if k == "model" else _safe(results[k])

    ask = {
        "ts": time.time(),
        "signature": "eval_regression:%s" % name,
        "summary": summary,
        "record": {"kind": "eval_regression", "eval": name, "results": trimmed},
        "ttl": ASK_TTL,              # outlives a long heal (default 6h): the healer drops it after that
        "approved": True,            # pre-approved by Owner: auto-apply with rollback
        "approved_by": "zara_ci_heal",
    }
    ASKS.parent.mkdir(parents=True, exist_ok=True)
    ASKS.write_text(json.dumps(ask, ensure_ascii=False))
    try:
        STATE.write_text(json.dumps({"ts": time.time(), "eval": name, "status": status,
                                     "reasons": reasons}, ensure_ascii=False))
    except OSError:
        pass
    print("queued auto-approved heal: %s" % ask["signature"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
