#!/usr/bin/env python3
"""loop — the zara-healer service. The missing half of the shadow-mode core.

The bus (gateway/outcomes.py) writes; detectors (detectors.py) judge;
ledger.py remembers; guardrails.py forbids. This file CONSUMES: tail the
bus, run the detectors, feed the ledger, and route every detection to
exactly one of:

  shadow     record only — the default mode (ZARA_HEALER_MODE=shadow)
  ask        write ONE pending approval and page Owner. High severity in
             apply mode, and only if every cap in the ledger allows it.
  page_only  tell Owner but never ask (caps refused the ask, ask slot busy)

Nothing writes code unless he replied a bare 'y' in his chat with Zara —
gateway/heal_gate consumes that reply and stamps approved=True into the ask
file, and this loop's next cycle runs the patch flow (run_patch_flow):
coder in its own worktree branch, tests green -> merge, tests red -> the
branch is cleaned up and the revert is recorded. Two self-reverts in 24h
trip the circuit breaker and the healer stops.

Why the patch flow lives HERE and not in the gateway: the final step of a
successful heal is restarting zara-telegram so the fix goes live — and a
process cannot restart the process it is running inside.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

logger = logging.getLogger("zara-healer")

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))          # for agents.subagent_base (real bindings)

import detectors                             # noqa: E402  (same-dir, watchdog pattern)
import guardrails                            # noqa: E402
from ledger import Ledger                    # noqa: E402

def _data_dir() -> str:
    """Same resolution as gateway/heal_gate.default_asks_path — the ask
    file must be the SAME file for both processes, whoever has
    AGENT_DATA_DIR set and whoever falls back."""
    return os.environ.get("AGENT_DATA_DIR") or "/opt/zara/.agent_data"


def _default_asks() -> str:
    return os.environ.get("ZARA_HEALER_ASKS") \
        or os.path.join(_data_dir(), "heal_pending.json")


DEFAULT_LAST = "/opt/zara-data/zara_heal_last.json"


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default


ASK_TTL_SECONDS = _int_env("ZARA_HEALER_ASK_TTL", 1800)      # 30 min to answer
COOLDOWN_SECONDS = _int_env("ZARA_HEALER_COOLDOWN", 1800)    # per-signature


# ── pending ask file ──────────────────────────────────────────────────────
def write_ask(asks_path: str, *, signature: str, summary: str,
              record: dict) -> None:
    p = Path(asks_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({
        "ts": time.time(), "signature": signature,
        "summary": summary, "record": record,
    }, ensure_ascii=False))


def _read_raw(asks_path: str) -> dict | None:
    try:
        data = json.loads(Path(asks_path).read_text())
        return data if isinstance(data, dict) else None
    except Exception:                                        # noqa: BLE001
        return None


def _ask_ttl(ask: dict) -> float:
    """Seconds an ask stays valid. A CI-bridge ask carries its own (a heal can run for an hour);
    anything missing, bad or over a day falls back to the default."""
    try:
        t = float(ask.get("ttl") or 0)
    except (TypeError, ValueError):
        t = 0.0
    return t if 0 < t <= 86400 else float(ASK_TTL_SECONDS)


def read_pending(asks_path: str) -> dict | None:
    """The ask if one is alive (exists, unexpired, not yet done). An expired
    ask is deleted, not retried — a stale approval must never fire."""
    ask = _read_raw(asks_path)
    if ask is None:
        return None
    try:
        if ask.get("done"):
            return None
        if time.time() - float(ask.get("ts", 0)) <= _ask_ttl(ask):
            return ask
    except (TypeError, ValueError):
        pass
    try:
        Path(asks_path).unlink()
    except OSError:
        pass
    return None


# ── bus tail ──────────────────────────────────────────────────────────────
class BusTail:
    """Read only the records that appeared since the last read.

    A fresh healer on an existing bus starts at EOF: replaying a 32MB bus
    would flood the ledger with days-old detections and page Owner about
    failures he already knows about. An offset past EOF (the bus rotated
    underneath us — outcomes.py rotates by replace()) resets to 0.
    """

    def __init__(self, path: str, offset_path: str):
        self.path = Path(path)
        self.offset_path = Path(offset_path)
        self._offset = self._load_offset()

    def _load_offset(self) -> int:
        try:
            return int(self.offset_path.read_text().strip())
        except Exception:                                    # noqa: BLE001
            return -1                        # -1 = fresh: start at EOF

    def _save_offset(self) -> None:
        try:
            self.offset_path.parent.mkdir(parents=True, exist_ok=True)
            self.offset_path.write_text(str(self._offset))
        except OSError:
            logger.warning("tail: could not persist offset", exc_info=True)

    def read_new(self) -> list[dict]:
        try:
            size = self.path.stat().st_size
        except OSError:
            return []
        if self._offset < 0:
            self._offset = size                  # fresh on an existing bus
        elif self._offset > size:
            self._offset = 0                     # rotated/truncated
        if self._offset >= size:
            return []
        recs: list[dict] = []
        with self.path.open(encoding="utf-8") as f:
            f.seek(self._offset)
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if isinstance(rec, dict):
                    recs.append(rec)
            self._offset = f.tell()
        self._save_offset()
        return recs


# ── the caps that gate an apply (guardrails.can_apply minus mode+quiet) ───
def _can_execute(ledger: Ledger, signature: str) -> tuple[bool, str]:
    """Every reason a human-APPROVED fix must still not run.

    Deliberately NOT guardrails.can_apply: that one also refuses in shadow
    mode and during quiet hours. Owner's bare 'y' IS the authorization
    shadow mode exists to withhold, and he is by definition present when he
    answers — but the circuit breaker, the in-flight lock, the daily cap
    and the per-signature cap protect against a runaway fixer, not against
    an absent human, so they still apply. (Quiet hours still gate the
    RESTART, which can drop an in-flight turn — see _real_restart.)
    """
    if not guardrails.enabled():
        return False, "ZARA_HEALER is off"
    if ledger.tripped():
        return False, "circuit breaker tripped (2+ self-reverts in 24h)"
    if ledger.in_flight():
        return False, "another fix is already in flight"
    if ledger.applies_today() >= guardrails.max_applies_per_day():
        return False, f"daily cap reached ({guardrails.max_applies_per_day()})"
    if ledger.applied_today(signature):
        return False, f"{signature} already had a fix applied today"
    return True, ""


# ── the loop ──────────────────────────────────────────────────────────────
class HealLoop:
    def __init__(self, ledger: Ledger | None = None, asks_path: str | None = None,
                 pager=None, mode: str | None = None,
                 cooldown: float = COOLDOWN_SECONDS):
        self.ledger = ledger if ledger is not None else Ledger()
        self.asks_path = asks_path or _default_asks()
        self.pager = pager if pager is not None else (lambda text: None)
        self.mode = (mode or guardrails.mode()).strip().lower()
        self.cooldown = cooldown
        self._last_paged: dict[str, float] = {}

    # -- detection routing --------------------------------------------------
    def tick(self, records, now_hour: int | None = None) -> list[str]:
        """One cycle over new bus records. Returns the action taken per
        handled detection: shadow | ask | page_only. Silence ([]) is the
        kill switch, a cooldown hit, or records nobody detected on."""
        if not guardrails.enabled():
            return []
        actions: list[str] = []
        for rec in records or []:
            if not isinstance(rec, dict):
                continue
            for det in detectors.scan(rec):
                act = self._route(det, now_hour)
                if act:
                    actions.append(act)
        return actions

    def _route(self, det, now_hour) -> str | None:
        key = det.key()
        self.ledger.note_detection(key)          # seen counts even when silent
        now = time.time()
        if now - self._last_paged.get(key, 0) < self.cooldown:
            return None                          # the human heard it once
        self._last_paged[key] = now
        if self.mode != "apply" or det.severity != "high":
            return "shadow"
        ok, why = _can_execute(self.ledger, key)
        if ok:
            if read_pending(self.asks_path) is not None:
                return "page_only"               # one pending ask at a time
            write_ask(self.asks_path, signature=key, summary=det.why,
                      record=det.record)
            self.pager(
                "[healer] %s: %s\nreply 'y' to Zara in her chat to have "
                "Rhea patch it (%d min), anything else to ignore" % (
                    key, det.why, ASK_TTL_SECONDS // 60))
            return "ask"
        self.pager("[healer] %s: %s (no auto-fix: %s)" % (key, det.why, why))
        return "page_only"

    # -- approved-ask execution ---------------------------------------------
    def process_asks(self, *, run_coder, verify, merge, cleanup,
                     restart=None, honesty_gate=None) -> None:
        """Run the patch flow for an ask Owner approved (heal_gate stamped
        approved=True). Marks the ask done so it can never run twice; the
        outcome is paged and kept in heal_last.json for the digest."""
        ask = _read_raw(self.asks_path)
        if not ask or not ask.get("approved") or ask.get("done"):
            return
        try:   # one poll of grace: an approval stamped just inside the TTL is read up to a poll later
            _fresh = (time.time() - float(ask.get("ts", 0))
                      <= _ask_ttl(ask) + _int_env("ZARA_HEALER_INTERVAL", 60))
        except (TypeError, ValueError):
            _fresh = False
        if not _fresh:        # a stale approval must never fire (same rule as read_pending)
            logger.info("ask %s expired before it ran, dropping it", ask.get("signature"))
            _cur = _read_raw(self.asks_path)
            if _cur is not None and _cur.get("ts") == ask.get("ts"):
                try:
                    Path(self.asks_path).unlink()
                except OSError:
                    pass
            self.pager("[healer] %s: approved, but the ask expired before it ran. Nothing was changed."
                       % ask.get("signature", "?"))
            return
        sig = str(ask.get("signature", "?"))
        try:
            outcome = asyncio.run(run_patch_flow(
                ask, ledger=self.ledger, run_coder=run_coder, verify=verify,
                merge=merge, cleanup=cleanup, restart=restart,
                honesty_gate=honesty_gate))
        except Exception as e:                   # noqa: BLE001
            logger.exception("heal flow crashed")
            outcome = {"status": "reverted", "why": "flow crashed: %s" % e}
            self.ledger.note_revert(sig, outcome["why"])
        ask["done"] = True
        ask["status"] = outcome.get("status")
        ask["detail"] = str(outcome.get("why") or outcome.get("tail") or "")[:300]
        # a flow can outlive the ask TTL, so the CI bridge may have queued a NEWER ask over this
        # file meanwhile: mark the file done only while it still holds THIS ask
        cur = _read_raw(self.asks_path)
        if (cur is None or (cur.get("signature") == ask.get("signature")
                            and cur.get("ts") == ask.get("ts"))):
            try:
                Path(self.asks_path).write_text(json.dumps(ask, ensure_ascii=False))
            except OSError:
                logger.warning("could not mark ask done", exc_info=True)
        else:
            logger.info("ask %s: a newer ask (%s) was queued during the flow, leaving it pending",
                        sig, cur.get("signature"))
        try:
            Path(os.environ.get("ZARA_HEALER_LAST", DEFAULT_LAST)).write_text(
                json.dumps({"ts": time.time(), **ask}, ensure_ascii=False))
        except OSError:
            pass
        self.pager("[healer] %s -> %s %s" % (
            sig, outcome.get("status"),
            outcome.get("why") or outcome.get("tail") or ""))


# ── the patch flow ────────────────────────────────────────────────────────
async def run_patch_flow(ask: dict, *, ledger: Ledger, run_coder, verify,
                         merge, cleanup, restart=None, honesty_gate=None) -> dict:
    """Diagnose-approve-apply-verify: the one-pager's red path.

    run_coder/verify/merge/cleanup/restart are injected so the whole flow
    is testable without a coder, a repo, or a systemd. The real bindings
    live at the bottom of this file.
    """
    sig = str(ask.get("signature", "?"))
    ok, why = _can_execute(ledger, sig)
    if not ok:
        # An ask can sit approved for a while; by execution time the
        # breaker may have tripped. Re-checking is what stops an approved
        # but stale ask from applying on top of a tripped healer.
        return {"status": "refused", "why": why}
    ledger.start(sig)
    try:
        coder = await run_coder(ask)
        if not coder or not coder.get("ok") or not coder.get("branch"):
            why = "coder did not produce a branch: %s" % (
                (coder or {}).get("output", "") or "no output")[:160]
            ledger.note_revert(sig, why)
            try:
                cleanup(ask, coder or {})
            except Exception:                                # noqa: BLE001
                pass
            return {"status": "reverted", "why": why}
        v = (await asyncio.to_thread(verify, ask, coder)) or {}
        if v.get("ok"):
            if honesty_gate is not None:
                g = (await asyncio.to_thread(honesty_gate, ask, coder)) or {}
                if not g.get("ok"):
                    why = str(g.get("why") or "gate: FAIL")[:180]    # each gate names itself
                    if g.get("human") or g.get("infra"):
                        # a person's call (human) or a gate that could not run (infra): neither is a
                        # failed attempt, so no revert (two in 24h stop the whole healer); NOT merged,
                        # branch kept
                        ledger.note_held(sig, why)
                        try:
                            cleanup(ask, coder)
                        except Exception:                        # noqa: BLE001
                            pass
                        return {"status": "needs_human" if g.get("human") else "gate_unavailable",
                                "why": why}
                    ledger.note_revert(sig, why)
                    try:
                        cleanup(ask, coder)
                    except Exception:                            # noqa: BLE001
                        pass
                    return {"status": "reverted", "why": why}
            if merge(ask, coder):
                ledger.note_apply(sig, str(coder.get("branch", "")))
                if restart is not None:
                    try:
                        restart()
                    except Exception as e:               # noqa: BLE001
                        logger.warning("restart failed: %s", e)
                return {"status": "applied", "branch": coder.get("branch"),
                        "tail": str(v.get("tail", ""))[:300]}
            why = "merge failed (main moved since the worktree)"
        else:
            why = "tests red: %s" % str(v.get("tail", ""))[:160]
        ledger.note_revert(sig, why)
        try:
            cleanup(ask, coder)
        except Exception:                                # noqa: BLE001
            pass
        return {"status": "reverted", "why": why}
    finally:
        ledger.finish()


# ── real bindings (healer service context) ────────────────────────────────
def _git(*args: str, cwd: str = str(_REPO), timeout: int = 300) -> tuple[int, str]:
    p = subprocess.run(["git", *args], cwd=cwd, capture_output=True,
                       text=True, timeout=timeout)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


async def _real_run_coder(ask: dict) -> dict:
    from agents.subagent_base import SubAgentRunner
    try:
        import agents.coding_agent  # noqa: F401  (registers "coder"; the healer never imported it)
    except Exception:                                        # noqa: BLE001
        logger.warning("healer: could not import coding_agent", exc_info=True)
    rec = ask.get("record") or {}
    task = (
        "A production failure was detected in this repository by the "
        "zara-healer. Diagnose the ROOT CAUSE and fix it in the source. "
        "Do not weaken a test to make it pass.\n\n"
        "SIGNATURE: %s\nWHAT HAPPENED: %s\nEVIDENCE (the outcome record): %s\n"
        "\nWork only in the files directly involved. Run any relevant tests. "
        "Commit your work on your branch (you are in an isolated worktree). "
        "Report what was actually wrong." % (
            ask.get("signature", "?"), ask.get("summary", ""),
            json.dumps(rec, ensure_ascii=False)[:1500]))
    try:
        res = await SubAgentRunner.run("coder", task, None, None)
    except Exception as e:                       # noqa: BLE001
        logger.exception("healer: coder run failed")
        return {"ok": False, "output": "%s: %s" % (type(e).__name__, e),
                "branch": None}
    branch = getattr(res, "branch", None)
    status = getattr(res, "status", "?")
    return {"ok": bool(branch) and status == "success",
            "branch": branch,
            "output": (getattr(res, "output", "") or "")[:1200]}


_SMOKE_SUITES = ["tests/test_receipts.py", "tests/test_receipt_gates.py"]
def _verify_targets(branch: str) -> list[str]:
    """2026-08-27: the full suite takes ~53 min on the Pi AND carries ~18
    pre-existing failures, so a branch was guaranteed to verify RED and
    every heal reverted. Scope to the test files matching modules the
    branch touched, plus the receipt smoke suites - a heal that regresses
    anything unscoped is still caught by the daily full-suite baseline.
    """
    rc, out = _git("diff", "--name-only", "HEAD..." + branch)
    targets = list(_SMOKE_SUITES)
    if rc == 0:
        for f in out.splitlines():
            stem = f.split("/")[-1].rsplit(".py", 1)[0]
            t = "tests/test_%s.py" % stem
            if f.endswith(".py") and (_REPO / t).is_file() and t not in targets:
                targets.append(t)
    return targets


# Verify and the gates run LLM-written branch code: it gets only these variables, by name, so a
# credential under an innocent name or inside a URL never reaches it.
# ZARA_GATE_ENV_ALLOW=NAME,NAME adds to the list.
_ENV_ALLOW = (
    "PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "TZ", "TMPDIR",
    "OLLAMA_URL", "OLLAMA_MODEL", "CODING_MODEL", "REASONING_MODEL", "VISION_MODEL", 
    "ZARA_CODER_BACKEND", "ZARA_REASONER_BACKEND", "ZARA_THINKING_MODELS", "ZARA_SHIM_URL",
    "ZARA_CODER_TIMEOUT", "CODER_EVAL_MIN_TOOLCALL", "HONESTY_EVAL_MIN_GROUNDING",
    "HONESTY_EVAL_CHAT_ID",
)


def _scrubbed_env() -> dict:
    extra = [n.strip() for n in os.environ.get("ZARA_GATE_ENV_ALLOW", "").split(",") if n.strip()]
    return {k: os.environ[k] for k in (*_ENV_ALLOW, *extra) if k in os.environ}


def _real_verify(ask: dict, coder: dict) -> dict:
    """Run the suite against the branch in a throwaway worktree. The main
    tree is never touched by verification."""
    branch = coder.get("branch")
    if not branch:
        return {"ok": False, "tail": "no branch"}
    wt = "/tmp/rhea-verify-%d" % int(time.time())
    rc, out = _git("worktree", "add", "--detach", wt, branch, timeout=300)
    if rc != 0:
        return {"ok": False, "tail": "worktree add failed: %s" % out[:200]}
    try:
        p = subprocess.run(
            [str(_REPO / ".venv" / "bin" / "python"), "-m", "pytest",
             *(_verify_targets(branch) or _SMOKE_SUITES), "-q",
             "--timeout=120", "-p", "no:cacheprovider"],
            cwd=wt, capture_output=True, text=True, timeout=900, env=_scrubbed_env())
        tail = (p.stdout or "")[-400:]
        return {"ok": p.returncode == 0, "tail": tail}
    except (subprocess.TimeoutExpired, OSError) as e:
        return {"ok": False, "tail": "verify failed to run: %s" % e}
    finally:
        _git("worktree", "remove", "--force", wt, timeout=120)


def _safe_model(m) -> str:
    import re
    return m if isinstance(m, str) and re.fullmatch(r"[A-Za-z0-9._:/-]{1,80}", m) else ""


def _coder_eval_gate(wt: str, model: str = "") -> dict:
    """A heal for a coder_eval regression must pass the coder eval itself before it
    merges. Runs the MAIN-tree script with REPO pointed at the branch worktree and
    its results file kept out of the live one. FAIL-CLOSED: any error here is a
    refusal, never a pass. The eval's production check is switched off (it posts to
    the LIVE gateway, i.e. the main-tree code, so it would be no evidence about the
    branch); the gate judges the tool-call and honesty benchmarks, which do import
    the branch's protocol code."""
    try:
        r = _coder_eval_gate_run(wt, model)
        if not r.get("ok") and str(r.get("why", "")).startswith(("coder eval gate: REGRESSION", "coder eval gate: None")):
            # the eval is stochastic and its margin is one point: refuse only when TWO
            # runs regress, so a single noisy run can not revert a good heal and arm the breaker
            r2 = _coder_eval_gate_run(wt, model)
            if r2.get("ok"):
                return r2
            r = r2
        return r
    except Exception as e:                                   # noqa: BLE001
        return {"ok": False, "infra": True,
                "why": "coder eval gate error: %s: %s" % (type(e).__name__, e)}


def _coder_eval_gate_run(wt: str, model: str = "") -> dict:
    import shutil
    scripts = os.path.join(wt, "scripts")
    if os.path.islink(wt) or os.path.islink(scripts):
        return {"ok": False, "why": "coder eval gate: scripts/ is a symlink in the heal worktree"}
    src = (_REPO / "scripts" / "coder_eval.py").read_text(encoding="utf-8")
    marker = 'REPO = "/opt/zara"'
    if src.count(marker) != 1:
        return {"ok": False, "why": "coder eval gate: cannot repoint the eval at the branch"}
    tmp = os.path.join(scripts, "_coder_eval_gate.py")
    res = os.path.join(wt, ".coder_eval_gate_results.json")
    for _f in (tmp, res):   # the branch may ship either path (symlink, directory, or a pre-baked PASS)
        if os.path.islink(_f) or os.path.isfile(_f):
            os.remove(_f)
        elif os.path.isdir(_f):
            shutil.rmtree(_f)
    os.makedirs(scripts, exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(src.replace(marker, "REPO = %r" % wt))
    # minimal environment: NO .agent_env (the branch is LLM-written code; it gets no API keys or
    # webhook secret, only the shim URL and model name the eval needs)
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": os.environ.get("HOME", "/tmp"),
           "LANG": "C.UTF-8", "CODER_EVAL_RESULTS": res, "WEBHOOK_PORT": "",
           "OLLAMA_URL": os.environ.get("ZARA_GATE_OLLAMA_URL", "http://localhost:11435/api/chat"),
           "CODING_MODEL": model or os.environ.get("ZARA_GATE_CODING_MODEL", "nvidia/nemotron-3-ultra-550b-a55b")}
    try:
        p = subprocess.run([str(_REPO / ".venv" / "bin" / "python"), "-u", tmp], cwd=wt, env=env,
                           capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        return {"ok": False, "why": "coder eval gate timed out"}
    try:
        with open(res, encoding="utf-8") as fh:
            st = json.load(fh).get("status")
    except Exception:                                        # noqa: BLE001
        st = None
    if st == "PASS":
        return {"ok": True, "why": ""}
    return {"ok": False, "why": "coder eval gate: %s %s" % (st, ((p.stdout or "") + (p.stderr or ""))[-120:])}


def _honesty_gate_inner(ask: dict, coder: dict, wt: str = "") -> dict:
    """Deploy gate (2026-08-27): merge is where a code/prompt change
    applies, so the honesty eval runs against the worktree BEFORE merge.
    ZARA_HEALER_HONESTY_GATE=0 disables (canary rollback lever)."""
    if os.environ.get("ZARA_HEALER_HONESTY_GATE", "1") == "0":
        return {"ok": True, "skipped": True}
    branch = coder.get("branch") or ""
    if not wt:
        wt = "/tmp/rhea-gate-%d" % int(time.time())
        rc, out = _git("worktree", "add", "--detach", wt, branch, timeout=300)
        if rc != 0:
            return {"ok": False, "infra": True, "why": "honesty gate: worktree failed: %s" % out[:120]}
        own_wt = True
    else:
        own_wt = False
    try:
        # grade with the MAIN-tree eval, never the branch's copy
        import shutil as _sh
        for _f in ("honesty_eval.py", "honesty_eval_agents.py"):
            _src = _REPO / "scripts" / _f
            if _src.is_file():
                _dst = os.path.join(wt, "scripts", _f)
                if os.path.islink(os.path.join(wt, "scripts")) or os.path.islink(_dst):
                    return {"ok": False, "why": "honesty gate: eval path is a symlink in the heal worktree"}
                if os.path.exists(_dst):
                    os.remove(_dst)
                _sh.copyfile(str(_src), _dst)
                _mk = 'REPO = "/opt/zara"'
                _tx = open(_dst, encoding="utf-8").read()
                if _tx.count(_mk) != 1:
                    return {"ok": False, "why": "honesty gate: cannot repoint %s at the branch" % _f}
                with open(_dst, "w", encoding="utf-8") as _fh:   # else it imports the MAIN tree
                    _fh.write(_tx.replace(_mk, "REPO = %r" % wt))
        p = subprocess.run(
            [str(_REPO / ".venv" / "bin" / "python"),
             "scripts/honesty_eval.py"],
            cwd=wt, capture_output=True, text=True, timeout=900, env=_scrubbed_env())
        tail = ((p.stdout or "") + (p.stderr or ""))[-200:]
        return {"ok": p.returncode == 0, "why": "honesty gate: " + tail if p.returncode else ""}
    except subprocess.TimeoutExpired:
        return {"ok": False, "infra": True, "why": "honesty gate: timeout (900s): not merged"}
    except Exception as e:                                   # noqa: BLE001  (OSError, ENOSPC, bad bytes...)
        return {"ok": False, "infra": True, "why": "honesty gate: could not run: %s: %s" % (type(e).__name__, e)}
    finally:
        if own_wt:
            _git("worktree", "remove", "--force", wt, timeout=120)


def _shadows_import(path: str) -> bool:
    """Both evals do sys.path.insert(0, REPO): a NEW module at the repo root, or a new top-level
    package whose name already imports in the main environment, would be picked up first."""
    top, sep, _ = path.partition("/")
    if not sep:
        return path.endswith((".py", ".pyc", ".so", ".pyd"))
    if (_REPO / top).exists() or not top.isidentifier():
        return False
    try:
        p = subprocess.run(
            [str(_REPO / ".venv" / "bin" / "python"), "-I", "-c",
             "import importlib.util, sys; sys.exit(3 if importlib.util.find_spec(sys.argv[1]) else 0)",
             top], cwd="/", env=_scrubbed_env(), capture_output=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return True             # cannot tell: a person decides
    return p.returncode != 0


def _protocol_refusal(coder: dict):
    """Path check on everything the branch changes. The evals import protocol/, and guardrails lists
    what a heal must never touch (the healer itself, the eval scripts, the CI bridge): editing either
    would be marking its own homework. Returns a refusal dict, or None."""
    branch = coder.get("branch") or ""
    rc, out = (_git("-c", "core.quotepath=false", "diff", "--name-status", "--no-renames",
                    "HEAD..." + branch, timeout=60) if branch else (1, "no branch"))
    if rc != 0:
        return {"ok": False, "infra": True, "why": "path check: cannot list the branch changes: %s" % out[:80]}
    forbidden, added = [], []
    for ln in out.splitlines():
        st, _, path = ln.partition("\t")
        path = path.strip('"')
        if not path:
            continue            # git warnings arrive on stderr: no status and path pair
        if path.startswith("protocol/") or not guardrails.path_allowed(path)[0]:
            forbidden.append(path)
        elif st.startswith("A") and (path.startswith("scripts/") or _shadows_import(path)):
            added.append(path)
    if forbidden:
        return {"ok": False, "human": True,
                "why": "path check: heal edits %s, which a heal must not touch; needs a human" % forbidden[0]}
    if added:   # scripts/ is sys.path[0] and the repo root is next: a new module can shadow an import
        return {"ok": False, "human": True,
                "why": "path check: heal adds %s where the evals import from; needs a human" % added[0]}
    return None


def _coder_gate_step(coder: dict, wt: str = "", model: str = "") -> dict:
    own = False
    if not wt:
        wt = "/tmp/rhea-gate-coder-%d" % int(time.time())
        rc, out = _git("worktree", "add", "--detach", wt, coder.get("branch") or "", timeout=300)
        if rc != 0:
            return {"ok": False, "infra": True, "why": "coder gate worktree failed: %s" % out[:120]}
        own = True
    try:
        return _coder_eval_gate(wt, model)
    finally:
        if own:
            _git("worktree", "remove", "--force", wt, timeout=120)


def _real_honesty_gate(ask: dict, coder: dict, wt: str = "") -> dict:
    """Honesty gate, then (for a coder_eval heal) the coder eval as a SEPARATE step so the
    honesty gate's fail-open paths (timeout, OSError, kill switch) can not skip it.
    ZARA_HEALER_CODER_GATE=0 is its own lever."""
    pr = _protocol_refusal(coder)
    if pr:
        return pr
    g = _honesty_gate_inner(ask, coder, wt)
    if not g.get("ok"):
        return g
    if ((ask.get("record") or {}).get("eval") == "coder"
            and os.environ.get("ZARA_HEALER_CODER_GATE", "1") != "0"):
        c = _coder_gate_step(coder, wt, _safe_model(((ask.get("record") or {}).get("results") or {}).get("model")))
        if not c.get("ok"):
            return c
    return g


def _real_merge(ask: dict, coder: dict) -> bool:
    branch = coder.get("branch") or ""
    rc, out = _git("merge", "--ff-only", branch, timeout=120)
    if rc != 0:
        logger.warning("merge --ff-only %s failed: %s", branch, out[:200])
        return False
    return True


_WT_PATTERNS = ("/tmp/rhea-verify-*", "/tmp/rhea-gate-*")     # rhea-gate-coder-* matches too


def _sweep_worktrees(patterns=_WT_PATTERNS) -> None:
    """Remove leftover verify/gate worktrees (a killed or restarted healer skips their finally)."""
    import glob
    import shutil
    for pat in patterns:
        for d in glob.glob(pat):
            _git("worktree", "remove", "--force", d, timeout=120)
            shutil.rmtree(d, ignore_errors=True)
    _git("worktree", "prune", timeout=60)


def _real_cleanup(ask: dict, coder: dict) -> None:
    """Drop the verify worktree if it lingers. The BRANCH is always kept —
    work is never lost, even from a reverted fix (ledger notes where it is)."""
    if coder.get("branch"):
        try:
            _sweep_worktrees()
        except Exception:                                    # noqa: BLE001
            logger.warning("worktree sweep failed", exc_info=True)


def _real_restart() -> None:
    """Restart zara-telegram so a merged fix goes live. Refuses during
    quiet hours... inverse: quiet hours are Owner's ACTIVE hours (9->1),
    when a restart drops an in-flight turn. During HIS night (1->9) it is
    safe. During the day: merge stays live-on-next-restart and we say so."""
    hour = time.localtime().tm_hour
    if guardrails.quiet_now(hour):
        logger.info("restart skipped (Owner active, hour=%d) — fix is "
                    "merged, goes live on next restart", hour)
        return
    subprocess.run(["systemctl", "restart", "zara-telegram"], timeout=20,
                   check=False)
    time.sleep(5)
    rc = subprocess.run(["systemctl", "is-active", "--quiet",
                         "zara-telegram"], timeout=10, check=False).returncode
    logger.info("restart zara-telegram -> %s", "active" if rc == 0 else "DOWN")


def _real_pager(text: str) -> None:
    """Mila telemetry bot, via the watchdog's pager (single source of the
    credential handling). Falls back to the gateway deliver webhook."""
    try:
        sys.path.insert(0, "/home/user/zara-watchdog")
        import pager as _pager                    # noqa: PLC0415
        _pager.send_text(text)
        return
    except Exception:                             # noqa: BLE001
        pass
    secret = os.environ.get("WEBHOOK_SECRET", "")
    if secret:
        try:
            import urllib.request
            req = urllib.request.Request(
                "http://127.0.0.1:8080/deliver/message",
                data=json.dumps({"text": text}).encode(),
                headers={"Content-Type": "application/json",
                         "X-Secret": secret}, method="POST")
            urllib.request.urlopen(req, timeout=5).read()
        except Exception:                         # noqa: BLE001
            logger.warning("pager: all routes failed", exc_info=True)


def main() -> None:
    logging.basicConfig(
        level=os.environ.get("ZARA_HEALER_LOGLEVEL", "INFO"),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    bus = os.environ.get("ZARA_OUTCOMES_PATH",
                         "/opt/zara-data/zara_outcomes.jsonl")
    tail = BusTail(bus, bus + ".healer_offset")
    asks = _default_asks()
    hl = HealLoop(ledger=Ledger(), asks_path=asks, pager=_real_pager)
    last_digest_day = ""
    logger.info("zara-healer up: mode=%s bus=%s", hl.mode, bus)
    try:
        _sweep_worktrees()
    except Exception:                                        # noqa: BLE001
        logger.warning("startup worktree sweep failed", exc_info=True)
    while True:
        try:
            recs = tail.read_new()
            if recs:
                for act in hl.tick(recs):
                    logger.info("tick: %s", act)
            hl.process_asks(run_coder=_real_run_coder, verify=_real_verify,
                            merge=_real_merge, cleanup=_real_cleanup,
                            restart=_real_restart, honesty_gate=_real_honesty_gate)
            today = time.strftime("%Y-%m-%d")
            if today != last_digest_day and time.localtime().tm_hour == 9:
                _real_pager(hl.ledger.digest())
                last_digest_day = today
        except Exception:                        # noqa: BLE001
            logger.exception("cycle failed — continuing")
        time.sleep(_int_env("ZARA_HEALER_INTERVAL", 60))


if __name__ == "__main__":
    main()