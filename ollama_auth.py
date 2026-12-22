"""ollama_auth.py -- non-blocking Ollama cloud re-auth helpers.

Why this exists: `ollama signin` prints a connect URL and then BLOCKS polling
ollama.com for the browser auth to complete (minutes). The old
handle_ollama_quota_error in core/android_agent.py called it via blocking
`subprocess.run(..., shell=True)` with NO timeout, so when the cloud quota
/auth expired the WHOLE BOT FROZE until ollama's internal timeout fired -- and
by the time the (now expired) link was finally sent, re-auth didn't take.
Also, when the device is still locally "signed in", `ollama signin` prints
"You are already signed in ..." with NO connect URL, so the old code fell
through to a useless "Failed to generate a sign-in URL" message.

This module fixes both:
  - signout()              : time-bounded, logs out the stale session.
  - signin_capture_url()   : starts `ollama signin` NON-blocking, reads the
                             connect URL from its early output (printed before
                             the poll begins), and returns it immediately. The
                             signin process is left running (its stdout drained
                             by a daemon thread) so that when the user authorizes
                             in their browser it WRITES THE FRESH KEY. We must
                             NOT block on, or kill, that process -- killing it
                             would discard the key write, so re-login wouldn't
                             stick.

Stdlib only (re, subprocess, threading, time, logging) -- no telethon/heavy
deps, so it's unit-testable with the system python.
"""
from __future__ import annotations

import logging
import re
import subprocess
import threading
import time

logger = logging.getLogger("ollama_auth")

OLLAMA_BIN = "/usr/local/bin/ollama"

_CONNECT_RE = re.compile(r"https?://(?:www\.)?ollama\.com/connect\S*")
_SIGNOUT_TIMEOUT_S = 20.0
_SIGNIN_DEADLINE_S = 15.0
# ollama signin polls ollama.com for the browser auth; its own internal
# timeout is ~5min. The drain thread waits up to a bit beyond that so the key
# write can complete, then gives up (the process is a daemon target anyway).
_DRAIN_WAIT_S = 420.0


def signout() -> bool:
    """Sign out the stale Ollama cloud session. Best-effort, time-bounded.

    Returns True if the command ran (regardless of its exit code -- signout on
    an already-signed-out device is a no-op, not a failure). Returns False only
    on timeout or spawn failure."""
    try:
        subprocess.run([OLLAMA_BIN, "signout"], capture_output=True, text=True,
                       timeout=_SIGNOUT_TIMEOUT_S, check=False)
        return True
    except subprocess.TimeoutExpired:
        logger.warning("ollama signout timed out (%ss)", _SIGNOUT_TIMEOUT_S)
        return False
    except OSError as e:
        logger.warning("ollama signout spawn failed: %s", e)
        return False


def _drain(proc: subprocess.Popen) -> None:
    """Background-drain a running signin process so its stdout pipe never
    fills (which would block the process), then reap it. Daemon thread -- it
    never blocks the bot and never blocks process exit."""
    try:
        for _ in iter(proc.stdout.readline, ""):
            pass
        proc.wait(timeout=_DRAIN_WAIT_S)
    except Exception:  # noqa: BLE001 -- best-effort reaping
        try:
            proc.kill()
        except Exception:
            pass


def signin_capture_url():
    """Start ``ollama signin`` non-blocking and read the connect URL from its
    first lines of output (printed before it begins polling ollama.com).

    Returns ``(url_or_None, already_signed_in_bool)``. The signin process is
    left running (drained by a daemon thread) so it can complete the browser
    auth and write the fresh key -- the caller must NOT wait for or kill it.

    ``already_signed_in`` is True when the output indicated the device is still
    locally signed in (so signout didn't clear it / it wasn't called first);
    in that case there is no URL and the caller should force a signout + retry.
    """
    try:
        proc = subprocess.Popen([OLLAMA_BIN, "signin"], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
    except OSError as e:
        logger.warning("ollama signin spawn failed: %s", e)
        return None, False

    url = None
    already_in = False
    deadline = time.time() + _SIGNIN_DEADLINE_S
    while time.time() < deadline:
        line = proc.stdout.readline()
        if not line:
            break
        low = line.lower()
        m = _CONNECT_RE.search(line)
        if m:
            url = m.group(0).rstrip().rstrip(".,);:'\"")
            break
        if "already signed in" in low or "signed in as" in low:
            already_in = True
    # Detach: the bot returns immediately with the URL; signin keeps running
    # in the background to write the key when the user authorizes.
    threading.Thread(target=_drain, args=(proc,), daemon=True).start()
    return url, already_in