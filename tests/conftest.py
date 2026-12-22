"""Test-suite safety rails.

Running the suite must never touch Owner's phone or his real workspace.

1. gateway._push_agent_done posts to the live PWA on :8090, which sends a
   real push. test_delegation_guard and test_run_agent_async both fire the
   real run_agent, so every suite run delivered "Rhea finished — answer for:
   long job" and "Sia hit a problem — the run failed: RuntimeError: kaboom"
   to his lock screen, quoting fixtures.

   A ZARA_DISABLE_AGENT_PUSH kill switch was added for this on 2026-08-05
   after 18 stacked up. Nothing ever set it -- there was no conftest -- so
   the lever existed unpulled and it kept happening: 2026-08-21 23:51,
   2026-08-22 00:01 / 01:25 / 02:37, and 2026-08-24 18:05.

2. The same runs archived fixture results into the REAL
   agent_workspaces/coder/results/ -- 20260822_012521_long-job.md and
   friends, "task: long job", 120 bytes each. test_delegation_guard already
   redirected AGENT_WORKSPACE_ROOT; test_run_agent_async did not, so its
   artifacts landed in the live tree.

3. 2026-08-27: with AGENT_DATA_DIR exported (as a service-env-parity run
   does), test_delegation_guard's fixtures landed in the LIVE receipts
   ledger and the real Gate C closer re-dispatched them to actual
   sub-agents. ZARA_RECEIPTS_DB below pins the ledger to the tmp tree.

Set at import as well as via an autouse fixture: module-level code in a test
file can read the env before a session fixture would have run.
"""
import os
import tempfile

_TEST_TMP = os.path.join(tempfile.gettempdir(), "zara-test-workspaces")

#: Env that must be neutralised for the whole suite.
_TEST_ENV = {
    # posts to the live PWA -> real push notification on his phone
    "ZARA_DISABLE_AGENT_PUSH": "1",
    # the allow-list is empty by default; tests use placeholder ids
    "ALLOWED_CHAT_IDS": "[123456789, 123456780, 123456781]",
    # keeps fixture run-results out of the live agent_workspaces tree
    "AGENT_WORKSPACE_ROOT": _TEST_TMP,
    # 2026-08-27: test_delegation_guard's fake-handoff fixture wrote claims
    # into the LIVE receipts.sqlite (AGENT_DATA_DIR/receipts.sqlite) whenever
    # the suite ran with AGENT_DATA_DIR exported — the live Gate C closer
    # then re-dispatched "think" to a real reasoner twice per claim and
    # paged Owner 8 times via Mila. Pin every receipt write to the tmp tree.
    "ZARA_RECEIPTS_DB": os.path.join(_TEST_TMP, "receipts.sqlite"),
}

for _k, _v in _TEST_ENV.items():
    os.environ.setdefault(_k, _v)

import pytest  # noqa: E402


@pytest.fixture(autouse=True, scope="session")
def _no_real_side_effects():
    """Force the side-effect kill switches on for every test."""
    os.makedirs(_TEST_TMP, exist_ok=True)
    previous = {k: os.environ.get(k) for k in _TEST_ENV}
    os.environ.update(_TEST_ENV)
    yield
    for k, v in previous.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


@pytest.fixture(autouse=True)
def _ensure_event_loop():
    """Python 3.13: asyncio.run() (used in many tests) ends by calling
    set_event_loop(None); legacy tests that then call
    asyncio.get_event_loop().run_until_complete() crash with
    RuntimeError. Seed a fresh loop per test. Pre-existing suite-wide
    pollution surfaced 2026-08-27 in test_memory_idle/test_recall_skill."""
    import asyncio
    try:
        asyncio.get_event_loop()
    except RuntimeError:
        asyncio.set_event_loop(asyncio.new_event_loop())
    yield
