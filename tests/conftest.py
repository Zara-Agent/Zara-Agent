"""Test-suite safety rails.

Running the suite must never touch Owner's phone.

gateway._push_agent_done posts to the live PWA on :8090, which sends a real
push notification. tests/test_delegation_guard.py and
tests/test_run_agent_async.py both fire the real run_agent, so every suite
run delivered "a chat message" and "a chat message" to his lock screen, quoting test
fixtures.

A ZARA_DISABLE_AGENT_PUSH kill switch was added for this on 2026-08-05,
after 18 of them stacked up. Nothing ever set it -- there was no conftest --
so the lever existed and was never pulled, and the spam continued for weeks
(observed again 2026-08-22 01:25, 02:37 and 2026-08-24 18:05).

Setting it here means nobody has to remember. autouse + session scope, and
set at import time as well, so it is in place before any test module runs.
"""
import os

# At import, not just in the fixture: module-level code in a test file can
# read the env before a session fixture would have run.
os.environ.setdefault("ZARA_DISABLE_AGENT_PUSH", "1")

import pytest  # noqa: E402


#: Env that must be neutralised for the whole suite. Value is what the test
#: run should see regardless of what .agent_env said.
_TEST_ENV = {
    # posts to the live PWA -> real push notification on his phone
    "ZARA_DISABLE_AGENT_PUSH": "1",
}


@pytest.fixture(autouse=True, scope="session")
def _no_real_side_effects():
    """Force the side-effect kill switches on for every test."""
    previous = {k: os.environ.get(k) for k in _TEST_ENV}
    os.environ.update(_TEST_ENV)
    yield
    for k, v in previous.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
