"""Per-agent provider pinning, and provider refusals that actually fall back.

Two bugs from 2026-08-22, both of which cost Nova a scheduled briefing:

1. _ar_healthy checked /v1/models, which is FREE. agentrouter kept
   returning 200 with our model listed while real inference returned
   ``403 user quota is not enough``. Checking the cheap thing and inferring
   the expensive thing.

2. The CLI reports that refusal as ordinary stdout and exits 0, so nothing
   raised and the caller's ``except Exception`` never fired. Nova returned
   "Failed to authenticate. API Error: 403 user quota is not enough" as a
   114-character briefing, twice, and it was archived as a result.

Plus per-agent pinning, because one global switch moved coder, ml_intern
and reasoner onto agentrouter together.

All offline: fake aiohttp session, patched probe.
"""
from __future__ import annotations

import asyncio
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.environ.setdefault("AGENT_DATA_DIR", str(REPO / ".agent_data"))

from agents import claude_code_backend as B  # noqa: E402


def run(coro):
    return asyncio.get_event_loop_policy().new_event_loop().run_until_complete(coro)


class _Resp:
    def __init__(self, status, text):
        self.status, self._text = status, text

    async def text(self):
        return self._text

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False


class _Session:
    last_json: dict = {}
    posted: bool = False

    def __init__(self, status=200, text='{"content":[{"text":"hi"}]}'):
        self._status, self._text = status, text

    def post(self, url, headers=None, json=None, timeout=None):
        type(self).posted = True
        type(self).last_json = dict(json or {})
        return _Resp(self._status, self._text)

    def get(self, *a, **k):
        raise AssertionError(
            "probe used /v1/models — that endpoint is free and does not "
            "exercise quota, which is the failure mode we have")

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False


class ProbeExercisesQuota(unittest.TestCase):
    def setUp(self):
        self._env = dict(os.environ)
        os.environ["AGENTROUTER_API_KEY"] = "sk-test"
        _Session.posted = False

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._env)

    def test_probe_sends_a_real_completion(self):
        s = _Session()
        with mock.patch("aiohttp.ClientSession", return_value=s):
            self.assertTrue(run(B._ar_healthy()))
        self.assertTrue(_Session.posted, "probe did not POST a completion")
        self.assertLessEqual(_Session.last_json.get("max_tokens", 99), 8,
                             "probe should cost a few tokens, not a real "
                             "generation")

    def test_probe_disables_thinking(self):
        """claude-opus-5 is a thinking model: with thinking ON, max_tokens=1
        still took 38s because thinking tokens are spent before the cap
        applies. That blew the probe budget and made _pick_provider fall
        back for EVERY agent -- a health check reporting permanent illness.
        Disabled, the same call is 2.4s."""
        s = _Session()
        with mock.patch("aiohttp.ClientSession", return_value=s):
            run(B._ar_healthy())
        self.assertEqual(_Session.last_json.get("thinking"),
                         {"type": "disabled"})

    def test_probe_fails_on_403_quota(self):
        s = _Session(403, '{"error":{"message":"user quota is not enough"}}')
        with mock.patch("aiohttp.ClientSession", return_value=s):
            self.assertFalse(run(B._ar_healthy()))

    def test_probe_fails_on_200_with_an_error_body(self):
        """The gateway answers 200 and puts the refusal in the body. A status
        check alone would call this healthy."""
        s = _Session(200, '{"error":{"message":"user quota is not enough"}}')
        with mock.patch("aiohttp.ClientSession", return_value=s):
            self.assertFalse(run(B._ar_healthy()))

    def test_probe_fails_closed_on_network_error(self):
        class Boom(_Session):
            def post(self, *a, **k):
                raise OSError("unreachable")
        with mock.patch("aiohttp.ClientSession", return_value=Boom()):
            self.assertFalse(run(B._ar_healthy()))


class RefusalDetection(unittest.TestCase):
    def test_catches_the_exact_string_nova_returned(self):
        self.assertTrue(B._quota_or_auth_error(
            "Failed to authenticate. API Error: 403 user quota is not enough "
            "(request id: 20260823003003510259744q5blgxpEuPM93)"))

    def test_catches_ollama_weekly_limit(self):
        self.assertTrue(B._quota_or_auth_error(
            "you (owner) have reached your weekly usage limit"))

    def test_catches_the_user_agent_gate(self):
        self.assertTrue(B._quota_or_auth_error(
            '{"error":{"message":"unauthorized client detected"}}'))

    def test_does_not_fire_on_real_work(self):
        for ok in ("Fixed the bug in bug.py: changed a - b to a + b.",
                   "Read gateway/agent_loop.py; _looks_like_error checks...",
                   "0 files changed — I could not find the cause."):
            with self.subTest(ok=ok[:30]):
                self.assertFalse(B._quota_or_auth_error(ok))

    def test_does_not_fire_on_code_that_discusses_rate_limits(self):
        """A coder reviewing throttling code says 'rate limit' legitimately.
        The length bound in _run_locked is what protects this case, but the
        marker set should stay narrow regardless."""
        self.assertFalse(B._quota_or_auth_error(
            "Added a token bucket to utils/edit_throttle.py so Telegram "
            "edits stay under budget. See the docstring for the math."))


class PerAgentProvider(unittest.TestCase):
    def setUp(self):
        self._env = dict(os.environ)
        for k in list(os.environ):
            if k.endswith("_PROVIDER"):
                os.environ.pop(k)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._env)

    def _pick(self, agent):
        async def ok(*a, **k):
            return True
        with mock.patch.object(B, "_ar_healthy", ok):
            return run(B._pick_provider(agent))[0]

    def test_agent_specific_pin_beats_the_global_default(self):
        os.environ["ZARA_CODER_PROVIDER"] = "auto"
        os.environ["ZARA_ML_INTERN_PROVIDER"] = "shim"
        self.assertEqual(self._pick("ml_intern"), "shim")
        self.assertEqual(self._pick("coder"), "agentrouter")

    def test_pinning_one_agent_does_not_move_the_others(self):
        os.environ["ZARA_ML_INTERN_PROVIDER"] = "shim"
        self.assertEqual(self._pick("coder"), "agentrouter")
        self.assertEqual(self._pick("reasoner"), "agentrouter")

    def test_global_still_applies_when_no_specific_pin(self):
        os.environ["ZARA_CODER_PROVIDER"] = "shim"
        for a in ("coder", "ml_intern", "reasoner"):
            with self.subTest(agent=a):
                self.assertEqual(self._pick(a), "shim")

    def test_default_agent_is_coder(self):
        os.environ["ZARA_CODER_PROVIDER"] = "shim"
        self.assertEqual(run(B._pick_provider())[0], "shim")


class ForcedProviderPlumbing(unittest.TestCase):
    def test_run_locked_accepts_force_provider(self):
        import inspect
        sig = inspect.signature(B._run_locked)
        self.assertIn("force_provider", sig.parameters)
        self.assertIn("agent", sig.parameters)

    def test_run_task_accepts_agent(self):
        import inspect
        self.assertIn("agent", inspect.signature(B.run_task).parameters)


if __name__ == "__main__":
    unittest.main(verbosity=2)
