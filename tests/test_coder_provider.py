"""Provider selection for the Claude Code coder backend.

Rhea now prefers agentrouter.org (native Anthropic Messages API) and falls
back to anthropic_shim -> NVIDIA NIM. agentrouter is a single external
dependency, so the failure that matters is not "agentrouter is down" -- it
is "agentrouter is down AND we did not notice", which would take Rhea out
entirely instead of degrading her.

These tests are all offline: _ar_healthy is exercised against a fake
aiohttp session, and _pick_provider against a patched _ar_healthy. Nothing
here touches the network or spawns the CLI.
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


class _FakeResp:
    def __init__(self, status, payload):
        self.status = status
        self._payload = payload

    async def json(self):
        return self._payload

    async def text(self):
        import json as _j
        return _j.dumps(self._payload)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False


class _FakeSession:
    """Records the headers so the User-Agent gate can be asserted."""

    last_headers: dict = {}

    def __init__(self, status=200, payload=None, boom=None):
        self._status, self._payload, self._boom = status, payload, boom

    def post(self, url, headers=None, json=None, timeout=None):
        # The probe POSTs a 1-token completion now: /v1/models is free and
        # so never surfaced the quota exhaustion that took Nova's briefing
        # out on 2026-08-22. See test_coder_provider_fallback.py.
        type(self).last_headers = dict(headers or {})
        if self._boom:
            raise self._boom
        return _FakeResp(self._status, self._payload or {})

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False


def _models(*ids):
    return {"data": [{"id": i} for i in ids]}


class Health(unittest.TestCase):
    def setUp(self):
        self._env = dict(os.environ)
        os.environ["AGENTROUTER_API_KEY"] = "sk-test"

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._env)

    def _with(self, session):
        return mock.patch.object(B, "aiohttp", create=True), session

    def test_healthy_when_a_completion_succeeds(self):
        sess = _FakeSession(200, {"content": [{"text": "hi"}]})
        with mock.patch("aiohttp.ClientSession", return_value=sess):
            self.assertTrue(run(B._ar_healthy()))

    def test_sends_a_claude_cli_user_agent(self):
        """agentrouter 401s unknown clients with 'unauthorized client
        detected' -- it gates on User-Agent, not just the key. A probe
        without it looks exactly like a bad key and sends you diagnosing
        the wrong thing."""
        sess = _FakeSession(200, {"content": [{"text": "hi"}]})
        with mock.patch("aiohttp.ClientSession", return_value=sess):
            run(B._ar_healthy())
        ua = _FakeSession.last_headers.get("User-Agent", "")
        self.assertIn("claude-cli", ua)

    def test_sends_the_key(self):
        sess = _FakeSession(200, {"content": [{"text": "hi"}]})
        with mock.patch("aiohttp.ClientSession", return_value=sess):
            run(B._ar_healthy())
        self.assertEqual(_FakeSession.last_headers.get("Authorization"),
                         "Bearer sk-test")

    # test_unhealthy_when_our_model_vanishes_from_the_list was removed on
    # 2026-08-22. It asserted the probe reads /v1/models, which was the bug:
    # listing is free and says nothing about quota. A delisted model now
    # fails the completion probe like any other unusable state, covered by
    # test_probe_fails_on_403_quota in test_coder_provider_fallback.py.

    def test_unhealthy_on_401(self):
        sess = _FakeSession(401, {})
        with mock.patch("aiohttp.ClientSession", return_value=sess):
            self.assertFalse(run(B._ar_healthy()))

    def test_unhealthy_on_network_error(self):
        sess = _FakeSession(boom=OSError("no route to host"))
        with mock.patch("aiohttp.ClientSession", return_value=sess):
            self.assertFalse(run(B._ar_healthy()))

    def test_unhealthy_without_a_key(self):
        os.environ.pop("AGENTROUTER_API_KEY", None)
        self.assertFalse(run(B._ar_healthy()))

    def test_no_key_does_not_hit_the_network(self):
        os.environ.pop("AGENTROUTER_API_KEY", None)
        sess = _FakeSession(boom=AssertionError("should not be called"))
        with mock.patch("aiohttp.ClientSession", return_value=sess):
            self.assertFalse(run(B._ar_healthy()))


class Pick(unittest.TestCase):
    def setUp(self):
        self._env = dict(os.environ)
        os.environ.pop("ZARA_CODER_PROVIDER", None)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._env)

    def test_auto_prefers_agentrouter_when_healthy(self):
        async def ok(*a, **k):
            return True
        with mock.patch.object(B, "_ar_healthy", ok):
            label, url, model = run(B._pick_provider())
        self.assertEqual(label, "agentrouter")
        self.assertEqual(model, B.AR_MODEL)

    def test_auto_falls_back_to_the_shim(self):
        """The whole point: agentrouter is one external dependency, and
        losing it must degrade Rhea rather than remove her."""
        async def bad(*a, **k):
            return False
        with mock.patch.object(B, "_ar_healthy", bad):
            label, url, model = run(B._pick_provider())
        self.assertEqual(label, "shim")
        self.assertEqual(url, B.SHIM_URL)
        self.assertEqual(model, B.MODEL)

    def test_forced_shim_skips_the_probe(self):
        os.environ["ZARA_CODER_PROVIDER"] = "shim"

        async def boom(*a, **k):
            raise AssertionError("probe should not run when forced")
        with mock.patch.object(B, "_ar_healthy", boom):
            label, _, _ = run(B._pick_provider())
        self.assertEqual(label, "shim")

    def test_forced_agentrouter_skips_the_probe(self):
        os.environ["ZARA_CODER_PROVIDER"] = "agentrouter"

        async def boom(*a, **k):
            raise AssertionError("probe should not run when forced")
        with mock.patch.object(B, "_ar_healthy", boom):
            label, _, _ = run(B._pick_provider())
        self.assertEqual(label, "agentrouter")

    def test_garbage_provider_falls_back_to_auto(self):
        os.environ["ZARA_CODER_PROVIDER"] = "nonsense"

        async def ok(*a, **k):
            return True
        with mock.patch.object(B, "_ar_healthy", ok):
            label, _, _ = run(B._pick_provider())
        self.assertEqual(label, "agentrouter")


class Config(unittest.TestCase):
    def test_shim_fallback_is_still_configured(self):
        self.assertTrue(B.SHIM_URL.startswith("http"))
        self.assertTrue(B.MODEL)

    def test_agentrouter_url_has_no_trailing_slash(self):
        """_ar_healthy builds f'{AR_URL}/v1/models'; a trailing slash would
        make that //v1/models."""
        self.assertFalse(B.AR_URL.endswith("/"))

    def test_key_is_read_at_call_time_not_import_time(self):
        """The key lives in .agent_env, which is sourced by the service. If
        it were captured at import, rotating it would need a code change
        rather than a restart."""
        os.environ["AGENTROUTER_API_KEY"] = "sk-one"
        self.assertEqual(B._ar_key(), "sk-one")
        os.environ["AGENTROUTER_API_KEY"] = "sk-two"
        self.assertEqual(B._ar_key(), "sk-two")

    def test_key_is_stripped(self):
        os.environ["AGENTROUTER_API_KEY"] = "  sk-pad  \n"
        self.assertEqual(B._ar_key(), "sk-pad")


if __name__ == "__main__":
    unittest.main(verbosity=2)
