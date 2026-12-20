#!/usr/bin/env python3
"""Ladder, retirement and circuit-breaker tests for nim_shim's failover.

These pin the behaviours that replaced the single-partner design:
  * a request walks several rungs, not one, before it gives up;
  * a model known dead is never a rung and never a first attempt;
  * a flapping model is skipped for a short window instead of re-paid;
  * a stream that carries no answer raises rather than being sealed with a
    done:true that reads like a (very short) reply.

No network. Mocked upstreams only.
"""
import asyncio
import json

import pytest

import nim_shim as S


@pytest.fixture(autouse=True)
def _fresh_breaker():
    """BREAKER is a module-level singleton. Without this, a test that fails a
    model leaves its breaker open for the next test and the ladder changes
    underneath it — order-dependent failures are worse than no tests."""
    S.BREAKER.reset()
    yield
    S.BREAKER.reset()


# --- ladders ---------------------------------------------------------------

def test_orchestrator_has_several_rungs_not_one():
    assert S.partners_of("nvidia/nemotron-3-super-120b-a12b") == [
        "gemma4:31b-cloud", "qwen3.5:cloud", "kimi-k2.6:cloud"]


def test_reasoner_has_several_rungs_ultra_first():
    """ultra, not super: super fabricates on the honesty eval (2026-08-16)."""
    ladder = S.partners_of("nvidia/nemotron-3-ultra-550b-a55b")
    assert ladder[0] == "gpt-oss:120b-cloud"
    assert len(ladder) > 1


def test_no_retired_model_is_ever_a_rung():
    """Half the old table's lifeboats were hulls: ollama.com serves retired
    tags over HTTP 200 with an error body, so the pair looked healthy."""
    dead = set(S._RETIRED)
    for nim_id, ollama_tag in S._PAIRS:
        assert not (set(S.partners_of(nim_id)) & dead), f"{nim_id} has a dead rung"
        assert not (set(S.partners_of(ollama_tag)) & dead), f"{ollama_tag} dead rung"


def test_first_rung_is_unchanged_for_every_role():
    """The ladder may be longer, but the preferred partner must not move —
    the ordering in _PAIRS is the role decision, the extra rungs are depth.
    Retired models are excluded from ladders (never fail ONTO a dead hull),
    so skip pairs where either side is retired."""
    for nim_id, ollama_tag in S._PAIRS:
        if nim_id not in S._RETIRED_NIM and ollama_tag not in S._RETIRED_OLLAMA:
            assert S.partners_of(nim_id)[0] == S.OLLAMA_FALLBACK[nim_id]
            assert S.partners_of(ollama_tag)[0] == S.NIM_FALLBACK[ollama_tag]


def test_local_degraded_model_still_gets_no_ladder():
    assert S.partners_of("qwen3:0.6b") == []


# --- attempt plan ----------------------------------------------------------

def test_plan_starts_with_the_requested_model():
    """For non-retired models, the first attempt is the requested model.
    Retired models (like nemotron-3-super) skip straight to their lifeboat."""
    # nemotron-3-super-120b-a12b is retired (404 2026-11-06), so it goes to lifeboat
    plan = S._attempt_plan("nvidia/nemotron-3-super-120b-a12b")
    assert plan[0][1] == S.OLLAMA_FALLBACK["nvidia/nemotron-3-super-120b-a12b"]  # gemma4:31b-cloud
    # kimi-k2.7-code:cloud is NOT retired, so it starts with itself
    assert S._attempt_plan("kimi-k2.7-code:cloud")[0] == (
        "ollama", "kimi-k2.7-code:cloud")


def test_plan_does_not_waste_an_attempt_on_a_dead_model():
    """2026-09-21: a session switched to minimax-m3, which is end-of-life. It
    had no _PAIRS row, so the shim 502'd on the first try with no second
    attempt and the whole turn degraded to the local 0.6B model."""
    plan = S._attempt_plan("minimaxai/minimax-m3")
    assert plan, "a retired model must still get a lifeboat"
    assert all(model != "minimaxai/minimax-m3" for _, model in plan)


def test_plan_does_not_waste_an_attempt_on_a_retired_cloud_tag():
    plan = S._attempt_plan("minimax-m2:cloud")
    assert all(model != "minimax-m2:cloud" for _, model in plan)
    assert plan[0][0] == "nim"


def test_unpaired_nim_model_lands_on_the_default_ladder():
    plan = S._attempt_plan("vendor/something-brand-new")
    assert plan[0] == ("nim", "vendor/something-brand-new")
    # After primary, we get the default ladder (Ollama models) then the NIM lifeboats
    ollama_models = [m for b, m in plan[1:] if b == "ollama"]
    assert ollama_models == S._DEFAULT_LADDER


def test_unpaired_ollama_tag_does_not_cross_backends():
    """Local models are a deliberate last resort; the network is what failed."""
    assert S._attempt_plan("qwen3:0.6b") == [("ollama", "qwen3:0.6b")]


def test_failover_off_leaves_only_the_primary(monkeypatch):
    monkeypatch.setattr(S, "FAILOVER", False)
    assert S._attempt_plan("nvidia/nemotron-3-super-120b-a12b") == [
        ("nim", "nvidia/nemotron-3-super-120b-a12b")]


# --- breaker ---------------------------------------------------------------

def test_one_transient_failure_does_not_open_the_breaker():
    S.BREAKER.note_failure("nim", "nvidia/x", 503)
    assert not S.BREAKER.is_open("nim", "nvidia/x")


def test_two_consecutive_transient_failures_open_the_breaker():
    S.BREAKER.note_failure("nim", "nvidia/x", 503)
    S.BREAKER.note_failure("nim", "nvidia/x", 500)
    assert S.BREAKER.is_open("nim", "nvidia/x")


def test_a_permanent_status_opens_the_breaker_immediately():
    S.BREAKER.note_failure("ollama", "dead:cloud", 410)
    assert S.BREAKER.is_open("ollama", "dead:cloud")


def test_a_quota_block_opens_the_breaker_immediately():
    S.BREAKER.note_failure("ollama", "gpt-oss:120b-cloud", 429)
    assert S.BREAKER.is_open("ollama", "gpt-oss:120b-cloud")


def test_a_malformed_request_never_opens_the_breaker():
    """400 says the request was wrong, not that the model is unhealthy."""
    for _ in range(5):
        S.BREAKER.note_failure("nim", "nvidia/x", 400)
    assert not S.BREAKER.is_open("nim", "nvidia/x")


def test_success_clears_the_failure_count():
    S.BREAKER.note_failure("nim", "nvidia/x", 503)
    S.BREAKER.note_success("nim", "nvidia/x")
    S.BREAKER.note_failure("nim", "nvidia/x", 503)
    assert not S.BREAKER.is_open("nim", "nvidia/x")


def test_breaker_keys_on_the_model_not_the_backend():
    """A dead model must not take its backend's healthy models with it."""
    S.BREAKER.note_failure("nim", "nvidia/broken", 410)
    assert S.BREAKER.is_open("nim", "nvidia/broken")
    assert not S.BREAKER.is_open("nim", "nvidia/nemotron-3-ultra-550b-a55b")


def test_an_expired_window_half_opens(monkeypatch):
    monkeypatch.setattr(S, "_TRANSIENT_TTL", 0.0)
    S.BREAKER.note_failure("nim", "nvidia/x", 503)
    S.BREAKER.note_failure("nim", "nvidia/x", 503)
    assert not S.BREAKER.is_open("nim", "nvidia/x")


def test_open_breaker_drops_that_rung_from_the_plan():
    S.BREAKER.note_failure("ollama", "gemma4:31b-cloud", 429)
    plan = S._attempt_plan("nvidia/nemotron-3-super-120b-a12b")
    # nemotron-3-super is retired, so it skips to lifeboat (gemma4:31b-cloud)
    # which is now breaker-open, so it goes to the next rung (qwen3.5:cloud)
    assert ("ollama", "gemma4:31b-cloud") not in plan
    assert plan[0] == ("ollama", "qwen3.5:cloud")
    assert ("ollama", "kimi-k2.6:cloud") in plan


def test_a_fully_open_plan_still_makes_one_attempt():
    """An open breaker is a heuristic. Refusing to try anything at all would
    turn a 45-second penalty into a hard outage."""
    S.BREAKER.note_failure("ollama", "gemma4:31b-cloud", 410)
    S.BREAKER.note_failure("ollama", "qwen3.5:cloud", 410)
    S.BREAKER.note_failure("ollama", "kimi-k2.6:cloud", 410)
    for _ in range(2):
        S.BREAKER.note_failure("nim", "nvidia/nemotron-3-super-120b-a12b", 503)
    plan = S._attempt_plan("nvidia/nemotron-3-super-120b-a12b")
    # nemotron-3-super is retired → skips to lifeboat; ollama rungs are breaker-open
    # → falls through to NIM lifeboats. The point: an open breaker never leaves
    # the plan empty.
    assert plan, "an open breaker must not produce an empty plan"
    assert ("ollama", "gemma4:31b-cloud") not in plan
    assert ("ollama", "qwen3.5:cloud") not in plan
    assert ("ollama", "kimi-k2.6:cloud") not in plan


# --- error classification --------------------------------------------------

def test_retirement_is_reported_as_gone_not_as_a_transient_fault():
    assert S._classify_error_body(
        "this model has been retired") == 410
    assert S._classify_error_body(
        "model 'x' not found, try pulling it first") == 410


def test_quota_is_reported_as_429():
    assert S._classify_error_body(
        "you have reached your weekly usage limit") == 429
    assert S._classify_error_body("rate limit exceeded") == 429


def test_anything_else_stays_a_502():
    assert S._classify_error_body("connection refused") == 502
    assert S._classify_error_body("") == 502


# --- walk budget -----------------------------------------------------------

def test_the_walk_stops_when_the_total_budget_is_spent(monkeypatch):
    """A longer ladder must not mean a longer wait: four hung rungs at the
    per-attempt timeout is 525s of a user staring at nothing."""
    monkeypatch.setattr(S, "TOTAL_BUDGET", 0.0)
    seen: list = []

    async def fake_call(backend, body, model, timeout_s):
        seen.append((backend, model))
        raise S.UpstreamFailure(backend, model, 503, "boom")

    monkeypatch.setattr(S, "_call", fake_call)
    r = _run(S.handle_chat(_FakeRequest(_body("nvidia/nemotron-3-super-120b-a12b"))))
    assert r.status == 502
    assert len(seen) == 1, "the second rung must not be tried"
    assert "budget" in json.loads(r.body)["error"]


def test_every_rung_is_tried_when_the_budget_is_ample(monkeypatch):
    monkeypatch.setattr(S, "TOTAL_BUDGET", 10_000.0)
    seen: list = []

    async def fake_call(backend, body, model, timeout_s):
        seen.append((backend, model))
        raise S.UpstreamFailure(backend, model, 503, "boom")

    monkeypatch.setattr(S, "_call", fake_call)
    r = _run(S.handle_chat(_FakeRequest(_body("nvidia/nemotron-3-super-120b-a12b"))))
    assert r.status == 502
    assert seen == S._attempt_plan("nvidia/nemotron-3-super-120b-a12b")


# --- mocked ollama session -------------------------------------------------

class _FakeRequest:
    def __init__(self, body):
        self._body = body

    async def json(self):
        return self._body


def _run(coro):
    return asyncio.run(coro)


def _body(model):
    return {"model": model, "messages": [{"role": "user", "content": "hi"}]}


class _FakeResp:
    def __init__(self, status, text):
        self.status = status
        self._text = text

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def text(self):
        return self._text

    def release(self):
        pass


class _FakeSession:
    """Serves a scripted list of (status, text) responses in order, and pops
    them, so a test can prove how many upstream calls were actually made."""

    script: list = []

    def __init__(self, *a, **k):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    def post(self, *a, **k):
        status, text = type(self).script.pop(0)
        return _FakeResp(status, text)


@pytest.fixture
def fake_ollama(monkeypatch):
    monkeypatch.setattr(S.aiohttp, "ClientSession", _FakeSession)
    async def _no_sleep(*a, **k):
        return None
    monkeypatch.setattr(S.asyncio, "sleep", _no_sleep)
    _FakeSession.script = []
    S._KEY_EPS = None  # fresh key-endpoint scan for each test
    monkeypatch.setattr(S, "_ollama_key_endpoints", lambda: [])  # no key endpoints in tests
    return _FakeSession


def test_ollama_5xx_is_retried_once(fake_ollama):
    fake_ollama.script = [(503, "upstream boom"),
                          (200, json.dumps({"message": {"content": "hi"}}))]
    out = asyncio.run(S._call_ollama({}, "gemma4:31b-cloud", 5))
    assert out["message"]["content"] == "hi"
    assert fake_ollama.script == [], "both scripted responses should be used"


def test_ollama_429_is_never_retried(fake_ollama):
    """A quota block is the thing this shim routes around; spending a retry
    on it just delays the failover that would work."""
    fake_ollama.script = [(429, "you have reached your weekly usage limit")]
    with pytest.raises(S.UpstreamFailure) as ei:
        asyncio.run(S._call_ollama({}, "gpt-oss:120b-cloud", 5))
    assert ei.value.status == 429
    assert fake_ollama.script == [], "the 429 must be consumed exactly once"


def test_ollama_retired_body_at_http_200_is_410(fake_ollama):
    fake_ollama.script = [(200, json.dumps({"error": "this model has been retired"}))]
    with pytest.raises(S.UpstreamFailure) as ei:
        asyncio.run(S._call_ollama({}, "kimi-k2.5:cloud", 5))
    assert ei.value.status == 410


# --- stream pumps ----------------------------------------------------------

class _FakeContent:
    def __init__(self, chunks):
        self._chunks = chunks

    async def iter_any(self):
        for c in self._chunks:
            yield c


class _FakeUpstream:
    def __init__(self, chunks):
        self.content = _FakeContent(chunks)


class _FakeOut:
    def __init__(self):
        self.chunks: list = []

    async def write(self, data):
        self.chunks.append(data)


def _sse(*deltas):
    return b"".join(
        b"data: " + json.dumps({"choices": [d]}).encode() + b"\n"
        for d in deltas)


def test_empty_nim_stream_raises_instead_of_being_sealed_as_done():
    """A truncated stream used to get a synthetic done:true, so the gateway
    stored an empty assistant turn and the failure read as a reply."""
    out = _FakeOut()
    up = _FakeUpstream([_sse({"delta": {}})])
    with pytest.raises(S.UpstreamFailure) as ei:
        asyncio.run(S._pump_nim_sse(up, out, "nvidia/x"))
    assert ei.value.status == 502
    assert out.chunks == [], "no done:true may be written for an empty stream"


def test_a_partial_answer_is_kept_not_turned_into_an_error():
    """Content without a terminal marker is still a usable answer; failing it
    would turn a working stream into an outage."""
    out = _FakeOut()
    up = _FakeUpstream([_sse({"delta": {"content": "hey"}})])
    asyncio.run(S._pump_nim_sse(up, out, "nvidia/x"))
    written = b"".join(out.chunks).decode()
    assert "hey" in written
    assert '"done": true' in written


def test_a_normal_nim_stream_reports_its_finish_reason():
    out = _FakeOut()
    up = _FakeUpstream([_sse({"delta": {"content": "hey"}}, {"finish_reason": "stop"}),
                        b"data: [DONE]\n"])
    asyncio.run(S._pump_nim_sse(up, out, "nvidia/x"))
    written = b"".join(out.chunks).decode().strip().splitlines()
    assert json.loads(written[-1])["done_reason"] == "stop"


def test_ollama_quota_error_mid_stream_is_surfaced():
    out = _FakeOut()
    up = _FakeUpstream([b'{"error":"you have reached your weekly usage limit"}\n'])
    with pytest.raises(S.UpstreamFailure) as ei:
        asyncio.run(S._pump_ollama_ndjson(up, out, "gemma4:31b-cloud"))
    assert ei.value.status == 429
    assert out.chunks == []


def test_a_normal_ollama_chunk_passes_through_untouched():
    chunk = json.dumps({"message": {"content": "hey"}, "done": False}).encode() + b"\n"
    out = _FakeOut()
    asyncio.run(S._pump_ollama_ndjson(_FakeUpstream([chunk]), out, "gemma4:31b-cloud"))
    assert b"".join(out.chunks) == chunk


def test_the_word_error_in_content_does_not_trip_the_ollama_pump():
    """In NDJSON the model's own text is JSON-escaped, so an unescaped
    `"error"` byte sequence can only be a key. This pins that reasoning."""
    chunk = json.dumps({"message": {"content": 'the word "error" here'}}).encode() + b"\n"
    assert b'"error"' not in chunk
    out = _FakeOut()
    asyncio.run(S._pump_ollama_ndjson(_FakeUpstream([chunk]), out, "gemma4:31b-cloud"))
    assert b"".join(out.chunks) == chunk
