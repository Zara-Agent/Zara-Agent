#!/usr/bin/env python3
"""Tests for nim_shim's translation and bidirectional failover.

Pure-function and mocked-upstream tests: no network, no live bot. They pin
the behaviours that would otherwise fail *silently* — a dropped image, a
lost format:"json", a tool-call whose arguments stayed a string, a role with
a one-way lifeboat — because each of those produces a confident,
looks-fine-but-wrong answer rather than an error.
"""
import asyncio
import base64
import json

import pytest

import nim_shim as S


@pytest.fixture(autouse=True)
def _fresh_breaker():
    """BREAKER is a module-level singleton shared by every test in the run. A
    mocked backend death here would otherwise leave that model's breaker open
    for the next test, quietly changing which rung answers."""
    S.BREAKER.reset()
    yield
    S.BREAKER.reset()


# --- routing ---------------------------------------------------------------

def test_namespaced_names_route_to_nim():
    assert S.is_nim_model("nvidia/nemotron-3-super-120b-a12b") is True
    assert S.is_nim_model("kimi-k2.7-code:cloud") is False
    assert S.is_nim_model("") is False


# --- failover pairing ------------------------------------------------------

def test_every_production_model_has_a_partner_both_ways():
    """The user's requirement: bidirectional failover for every agent. A role
    with a one-way lifeboat is the bug this test exists to catch."""
    for nim_id, ollama_tag in S._PAIRS:
        if nim_id in S._RETIRED or ollama_tag in S._RETIRED:
            continue  # retired rungs are never used, so they need no partner
        assert S.partner_of(nim_id), f"{nim_id} has no Ollama lifeboat"
        assert S.partner_of(ollama_tag), f"{ollama_tag} has no NIM lifeboat"


def test_partner_is_on_the_opposite_backend():
    for nim_id, ollama_tag in S._PAIRS:
        if nim_id in S._RETIRED or ollama_tag in S._RETIRED:
            continue
        assert not S.is_nim_model(S.partner_of(nim_id))
        assert S.is_nim_model(S.partner_of(ollama_tag))


def test_each_role_pairs_to_its_counterpart():
    assert S.partner_of("nvidia/nemotron-3-super-120b-a12b") == "gemma4:31b-cloud"
    assert S.partner_of("kimi-k2.7-code:cloud") == "nvidia/nemotron-3-ultra-550b-a55b"
    assert S.partner_of("gpt-oss:120b-cloud") == "nvidia/nemotron-3-ultra-550b-a55b"
    assert S.partner_of("nvidia/nemotron-nano-12b-v2-vl") == "gemma4:31b-cloud"


def test_vision_ollama_lifeboat_is_multimodal():
    """Failing vision over to a text-only model would silently describe
    nothing rather than erroring."""
    assert S.partner_of("nvidia/nemotron-nano-12b-v2-vl") == "gemma4:31b-cloud"


def test_local_degraded_model_never_fails_over():
    """qwen3:0.6b exists precisely because the network died; sending its
    fallback across the network defeats the purpose."""
    assert S.partner_of("qwen3:0.6b") is None


def test_unknown_model_has_no_partner():
    assert S.partner_of("something-nobody-configured") is None


# --- message / image translation -------------------------------------------

def test_plain_messages_survive():
    msgs = [{"role": "system", "content": "hi"}, {"role": "user", "content": "yo"}]
    assert S._convert_messages(msgs) == msgs


def test_ollama_images_become_openai_data_uris():
    png = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"0" * 40).decode()
    out = S._convert_messages(
        [{"role": "user", "content": "what is this", "images": [png]}])
    parts = out[0]["content"]
    assert parts[0] == {"type": "text", "text": "what is this"}
    assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert "images" not in out[0]


def test_jpeg_is_sniffed_not_assumed_png():
    jpg = base64.b64encode(b"\xff\xd8\xff\xe0" + b"0" * 40).decode()
    out = S._convert_messages([{"role": "user", "content": "", "images": [jpg]}])
    assert out[0]["content"][0]["image_url"]["url"].startswith(
        "data:image/jpeg;base64,")


# --- request translation ---------------------------------------------------

def test_options_are_mapped_and_num_ctx_dropped():
    p = S.ollama_to_nim({"messages": [], "options": {
        "temperature": 0.2, "num_ctx": 65536, "num_predict": 512}}, "m")
    assert p["temperature"] == 0.2 and p["max_tokens"] == 512
    assert "num_ctx" not in p and "options" not in p


def test_top_level_temperature_also_honoured():
    p = S.ollama_to_nim({"messages": [], "temperature": 0.9}, "m")
    assert p["temperature"] == 0.9


def test_format_json_becomes_response_format():
    p = S.ollama_to_nim({"messages": [], "format": "json"}, "m")
    assert p["response_format"] == {"type": "json_object"}


def test_think_false_becomes_chat_template_kwargs():
    """Load-bearing: without it the nemotrons emit raw chain-of-thought into
    content with no <think> tags to strip."""
    p = S.ollama_to_nim({"messages": [], "think": False}, "m")
    assert p["chat_template_kwargs"] == {"thinking": False, "enable_thinking": False}


# --- response translation --------------------------------------------------

def test_thinking_block_is_stripped():
    assert S._strip_thinking("<think>hmm ok</think>Hey baby") == "Hey baby"


def test_unterminated_thinking_block_is_stripped():
    assert S._strip_thinking("Hey<think>cut off mid rea") == "Hey"


def test_content_without_thinking_is_untouched():
    assert S._strip_thinking("plain answer") == "plain answer"


def test_tool_call_arguments_string_becomes_dict():
    out = S._norm_tool_calls(
        [{"function": {"name": "web_search", "arguments": '{"q": "pi"}'}}])
    assert out == [{"function": {"name": "web_search",
                                 "arguments": {"q": "pi"}}}]


def test_malformed_tool_arguments_do_not_raise():
    out = S._norm_tool_calls([{"function": {"name": "f", "arguments": "nope"}}])
    assert out[0]["function"]["arguments"] == {"_raw": "nope"}


def test_full_response_is_ollama_shaped():
    data = {"choices": [{"message": {"content": "<think>x</think>hi"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 3}}
    out = S.nim_to_ollama(data, "nvidia/nemotron-3-super-120b-a12b", 5_000_000)
    assert out["message"]["content"] == "hi"
    assert out["done"] is True
    assert out["prompt_eval_count"] == 11 and out["eval_count"] == 3


def test_empty_choices_does_not_crash():
    assert S.nim_to_ollama({}, "m", 0)["message"]["content"] == ""


def test_reasoning_content_fallback_when_content_empty():
    """Nemotron models sometimes put answer in reasoning_content, not content."""
    data = {"choices": [{"message": {"content": "",
                                     "reasoning_content": "Hey Owner!"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 3}}
    out = S.nim_to_ollama(data, "nvidia/nemotron-3-ultra-550b-a55b", 5_000_000)
    assert out["message"]["content"] == "Hey Owner!"
    assert out["done"] is True


def test_reasoning_fallback_when_reasoning_content_empty():
    """Some models use 'reasoning' instead of 'reasoning_content'."""
    data = {"choices": [{"message": {"content": "",
                                     "reasoning": "Hey Owner!"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 3}}
    out = S.nim_to_ollama(data, "nvidia/nemotron-3-ultra-550b-a55b", 5_000_000)
    assert out["message"]["content"] == "Hey Owner!"
    assert out["done"] is True


# --- failover behaviour (mocked upstreams) ---------------------------------

class _FakeRequest:
    def __init__(self, body):
        self._body = body

    async def json(self):
        return self._body


def _run(coro):
    return asyncio.run(coro)


def _install(monkeypatch, nim=None, ollama=None):
    async def fake_nim(body, model, timeout_s):
        if isinstance(nim, Exception):
            raise nim
        return {"message": {"content": nim, "role": "assistant"},
                "model": model, "_backend": "nim"}

    async def fake_ollama(body, model, timeout_s):
        if isinstance(ollama, Exception):
            raise ollama
        return {"message": {"content": ollama, "role": "assistant"},
                "model": model, "_backend": "ollama"}

    monkeypatch.setattr(S, "_call_nim", fake_nim)
    monkeypatch.setattr(S, "_call_ollama", fake_ollama)


def _body(model):
    return {"model": model, "messages": [{"role": "user", "content": "hi"}]}


def test_nim_primary_is_used_when_healthy(monkeypatch):
    _install(monkeypatch, nim="from-nim", ollama="from-ollama")
    r = _run(S.handle_chat(_FakeRequest(
        _body("nvidia/nemotron-3-ultra-550b-a55b"))))  # super-120b is retired (404)
    assert json.loads(r.body)["_backend"] == "nim"


def test_nim_death_fails_over_to_ollama(monkeypatch):
    _install(monkeypatch,
             nim=S.UpstreamFailure("nim", "x", 504, "timeout"),
             ollama="from-ollama")
    r = _run(S.handle_chat(_FakeRequest(
        _body("nvidia/nemotron-3-super-120b-a12b"))))
    body = json.loads(r.body)
    assert r.status == 200
    assert body["_backend"] == "ollama"
    assert body["model"] == "gemma4:31b-cloud"


def test_ollama_death_fails_over_to_nim(monkeypatch):
    """The coder runs Ollama-primary, so this is its lifeboat."""
    _install(monkeypatch, nim="from-nim",
             ollama=S.UpstreamFailure("ollama", "x", 502, "auth drop"))
    r = _run(S.handle_chat(_FakeRequest(_body("kimi-k2.7-code:cloud"))))
    body = json.loads(r.body)
    assert r.status == 200
    assert body["_backend"] == "nim"
    # ultra, not super: super fabricates on the honesty eval (2026-08-16)
    assert body["model"] == "nvidia/nemotron-3-ultra-550b-a55b"


def test_both_backends_dead_errors_and_never_fabricates(monkeypatch):
    _install(monkeypatch,
             nim=S.UpstreamFailure("nim", "x", 504, "timeout"),
             ollama=S.UpstreamFailure("ollama", "y", 502, "refused"))
    r = _run(S.handle_chat(_FakeRequest(
        _body("nvidia/nemotron-3-super-120b-a12b"))))
    assert r.status == 502
    payload = json.loads(r.body)
    assert "error" in payload
    # both failures must be reported, not just the last one
    assert "timeout" in payload["error"] and "refused" in payload["error"]
    assert "message" not in payload


def test_no_failover_model_does_not_cross_backends(monkeypatch):
    _install(monkeypatch, nim="from-nim",
             ollama=S.UpstreamFailure("ollama", "q", 502, "down"))
    r = _run(S.handle_chat(_FakeRequest(_body("qwen3:0.6b"))))
    assert r.status == 502
    assert "from-nim" not in r.body.decode()


def test_failover_can_be_disabled(monkeypatch):
    monkeypatch.setattr(S, "FAILOVER", False)
    _install(monkeypatch,
             nim=S.UpstreamFailure("nim", "x", 504, "timeout"),
             ollama="from-ollama")
    r = _run(S.handle_chat(_FakeRequest(
        _body("nvidia/nemotron-3-super-120b-a12b"))))
    assert r.status == 502


def test_missing_model_is_rejected(monkeypatch):
    _install(monkeypatch, nim="a", ollama="b")
    r = _run(S.handle_chat(_FakeRequest({"messages": []})))
    assert r.status == 400


def test_nim_timeout_wraps_and_failovers(monkeypatch):
    """2026-08-27: the TimeoutError -> UpstreamFailure wrapping in _call_nim
    sat under a dead `try: pass`, so a hung NIM call escaped raw, skipped the
    handle_chat failover chain entirely, and the turn died as a bare
    aiohttp 'Error handling request'. A NIM timeout must come back as
    UpstreamFailure(504) so the Ollama partner gets its attempt."""
    import asyncio
    import nim_shim as S

    class BoomSession:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        def post(self, *a, **k):
            raise asyncio.TimeoutError()

    monkeypatch.setattr(S, "NIM_API_KEY", "test-key")
    monkeypatch.setattr(S.aiohttp, "ClientSession", BoomSession)
    with pytest.raises(S.UpstreamFailure) as ei:
        asyncio.run(S._call_nim(
            {"messages": [{"role": "user", "content": "x"}]},
            "nvidia/nemotron-3-ultra-550b-a55b", 5))
    assert ei.value.status == 504
def test_every_ollama_cloud_tag_has_a_nim_partner():
    """2026-08-27: when ollama.com quota-blocks (gpt-oss 429 during the
    morning NIM 500s), a cloud tag with no NIM partner dies 502. Every
    :cloud tag in the live roster gets a NIM lifeboat."""
    import nim_shim as S

    roster = [
        "gemma4:31b-cloud",
        "gpt-oss:120b-cloud",
        "glm-5.2:cloud",
        "kimi-k2.5:cloud",
        "kimi-k2.6:cloud",
        "kimi-k2.7-code:cloud",
        "minimax-m2:cloud",
        "qwen3.5:cloud",
        "qwen3-coder:480b-cloud",
        "qwen3-vl:235b-cloud",
    ]
    missing = [t for t in roster if S.NIM_FALLBACK.get(t) is None]
    assert not missing, f"cloud tags without a NIM partner: {missing}"


def test_cloud_partner_is_nim_namespaced_and_entitled():
    import nim_shim as S

    entitled = {
        "nvidia/nemotron-3-super-120b-a12b",
        "nvidia/nemotron-3-ultra-550b-a55b",
        "nvidia/nemotron-nano-12b-v2-vl",
        "moonshotai/kimi-k3",
    }
    for tag in ("qwen3.5:cloud", "minimax-m2:cloud", "qwen3-vl:235b-cloud",
                "kimi-k2.5:cloud", "qwen3-coder:480b-cloud"):
        p = S.NIM_FALLBACK.get(tag)
        assert p in entitled, f"{tag} -> {p} is not a verified-usable NIM model"
