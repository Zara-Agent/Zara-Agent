"""The web app must get the full gateway, not fall back to the bare one."""
import asyncio

import gateway.gateway as gg
import zara_server_app.gateway as web


def test_full_web_gateway_builds(monkeypatch):
    async def fake_llm(url, **kw):
        async def llm(*a, **k):
            return {}
        return llm

    monkeypatch.setattr(gg, "ollama_llm", fake_llm)
    gw = asyncio.run(web._build_pwa_gateway())
    assert isinstance(gw, gg.Gateway)
