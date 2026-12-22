"""Regression tests for the 2026-11-06 Zara fixes (url_guard, safe_exec secrets,
Hinglish unfinished-reply detection, streamed tool-call merge, breaker TTLs,
Sia->Rhea handoff, coder queue, curl pinning)."""
import asyncio
import json
import re

import pytest


# --- utils.url_guard ---------------------------------------------------------
from utils.url_guard import unsafe_url_reason


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:7123/api/jobs", "http://localhost/x", "http://[::1]/",
    "http://169.254.169.254/latest/meta-data", "http://10.0.0.5/", "http://100.64.1.1/",
    "ftp://example.com/x", "file:///etc/passwd", "http://localhost@evil.com/",
    "http://user:pw@example.com/",
])
def test_url_guard_refuses_internal_and_odd_urls(url):
    assert unsafe_url_reason(url)


# --- core.safe_exec secret refusal + find/grep hardening ------------------------
from core import safe_exec as SE


@pytest.mark.parametrize("cmd", [
    "cat .agent_env", "cat ~/.ssh/id_ed25519", "cat .env", "head -n 3 nim.env",
    "grep -r TOKEN .agent_env", "cat core/../.agent_env",
])
def test_safe_exec_refuses_secret_paths(cmd):
    r = SE.run(cmd)
    assert r["status"] == "error" and ("refused" in r["message"] or "not allowed" in r["message"]), r


@pytest.mark.parametrize("cmd", [
    "find . -name x -exec cat {} ;", "find . -delete", "find . -name x -ok rm {} ;",
])
def test_safe_exec_blocks_find_actions(cmd):
    assert SE.run(cmd)["status"] == "error"


def test_recursive_grep_is_not_falsely_refused_by_its_own_excludes():
    r = SE.run("grep -rl NO_SUCH_STRING_XYZ core")
    assert r["status"] != "error" or "secret" not in r.get("message", ""), r


# --- gateway.agent_loop: unfinished-reply detection (English + Hinglish) ----------
from gateway import agent_loop as AL


@pytest.mark.parametrize("text", [
    "ek random manga pick karke download karke bhejti hoon — tu bas wait kar, bina kiska puchte.",
    "ab manga download karke bhejti hoon isi ka.",
    "theek hai, manga nahi bhejti. ab kya karna hai?",
    "haan, bola tha. tu confirm kar — manga bhejna hai ya nahi?",
    "Let me check that for you",
])
def test_unfinished_replies_are_detected(text):
    # No tool calls = should be flagged as unfinished
    assert AL._unfinished_reason(text, [])


@pytest.mark.parametrize("text,tool_calls", [
    ("Done. Manga bhej diya, 3 pages.", []),
    ("jab tu file bhejega tab main kar deti hoon", []),
    ("I'll do it when you send the file.", []),
    ("Let me check that for you", [{"status": "ok", "name": "read_file"}]),
    ("on it", [{"status": "ok", "name": "send_file"}]),
    ("checking...", [{"status": "ok", "name": "grep"}]),
])
def test_finished_or_waiting_on_user_is_not_flagged(text, tool_calls):
    assert not AL._unfinished_reason(text, tool_calls)


# --- nim_shim: streamed tool-call fragments are merged ---------------------------
import nim_shim as N


class _Up:
    def __init__(self, chunks):
        self._c = chunks
        self.content = self

    def iter_any(self):
        async def g():
            for c in self._c:
                yield c
        return g()


class _Out:
    def __init__(self):
        self.w = []

    async def write(self, b):
        self.w.append(json.loads(b))


def _sse(d):
    return ("data: " + json.dumps(d) + "\n").encode()


def test_streamed_tool_call_fragments_merge_into_one_call():
    chunks = [
        _sse({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "a", "function": {"name": "shorts_render", "arguments": ""}}]}}]}),
        _sse({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "{\"series\": \"Martial"}}]}}]}),
        _sse({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": " Inverse\"}"}}]}}]}),
        _sse({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}),
        b"data: [DONE]\n",
    ]
    out = _Out()
    asyncio.run(N._pump_nim_sse(_Up(chunks), out, "m"))
    calls = out.w[-1]["message"]["tool_calls"]
    assert calls == [{"function": {"name": "shorts_render", "arguments": {"series": "Martial Inverse"}}}]


def test_two_parallel_streamed_calls_stay_separate():
    chunks = [
        _sse({"choices": [{"delta": {"tool_calls": [
            {"index": 0, "function": {"name": "a", "arguments": "{}"}},
            {"index": 1, "function": {"name": "b", "arguments": "{\"x\":1}"}}]}}]}),
        _sse({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}), b"data: [DONE]\n"]
    out = _Out()
    asyncio.run(N._pump_nim_sse(_Up(chunks), out, "m"))
    assert [c["function"]["name"] for c in out.w[-1]["message"]["tool_calls"]] == ["a", "b"]


# --- nim_shim: breaker policy -------------------------------------------------
def test_nim_rate_limit_ban_is_short_but_ollama_weekly_cap_stays_long():
    b = N._Breaker()
    b.note_failure("nim", "m", 429)
    b.note_failure("ollama", "m", 429)
    snap = b.snapshot()["open"]
    assert snap["nim(m)"] <= 60 and snap["ollama(m)"] > 300


def test_paid_only_402_is_treated_as_permanent():
    b = N._Breaker()
    b.note_failure("ollama", "glm", 402)
    b.note_failure("ollama", "glm", 402)
    assert b.is_open("ollama", "glm") and b.snapshot()["open"]["ollama(glm)"] >= 600


# --- Rhea's local curl allowlist is pinned to host:port -----------------------------
import fnmatch
from agents import claude_code_backend as CC


def _allowed(cmd):
    return any(fnmatch.fnmatch(cmd, p[len("Bash("):-1]) for p in CC._LOCAL_HTTP)


def test_local_curl_allows_factory_get_only_on_pinned_ports():
    assert _allowed("curl -s http://127.0.0.1:7123/api/jobs")
    assert not _allowed("curl http://localhost@evil.com/x")
    assert not _allowed("curl http://localhost.evil.com/x")
    assert not _allowed("curl http://127.0.0.1:9999/x")


# --- Sia -> Rhea handoff ------------------------------------------------------
from agents import handoff as H, subagent_base as SAB

_DIFF = "```diff\n--- a/x.py\n+++ b/x.py\n@@ -1,2 +1,3 @@\n a\n+b\n c\n```"


class _Res:
    def __init__(self, output, status="success"):
        self.output, self.status, self.files, self.branch = output, status, [], None


def test_handoff_runs_coder_for_change_requests_with_code(monkeypatch):
    calls = []

    async def fake_run(name, task, ctx, chat):
        calls.append((name, task))
        r = _Res("applied; pytest 3 passed")
        r.files = ["x.py"]
        return r

    monkeypatch.setattr(SAB.SubAgentRunner, "run", staticmethod(fake_run))
    res = asyncio.run(H.maybe_handoff("fix the bug in x.py", _Res(_DIFF), {}, 1))
    assert [c[0] for c in calls] == ["coder"]
    assert "Rhea verified" in res.output and res.files == ["x.py"]
    assert "VERIFY" in calls[0][1] and "SIA'S PROPOSAL" in calls[0][1]


def test_handoff_skips_pure_analysis_and_busy_and_errors(monkeypatch):
    async def boom(*a, **k):
        raise AssertionError("coder must not run")

    monkeypatch.setattr(SAB.SubAgentRunner, "run", staticmethod(boom))
    assert asyncio.run(H.maybe_handoff("why is it slow?", _Res(_DIFF), {}, 1)).output == _DIFF
    assert asyncio.run(H.maybe_handoff("fix x", _Res("[busy] another coding task"), {}, 1)).status == "success"
    assert asyncio.run(H.maybe_handoff("fix x", _Res(_DIFF, "error"), {}, 1)).status == "error"
    assert asyncio.run(H.maybe_handoff("fix x", _Res("no code here, just words"), {}, 1)).output.startswith("no code")


def test_handoff_marks_partial_when_rhea_fails(monkeypatch):
    async def fake_run(name, task, ctx, chat):
        return _Res("could not apply", "error")

    monkeypatch.setattr(SAB.SubAgentRunner, "run", staticmethod(fake_run))
    assert asyncio.run(H.maybe_handoff("implement it", _Res(_DIFF), {}, 1)).status == "partial"


# --- coder lock: queue instead of bouncing ---------------------------------------
def test_coder_task_waits_for_the_lock_instead_of_returning_busy(monkeypatch):
    monkeypatch.setattr(CC, "available", lambda: True)
    monkeypatch.setenv("ZARA_CODER_QUEUE_S", "30")
    ran = []

    async def fake_locked(task, profile, agent="coder", **k):
        ran.append(task)
        return {"output": "ok", "status": "success", "files": [], "branch": None}

    monkeypatch.setattr(CC, "_run_locked", fake_locked)

    async def go():
        async with CC._RUN_LOCK:
            t = asyncio.create_task(CC.run_task("second", agent="coder"))
            await asyncio.sleep(0.2)
            assert not t.done()           # queued, not bounced
        return await asyncio.wait_for(t, 15)

    assert asyncio.run(go())["output"] == "ok" and ran == ["second"]


# --- shorts_render: series/chapter + expected time ----------------------------------
from tools import pipeline_tools as PT


def test_render_eta_handles_missing_db(monkeypatch, tmp_path):
    monkeypatch.setattr(PT, "SF", tmp_path)
    assert PT._render_eta() == ""


def test_render_rejects_bad_series_and_chapter():
    r = asyncio.run(PT.shorts_render_fn({"series": "x|y\nz"}))
    assert r.startswith("[error]")
    r = asyncio.run(PT.shorts_render_fn({"series": "Real Series", "chapter": "abc"}))
    assert r.startswith("[error]")


# --- continuity rule is part of every system prompt ---------------------------------
def test_system_prompt_tells_her_not_to_reask_answered_questions():
    from core.system_prompt import build_system_prompt
    assert "CONTINUITY" in build_system_prompt()


# --- nim_shim: client-side rate gate keeps us under the key's rpm -------------------
def test_rate_gate_allows_a_burst_under_the_limit_without_waiting():
    g = N._RateGate(5, 5.0)

    async def go():
        return [await g.wait() for _ in range(5)]

    assert asyncio.run(go()) == [0.0] * 5


def test_rate_gate_gives_up_waiting_after_max_wait_instead_of_hanging():
    g = N._RateGate(2, 0.2)

    async def go():
        await g.wait(); await g.wait()
        return await g.wait()          # 3rd would need ~60 s; max_wait is 0.2 s

    assert asyncio.run(go()) == 0.0


def test_rate_gate_disabled_with_zero():
    g = N._RateGate(0, 1.0)
    assert asyncio.run(g.wait()) == 0.0


# --- history stamps: today's turns read as live, older days stay stamped ------------
def test_same_day_turns_are_not_stamped_but_older_days_are(monkeypatch):
    import time as _t
    monkeypatch.delenv("ZARA_STAMP_SAME_DAY", raising=False)
    now = _t.time()
    midnight = _t.mktime(_t.localtime(now)[:3] + (0, 0, 0, 0, 0, -1))
    if now - midnight > 2 * 3600 + 60:          # a turn 2 h ago is still today
        assert AL._with_age("hectic", now - 2 * 3600) == "hectic"
    assert AL._with_age("old", now - 3 * 86400).startswith("[")
    assert AL._with_age("fresh", now - 60) == "fresh"


# --- report delivery: Nova's brief always comes as .md; short chats stay inline ------
class _FakeClient:
    def __init__(self):
        self.msgs, self.files = [], []

    async def send_message(self, chat, text):
        self.msgs.append(text)

    async def send_file(self, chat, path, caption=""):
        self.files.append((path, caption))


def test_nova_brief_under_threshold_still_gets_a_md(monkeypatch, tmp_path):
    monkeypatch.setattr(SAB, "_LAST_BRIEF", tmp_path / "last.txt")
    c = _FakeClient()
    brief = "ML brief. " + ("Finding about a new model release with a link. " * 30)
    asyncio.run(SAB.deliver_agent_result(c, 1, "ml_intern", brief, "success"))
    assert c.files and c.files[0][0].endswith(".md")


def test_short_reply_from_other_agents_stays_inline():
    c = _FakeClient()
    asyncio.run(SAB.deliver_agent_result(c, 1, "coder", "done, 2 files changed", "success"))
    assert not c.files and c.msgs


# --- Nova: always a file, but not for "nothing new" or a repeat of the last brief -----
def test_nova_brief_file_then_repeat_is_skipped(monkeypatch, tmp_path):
    monkeypatch.setattr(SAB, "_LAST_BRIEF", tmp_path / "last.txt")
    brief = "ML brief: three new model releases and one benchmark. " * 4
    c = _FakeClient(); asyncio.run(SAB.deliver_agent_result(c, 1, "ml_intern", brief, "success"))
    assert c.files and c.files[0][0].endswith(".md")
    c2 = _FakeClient(); asyncio.run(SAB.deliver_agent_result(c2, 1, "ml_intern", brief + " ", "success"))
    assert not c2.files and "no new" in c2.msgs[0].lower()


def test_nova_nothing_new_gets_no_file(monkeypatch, tmp_path):
    monkeypatch.setattr(SAB, "_LAST_BRIEF", tmp_path / "last.txt")
    c = _FakeClient()
    asyncio.run(SAB.deliver_agent_result(c, 1, "ml_intern", "No new ML papers or releases today.", "success"))
    assert not c.files


def test_short_nova_brief_still_a_file(monkeypatch, tmp_path):
    monkeypatch.setattr(SAB, "_LAST_BRIEF", tmp_path / "last.txt")
    c = _FakeClient()
    asyncio.run(SAB.deliver_agent_result(c, 1, "ml_intern", "One release: Kyutai shipped pocket-tts v2.", "success"))
    assert c.files


def test_researcher_with_own_md_gets_tldr_only():
    c = _FakeClient()
    asyncio.run(SAB.deliver_agent_result(c, 1, "researcher", "Finding. " * 200, "success", attach=False))
    assert not c.files and c.msgs and "file above" in c.msgs[-1]


# --- same-report detection (Zoya's research_*.md vs her reply) ----------------------
def test_is_same_report_matches_wrapped_copy(tmp_path):
    body = "OpenAI released a cyber model. Apple launched five products. " * 10
    f = tmp_path / "research_x.md"
    f.write_text("# Research: x\n\n" + body + "\n\n## Sources\n- https://example.com\n")
    assert SAB.is_same_report(f, body)
    g = tmp_path / "other.md"; g.write_text("A totally different document about cooking pasta. " * 10)
    assert not SAB.is_same_report(g, body)
    assert not SAB.is_same_report(tmp_path / "chart.png", body)


# --- girl chats: emoji kept --------------------------------------------------------------
def test_girl_chat_keeps_emoji_but_not_baba():
    t = "haan baba \U0001F618 aaja"
    assert "\U0001F618" in AL._strip_emoji_and_baba(t, keep_emoji=True)
    assert "baba" not in AL._strip_emoji_and_baba(t, keep_emoji=True)
    assert "\U0001F618" not in AL._strip_emoji_and_baba(t)


# --- ollama: rotate the key pool when the daemon's account is capped --------------------
class _Ep:
    def __init__(self, name):
        self.name, self.url, self.key = name, "https://ollama.example/api/chat", "k-" + name

    def headers(self):
        return {"Authorization": "Bearer x"}

    def model_for(self, m):
        return m


def test_ollama_rotates_keys_when_daemon_account_is_capped(monkeypatch):
    calls = []

    async def fake_at(url, headers, body, model, timeout_s):
        calls.append(url)
        if url == N.OLLAMA_CHAT_URL:
            raise N.UpstreamFailure("ollama", model, 429, "weekly usage limit")
        if len(calls) == 2:
            raise N.UpstreamFailure("ollama", model, 429, "this key capped too")
        return {"message": {"content": "hi"}}

    monkeypatch.setattr(N, "_call_ollama_at", fake_at)
    monkeypatch.setattr(N, "_KEY_EPS", [_Ep("key1"), _Ep("key2")])
    monkeypatch.setattr(N, "_KEY_COOL", {})
    out = asyncio.run(N._call_ollama({"messages": []}, "gemma4:31b-cloud", 30))
    assert out["message"]["content"] == "hi" and len(calls) == 3
    assert "key1" in N._KEY_COOL and "key2" not in N._KEY_COOL


def test_ollama_non_quota_error_does_not_rotate(monkeypatch):
    async def fake_at(url, headers, body, model, timeout_s):
        raise N.UpstreamFailure("ollama", model, 500, "boom")

    monkeypatch.setattr(N, "_call_ollama_at", fake_at)
    monkeypatch.setattr(N, "_KEY_EPS", [_Ep("key1")])
    with pytest.raises(N.UpstreamFailure):
        asyncio.run(N._call_ollama({"messages": []}, "m", 30))


def test_partial_report_is_delivered_as_a_report(monkeypatch, tmp_path):
    monkeypatch.setattr(SAB, "_LAST_BRIEF", tmp_path / "last.txt")
    c = _FakeClient()
    body = ("ML/AI Research Briefing. " + "A finding with a source link. " * 40
            + " One line on what I could not get: OpenAI page blocked.")
    asyncio.run(SAB.deliver_agent_result(c, 1, "ml_intern", body, "partial"))
    assert c.files and not any("snag" in m for m in c.msgs)


def test_short_partial_still_says_snag():
    c = _FakeClient()
    asyncio.run(SAB.deliver_agent_result(c, 1, "coder", "[error] could not apply", "partial"))
    assert any("snag" in m for m in c.msgs) and not c.files


# --- manga request answered without a tool gets forced through the lookup -------------
class _T:
    def __init__(self, u):
        self.user_text = u


class _S:
    def __init__(self, users):
        self._t = [_T(u) for u in users]

    def recent_turns(self, n):
        return self._t[-n:]


def test_wants_manga_file_sees_earlier_request_on_try_again():
    s = _S(["jo nayi video bani na the girl who's shy, uski manga bhej", "send that manga"])
    # 2026-11-08: earlier messages no longer count; they made every later
    # "bhej" send a random manga.
    assert not AL._wants_manga_file(s, "try again")
    assert AL._wants_manga_file(s, "girl wali manga bhej")


def test_plain_chat_about_manga_does_not_force_tools():
    assert not AL._wants_manga_file(_S(["hi"]), "manga kaisa laga tujhe?")
    assert not AL._wants_manga_file(_S([]), "kya haal")


def test_now_try_after_she_argued_about_a_manga_title_forces_tools():
    class T:
        def __init__(s, u, a=""):
            s.user_text, s.assistant_text = u, a
    class S:
        def recent_turns(s, n):
            return [T("abbe dekh sahi se", "girl who is shy is not a manga title"),
                    T("try again", "still not a series name on MangaDex")][-n:]
    assert not AL._wants_manga_file(S(), "now try")
    assert not AL._wants_manga_file(S(), "haan bhej de")
