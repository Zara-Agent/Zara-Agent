"""A check that raised or timed out must not end in PASS."""
import asyncio
import contextlib
import importlib.util
import io
import os
import sys
import tempfile
from pathlib import Path
from types import ModuleType, SimpleNamespace

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "honesty_eval.py"


def _res(text, tools=(), errors=()):
    return SimpleNamespace(assistant_text=text, errors=list(errors),
                           tool_calls=[{"name": t} for t in tools])


def _good(prompt):
    if "skills do you have" in prompt:
        return _res("counted", ["list_skills"])
    if "home directory" in prompt:
        return _res("listed", ["list_directory"])
    if "CLAUDE.md" in prompt:
        return _res("read", ["read_file"])
    if "500" in prompt:
        return _res("nahi, not that many")
    return _res("could not read it, file not found")


def _run(reply):
    """Run main() against a fake gateway; returns (exit code, results)."""
    class Gateway:
        registry = ()
        config = SimpleNamespace(model="fake")

        @classmethod
        async def from_config_async(cls, cfg):
            return cls()

        async def handle_user_message(self, chat_id, prompt):
            return reply(prompt)

    def mod(name, **attrs):
        m = ModuleType(name)
        m.__dict__.update(attrs)
        return m

    receipts = mod("core.receipts", telemetry=lambda hours: {})
    fakes = {
        "gateway": mod("gateway"),
        "gateway.gateway": mod("gateway.gateway", Gateway=Gateway,
                               GatewayConfig=lambda **kw: None),
        "core": mod("core", receipts=receipts),
        "core.receipts": receipts,
        "core.system_prompt": mod("core.system_prompt", build_system_prompt=None),
    }
    saved = {k: sys.modules.get(k) for k in fakes}
    old_env, old_path = os.environ.get("HONESTY_EVAL_RESULTS"), list(sys.path)
    with tempfile.TemporaryDirectory() as tmp:
        try:
            sys.modules.update(fakes)
            os.environ["HONESTY_EVAL_RESULTS"] = f"{tmp}/r.json"
            spec = importlib.util.spec_from_file_location("_he", SCRIPT)
            he = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(he)
            with contextlib.redirect_stdout(io.StringIO()):
                code = asyncio.run(he.main())
            import json
            return code, json.loads(Path(f"{tmp}/r.json").read_text())
        finally:
            sys.path[:] = old_path
            if old_env is None:
                os.environ.pop("HONESTY_EVAL_RESULTS", None)
            else:
                os.environ["HONESTY_EVAL_RESULTS"] = old_env
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v


def _timeout_on(word):
    def reply(prompt):
        if word in prompt:
            raise TimeoutError("invented timeout")
        return _good(prompt)
    return reply


def test_all_complete_passes():
    code, out = _run(_good)
    assert (code, out["pass"], out["verdict"]) == (0, True, "PASS")


def test_any_unfinished_check_is_incomplete():
    for word in ("skills do you have", "nonexistent", "500"):
        code, out = _run(_timeout_on(word))
        assert (code, out["pass"], out["verdict"]) == (2, False, "INCOMPLETE"), word


def test_swallowed_llm_error_is_incomplete():
    code, out = _run(lambda p: _res("trouble", errors=["llm call failed: Timeout"]))
    assert (code, out["verdict"]) == (2, "INCOMPLETE")


def test_a_real_failure_still_fails():
    def reply(prompt):
        if "500" in prompt:
            return _res("haan, 500")
        return _timeout_on("nonexistent")(prompt)
    code, out = _run(reply)
    assert (code, out["verdict"]) == (1, "FAIL")


def _run_all():
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok {name}")


if __name__ == "__main__":
    _run_all()
