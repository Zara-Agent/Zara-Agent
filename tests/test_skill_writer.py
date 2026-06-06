"""Tests for skill_writer."""

import sys
import tempfile
import shutil
from pathlib import Path

sys.path.insert(0, ".")

from gateway.skill_writer import SkillSpec, create_skill, remove_skill, _validate_name, _find_function, _function_takes_ctx, _auto_skill_md


def _make_tmp_skills_dir() -> Path:
    d = Path(tempfile.mkdtemp(prefix="skill_test_"))
    return d


def test_validate_name_ok():
    assert _validate_name("send_email") is None
    assert _validate_name("web_search") is None
    assert _validate_name("a") is None


def test_validate_name_bad():
    assert _validate_name("") is not None
    assert _validate_name("Send_Email") is not None  # uppercase
    assert _validate_name("123abc") is not None      # starts with digit
    assert _validate_name("with-dash") is not None
    assert _validate_name("with space") is not None
    assert _validate_name("__init__") is not None     # reserved-ish


def test_find_function_single():
    src = '''
async def hello(args, *, ctx):
    return "hi"
'''
    name, fn = _find_function(src)
    assert name == "hello"
    assert fn is not None


def test_find_function_sync():
    src = '''
def plain(x, y):
    return x + y
'''
    name, fn = _find_function(src)
    assert name == "plain"


def test_find_function_zero():
    src = "x = 5"
    name, fn = _find_function(src)
    assert name is None


def test_find_function_multiple():
    src = '''
def a():
    pass
def b():
    pass
'''
    try:
        _find_function(src)
        assert False, "should have raised"
    except ValueError:
        pass


def test_function_takes_ctx():
    import ast
    src = "async def f(args, *, ctx): pass"
    _, fn = _find_function(src)
    assert _function_takes_ctx(fn)

    src2 = "def f(x, y, ctx=None): pass"
    _, fn2 = _find_function(src2)
    assert _function_takes_ctx(fn2)

    src3 = "def f(x, y): pass"
    _, fn3 = _find_function(src3)
    assert not _function_takes_ctx(fn3)


def test_create_skill_happy_path():
    skills_dir = _make_tmp_skills_dir()
    try:
        spec = SkillSpec(
            name="echo_skill",
            description="Echoes the message back.",
            parameters={"type": "object", "properties": {"msg": {"type": "string"}}, "required": ["msg"]},
            tools_py='''
async def echo_skill(args, *, ctx):
    return f"echo: {args.get('msg', '')}"
''',
        )
        ok, msg = create_skill(spec, skills_dir=skills_dir)
        assert ok, msg
        assert "created" in msg.lower()
        # files exist
        assert (skills_dir / "echo_skill" / "tools.py").exists()
        assert (skills_dir / "echo_skill" / "SKILL.md").exists()
        # can be imported
        import importlib.util
        spec_obj = importlib.util.spec_from_file_location(
            "echo_skill_mod", str(skills_dir / "echo_skill" / "tools.py")
        )
        m = importlib.util.module_from_spec(spec_obj)
        spec_obj.loader.exec_module(m)
        assert hasattr(m, "echo_skill")
    finally:
        shutil.rmtree(skills_dir, ignore_errors=True)


def test_create_skill_syntax_error():
    skills_dir = _make_tmp_skills_dir()
    try:
        spec = SkillSpec(
            name="broken",
            description="Will fail.",
            parameters={"type": "object", "properties": {}},
            tools_py="def broken(:\n  pass\n",  # syntax error
        )
        ok, msg = create_skill(spec, skills_dir=skills_dir)
        assert not ok
        assert "syntax" in msg.lower() or "error" in msg.lower()
        assert not (skills_dir / "broken").exists()
    finally:
        shutil.rmtree(skills_dir, ignore_errors=True)


def test_create_skill_name_mismatch():
    skills_dir = _make_tmp_skills_dir()
    try:
        spec = SkillSpec(
            name="my_skill",
            description="Name mismatch.",
            parameters={"type": "object", "properties": {}},
            tools_py="async def different_name(args, *, ctx): pass\n",
        )
        ok, msg = create_skill(spec, skills_dir=skills_dir)
        assert not ok
        assert "match" in msg.lower()
    finally:
        shutil.rmtree(skills_dir, ignore_errors=True)


def test_create_skill_already_exists():
    skills_dir = _make_tmp_skills_dir()
    (skills_dir / "echo_skill").mkdir()
    try:
        spec = SkillSpec(
            name="echo_skill",
            description="Duplicate.",
            parameters={"type": "object", "properties": {}},
            tools_py="async def echo_skill(args, *, ctx): pass\n",
        )
        ok, msg = create_skill(spec, skills_dir=skills_dir)
        assert not ok
        assert "exists" in msg.lower()
    finally:
        shutil.rmtree(skills_dir, ignore_errors=True)


def test_create_skill_registers_on_registry():
    from gateway import Gateway, GatewayConfig
    from gateway.agent_loop import LLMResponse

    async def mock_llm(req):
        return LLMResponse(content="x", tool_calls_raw=[], model=req.model)

    skills_dir = _make_tmp_skills_dir()
    try:
        cfg = GatewayConfig(model="x", data_dir=skills_dir.parent / "data")
        gw = Gateway(cfg, mock_llm, memory=None)
        assert "echo_skill" not in gw.registry

        spec = SkillSpec(
            name="echo_skill",
            description="Echoes back.",
            parameters={"type": "object", "properties": {"msg": {"type": "string"}}, "required": ["msg"]},
            tools_py="async def echo_skill(args, *, ctx):\n    return f'echo: {args.get(\"msg\")}'\n",
        )
        ok, msg = create_skill(spec, skills_dir=skills_dir, registry=gw.registry)
        assert ok, msg
        assert "echo_skill" in gw.registry
        # description is the spec's description
        assert gw.registry.get("echo_skill").description == "Echoes back."
    finally:
        shutil.rmtree(skills_dir, ignore_errors=True)
        import asyncio
        asyncio.run(gw.shutdown())


def test_remove_skill():
    skills_dir = _make_tmp_skills_dir()
    spec = SkillSpec(
        name="to_remove",
        description="x",
        parameters={"type": "object", "properties": {}},
        tools_py="async def to_remove(args, *, ctx): pass\n",
    )
    ok, _ = create_skill(spec, skills_dir=skills_dir)
    assert ok
    assert (skills_dir / "to_remove").exists()

    ok, msg = remove_skill("to_remove", skills_dir=skills_dir)
    assert ok
    assert not (skills_dir / "to_remove").exists()

    shutil.rmtree(skills_dir, ignore_errors=True)


def test_remove_skill_missing():
    skills_dir = _make_tmp_skills_dir()
    ok, msg = remove_skill("nope", skills_dir=skills_dir)
    assert not ok
    assert "no such" in msg.lower()
    shutil.rmtree(skills_dir, ignore_errors=True)


def test_auto_skill_md():
    spec = SkillSpec(
        name="test_md",
        description="A test skill",
        parameters={"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]},
        tools_py="async def test_md(args, *, ctx):\n    return args.get('x')\n",
    )
    md = _auto_skill_md(spec, "async def test_md(args, *, ctx) -> str")
    assert "# test_md" in md
    assert "A test skill" in md
    assert "x" in md  # param name appears
    assert "```python" in md  # source included


if __name__ == "__main__":
    test_validate_name_ok()
    test_validate_name_bad()
    test_find_function_single()
    test_find_function_sync()
    test_find_function_zero()
    test_find_function_multiple()
    test_function_takes_ctx()
    test_create_skill_happy_path()
    test_create_skill_syntax_error()
    test_create_skill_name_mismatch()
    test_create_skill_already_exists()
    test_create_skill_registers_on_registry()
    test_remove_skill()
    test_remove_skill_missing()
    test_auto_skill_md()
    print("15/15 tests passed")
