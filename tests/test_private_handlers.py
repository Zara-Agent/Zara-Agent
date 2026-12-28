"""Who she answers: /v2, /v2status, /memory* and group mentions.

main_v2 needs telethon and its handlers are closures, so the filters are cut
out of the source and evaluated with invented ids.
"""
import ast
from pathlib import Path
from types import SimpleNamespace

TREE = ast.parse((Path(__file__).resolve().parent.parent / "main_v2.py")
                 .read_text(encoding="utf-8"))
OWNER, STRANGER, GROUP, OTHER_GROUP = 111, 222, -500, -600


def _defs(name):
    return next(n for n in ast.walk(TREE)
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                and n.name == name)


def _env(groups=()):
    return {"ALLOWED_CHAT_IDS": [OWNER], "ALLOWED_GROUP_IDS": list(groups),
            "GROUP_CHATS_ENABLED": True, "_GATEWAY_SLASH": {}}


def _event(sender, private=False, chat=GROUP):
    return SimpleNamespace(sender_id=sender, is_private=private, chat_id=chat,
                           mentioned=True, text="hello", raw_text="hello",
                           photo=object(), sticker=None, media=None,
                           voice=None, document=None, video=None, gif=None)


def _command_filter(handler):
    deco = _defs(handler).decorator_list[0].args[0]
    func = next(k.value for k in deco.keywords if k.arg == "func")
    return eval(compile(ast.Expression(func), "main_v2", "eval"), _env())


def test_v2_commands_need_an_allowed_sender():
    for handler in ("gateway_only", "gateway_status"):
        check = _command_filter(handler)
        assert check(_event(OWNER, private=True))
        assert not check(_event(STRANGER, private=True))


def test_group_mentions_need_an_allowed_sender_or_listed_group():
    for name in ("_should_handle", "_is_photo_msg_v2"):
        def check(event, groups=()):
            ns = _env(groups)
            mod = ast.Module(body=[_defs(name)], type_ignores=[])
            exec(compile(mod, "main_v2", "exec"), ns)
            return ns[name](event)

        assert check(_event(OWNER)), name
        assert not check(_event(STRANGER)), name
        assert check(_event(STRANGER), [GROUP]), name
        assert not check(_event(OWNER, chat=OTHER_GROUP), [GROUP]), name


def test_memory_commands_need_an_allowed_sender():
    tree = ast.parse((Path(__file__).resolve().parent.parent / "memory_layer"
                      / "handlers_memory.py").read_text(encoding="utf-8"))
    checked = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.AsyncFunctionDef):
            continue
        func = next(k.value for k in node.decorator_list[0].args[0].keywords
                    if k.arg == "func")
        check = eval(compile(ast.Expression(func), "handlers_memory", "eval"), _env())
        assert check(_event(OWNER, private=True)), node.name
        assert not check(_event(STRANGER, private=True)), node.name
        checked += 1
    assert checked == 2


def _run_all():
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok {name}")


if __name__ == "__main__":
    _run_all()
