#!/usr/bin/env python3
"""zara chat — talk to Zara from the terminal.

The point of this is the case where Telegram is not available: phone dead,
network down, or you are already in an ssh session and do not want to pick up
a phone to ask her something.

It is the SAME Zara, not a second one. It uses Owner's real chat_id, so the
gateway rehydrates the same history from the same store and writes turns back
to it — a conversation started here continues on Telegram and vice versa.

Slash commands mirror the Telegram ones:
  /skills [query]   list or search her skills
  /model            show the models each role is on
  /new              start a fresh context (does not delete history)
  /raw              toggle streaming of tokens as they arrive
  /quit             exit

Everything else is a normal message to her.
"""
from __future__ import annotations

import asyncio
import os
import sys
import time

sys.path.insert(0, os.environ.get("ZARA_REPO", "/opt/zara"))

from gateway.gateway import Gateway, GatewayConfig          # noqa: E402
from core.system_prompt import build_system_prompt          # noqa: E402

try:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.completion import WordCompleter
    from prompt_toolkit.history import FileHistory
    from prompt_toolkit.patch_stdout import patch_stdout
    from prompt_toolkit.styles import Style
    _PTK = True
except ImportError:                                          # graceful degrade
    _PTK = False

# Her real chat id, so this shares one conversation with Telegram.
CHAT_ID = int(os.environ.get("ZARA_CLI_CHAT_ID", "123456789"))
HISTFILE = os.path.expanduser("~/.zara_cli_history")

C_DIM = "\033[2m"; C_ZARA = "\033[38;5;213m"; C_YOU = "\033[38;5;117m"
C_WARN = "\033[38;5;214m"; C_OFF = "\033[0m"

COMMANDS = ["/skills", "/model", "/new", "/raw", "/quit", "/help"]


def _banner(gw) -> str:
    return (f"{C_DIM}zara chat · {len(gw.registry)} skills · "
            f"{gw.config.model} · chat {CHAT_ID}\n"
            f"/help for commands, /quit to exit{C_OFF}")


async def _handle_slash(gw, line: str) -> bool:
    """Returns False when the loop should exit."""
    cmd, _, arg = line.partition(" ")
    arg = arg.strip()

    if cmd in ("/quit", "/exit", "/q"):
        return False

    if cmd == "/help":
        print(f"{C_DIM}" + "\n".join([
            "  /skills [query]  list or search her skills",
            "  /model           models per role",
            "  /new             fresh context (history is kept on disk)",
            "  /raw             toggle token streaming",
            "  /quit            exit",
        ]) + C_OFF)

    elif cmd == "/skills":
        names = sorted(s.name for s in gw.registry.all())
        if arg:
            names = [n for n in names if arg.lower() in n.lower()]
        print(f"{C_DIM}{len(names)} skill(s){C_OFF}")
        for i in range(0, len(names), 4):
            print("  " + "  ".join(f"{n:<26}" for n in names[i:i + 4]))

    elif cmd == "/model":
        from core import config as cfg
        for label, val in [
                ("orchestrator", getattr(cfg, "MODEL", "?")),
                ("coding", getattr(cfg, "CODING_MODEL", "?")),
                ("reasoning", getattr(cfg, "REASONING_MODEL", "?")),
                ("vision", getattr(cfg, "VISION_MODEL", "?"))]:
            print(f"  {C_DIM}{label:<14}{C_OFF} {val}")

    elif cmd == "/new":
        # Start a new session; the store on disk is untouched.
        try:
            gw.new_session(CHAT_ID)
            print(f"{C_DIM}fresh context{C_OFF}")
        except Exception as e:                               # noqa: BLE001
            print(f"{C_WARN}could not reset: {e}{C_OFF}")

    else:
        print(f"{C_WARN}unknown command {cmd} — /help{C_OFF}")
    return True


async def main() -> int:
    print(f"{C_DIM}starting…{C_OFF}", flush=True)
    t0 = time.perf_counter()
    gw = await Gateway.from_config_async(GatewayConfig(persona=build_system_prompt))
    print(_banner(gw))
    print(f"{C_DIM}ready in {time.perf_counter() - t0:.1f}s{C_OFF}\n")

    stream = os.environ.get("ZARA_CLI_STREAM", "1") == "1"

    if _PTK:
        session = PromptSession(
            history=FileHistory(HISTFILE),
            completer=WordCompleter(COMMANDS, ignore_case=True),
            style=Style.from_dict({"prompt": "#87d7ff bold"}),
        )
    else:
        session = None
        print(f"{C_WARN}prompt_toolkit not installed — basic input "
              f"(no history/completion){C_OFF}\n")

    while True:
        try:
            if session is not None:
                with patch_stdout():
                    line = await session.prompt_async("you › ")
            else:
                line = input("you › ")
        except (EOFError, KeyboardInterrupt):
            print()
            break

        line = (line or "").strip()
        if not line:
            continue
        if line.startswith("/"):
            if not await _handle_slash(gw, line):
                break
            continue

        # --- a real turn -------------------------------------------------
        printed = {"any": False}

        async def on_token(chunk):
            if chunk is None:                 # tool phase — clear the line
                if printed["any"]:
                    print()
                printed["any"] = False
                print(f"{C_DIM}⚙ working…{C_OFF}", flush=True)
                return
            if not printed["any"]:
                print(f"{C_ZARA}zara › {C_OFF}", end="", flush=True)
                printed["any"] = True
            print(chunk, end="", flush=True)

        t = time.perf_counter()
        try:
            res = await gw.handle_user_message(
                CHAT_ID, line, on_token=on_token if stream else None)
        except Exception as e:                               # noqa: BLE001
            print(f"{C_WARN}[error] {type(e).__name__}: {e}{C_OFF}")
            continue

        reply = (getattr(res, "reply", None)
                 or getattr(res, "assistant_text", "") or "")
        if printed["any"]:
            print()
        else:
            print(f"{C_ZARA}zara › {C_OFF}{reply}")

        tools = [tc.get("name") for tc in (getattr(res, "tool_calls", None) or [])]
        ms = int((time.perf_counter() - t) * 1000)
        meta = f"{ms}ms"
        if tools:
            meta += " · " + ", ".join(tools)
        print(f"{C_DIM}  {meta}{C_OFF}\n")

    print(f"{C_DIM}bye{C_OFF}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except KeyboardInterrupt:
        sys.exit(0)
