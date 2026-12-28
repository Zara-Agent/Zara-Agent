#!/usr/bin/env python3
"""Zara setup wizard: a guided install screen that writes a .env for you.

    python scripts/setup_wizard.py            # interactive
    python scripts/setup_wizard.py --check    # validate an existing .env
    python scripts/setup_wizard.py --offline  # skip the network checks

Standard library only. Secrets are typed hidden and the .env is written 0600.
"""
import argparse, getpass, json, os, re, shutil, stat, sys, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV_PATH = os.path.join(ROOT, ".env")
COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None
def c(code, s): return f"\033[{code}m{s}\033[0m" if COLOR else s
bold, dim, green, red, yellow, cyan = (lambda s: c("1", s), lambda s: c("2", s), lambda s: c("32", s),
                                       lambda s: c("31", s), lambda s: c("33", s), lambda s: c("36", s))
TOKEN_RE = re.compile(r"^\d{8,10}:[A-Za-z0-9_-]{35}$")
STEPS = 5

def banner():
    w = 58
    print(cyan("╭" + "─" * w + "╮"))
    for line in ("", "Z A R A", "personal AI agent · setup", ""):
        print(cyan("│") + bold(line.center(w)) + cyan("│"))
    print(cyan("╰" + "─" * w + "╯"))
    print(dim("  Takes about two minutes. Press Ctrl+C any time; nothing is written until the end.\n"))

def step(n, title):
    print("\n" + bold(cyan(f"  Step {n}/{STEPS}")) + bold(f"  {title}"))
    print(dim("  " + "─" * 54))

def ask(prompt, default="", secret=False, validate=None, optional=False):
    hint = f" [{default}]" if default and not secret else ""
    hint += " (Enter to skip)" if optional and not default else ""
    while True:
        try:
            raw = (getpass.getpass if secret else input)(f"  {prompt}{hint}: ").strip()
        except EOFError:
            print(red("\n  Input closed before setup finished. Nothing was written."))
            sys.exit(1)
        val = raw or default
        if not val and not optional:
            print(red("    required")); continue
        if val and validate:
            err = validate(val)
            if err:
                print(red(f"    {err}")); continue
        return val

def yesno(prompt, default=False):
    d = "Y/n" if default else "y/N"
    try:
        r = input(f"  {prompt} [{d}]: ").strip().lower()
    except EOFError:
        print(red("\n  Input closed before setup finished. Nothing was written."))
        sys.exit(1)
    return default if not r else r.startswith("y")

def http_json(url, timeout=8):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())

def check_python():
    ok = sys.version_info >= (3, 11)
    print(f"  {green('✓') if ok else red('✗')} Python {sys.version.split()[0]} " + ("" if ok else "(3.11+ needed)"))
    try:
        import importlib.util
        have = importlib.util.find_spec("telethon") is not None
    except Exception:
        have = False
    print(f"  {green('✓') if have else yellow('!')} dependencies " + ("installed" if have else "not found; run ./install.sh or pip install -r requirements.txt"))
    return ok

def parse_env(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        m = re.match(r"\s*(?:export\s+)?([A-Z0-9_]+)=(.*)", line)
        if m:
            out[m.group(1)] = m.group(2).split(" #")[0].strip().strip("'\"")
    return out

def mask(k, v):
    if k == "TELETHON_SESSION" and v:
        return f"({len(v)} chars)"
    if any(t in k for t in ("TOKEN", "KEY", "PASSWORD", "SECRET", "HASH")) and v:
        return v[:4] + "…" + f"({len(v)} chars)"
    return v

def check_only(offline):
    if not os.path.exists(ENV_PATH):
        print(red("  No .env yet. Run the wizard without --check.")); return 1
    env = parse_env(ENV_PATH); bad = 0
    for k in ("TELETHON_API_ID", "TELETHON_API_HASH", "TELETHON_SESSION",
              "ALLOWED_CHAT_IDS", "OLLAMA_URL"):
        ok = bool(env.get(k)); bad += not ok
        print(f"  {green('✓') if ok else red('✗')} {k}")
    if env.get("TELETHON_API_ID") and not env["TELETHON_API_ID"].isdigit():
        print(red("  ✗ TELETHON_API_ID must be a number")); bad += 1
    if env.get("AGENT_TOKEN") and not TOKEN_RE.match(env["AGENT_TOKEN"]):
        print(red("  ✗ AGENT_TOKEN does not look like a bot token")); bad += 1
    mode = stat.S_IMODE(os.stat(ENV_PATH).st_mode)
    print(f"  {green('✓') if mode == 0o600 else yellow('!')} .env permissions {oct(mode)}")
    return 1 if bad else 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true"); ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    banner()
    if a.check:
        sys.exit(check_only(a.offline))
    env = {}
    step(1, "Checking your machine")
    if not check_python():
        sys.exit(1)

    step(2, "Telegram account")
    print(dim("  She logs in as a Telegram user account (Telethon), not as a bot."))
    print(dim("  Get an API ID and hash at https://my.telegram.org, then make a session string (see README)."))
    env["TELETHON_API_ID"] = ask("API ID", validate=lambda v: None if v.isdigit() else "digits only")
    env["TELETHON_API_HASH"] = ask("API hash (hidden)", secret=True)
    env["TELETHON_SESSION"] = ask("Session string (hidden)", secret=True)
    print(dim("  Optional: a @BotFather bot token, used for timer notifications."))
    env["AGENT_TOKEN"] = ask("Bot token (hidden)", secret=True, optional=True,
                             validate=lambda v: None if TOKEN_RE.match(v) else "that does not look like a bot token (123456789:AA…)")
    if env["AGENT_TOKEN"] and not a.offline:
        try:
            me = http_json(f"https://api.telegram.org/bot{env['AGENT_TOKEN']}/getMe")
            print(f"  {green('✓')} connected to @{me['result']['username']}")
        except Exception:
            print(f"  {yellow('!')} could not verify with Telegram (offline or wrong token). Continuing.")
    print(dim("  Your chat ID: message @userinfobot on Telegram. Only these chats may talk to her."))
    cid = ask("Your chat ID", validate=lambda v: None if re.fullmatch(r"-?\d{5,15}", v) else "digits only")
    env["ALLOWED_CHAT_IDS"] = f"[{cid}]"; env["ZARA_OWNER_CHAT_ID"] = cid

    step(3, "Language model")
    print("  1) Local Ollama            2) NVIDIA NIM (through nim_shim.py)")
    choice = ask("Choose", default="1", validate=lambda v: None if v in ("1", "2") else "type 1 or 2")
    if choice == "1":
        env["OLLAMA_URL"] = ask("Ollama chat URL", default="http://localhost:11434/api/chat")
        env["OLLAMA_MODEL"] = ask("Model name (e.g. one you have pulled)", optional=True)
        if not a.offline:
            try:
                tags = http_json(env["OLLAMA_URL"].replace("/api/chat", "/api/tags"))
                print(f"  {green('✓')} Ollama reachable, {len(tags.get('models', []))} model(s) installed")
            except Exception:
                print(f"  {yellow('!')} Ollama not reachable at that address yet. You can start it later.")
    else:
        env["NVIDIA_API_KEY"] = ask("NVIDIA API key (hidden)", secret=True)
        env["OLLAMA_URL"] = "http://localhost:11435/api/chat"
        print(dim("  Start the shim with:  python nim_shim.py &"))

    step(4, "Optional extras (press Enter to skip any)")
    if yesno("Add Discord bots?"):
        for who in ("ZARA", "ZOYA", "MYRA", "SIA", "NOVA", "RHEA"):
            v = ask(f"DISCORD_TOKEN_{who} (hidden)", secret=True, optional=True)
            if v: env[f"DISCORD_TOKEN_{who}"] = v
        env["DISCORD_OWNER_ID"] = ask("Your Discord user ID", optional=True)
        env["DISCORD_CHAT_ID"] = ask("Discord channel ID", optional=True)
    if yesno("Add integrations (Notion, Gmail, GitHub, Brave search)?"):
        for k in ("NOTION_TOKEN", "GMAIL_EMAIL", "GMAIL_APP_PASSWORD", "GITHUB_TOKEN", "BRAVE_API_KEY"):
            v = ask(f"{k}", secret=k != "GMAIL_EMAIL", optional=True)
            if v: env[k] = v

    step(5, "Where she keeps her memory")
    env["AGENT_DATA_DIR"] = ask("State folder", default="./.agent_data")
    env["AGENT_MEMORY_DIR"] = ask("Memory folder", default="./zara_memory")

    print("\n" + bold("  Summary"))
    for k, v in env.items():
        print(f"    {k:<22} {mask(k, v)}")
    if not yesno("\n  Write .env now?", default=True):
        print(yellow("  Nothing written.")); return
    if os.path.exists(ENV_PATH):
        bk = f"{ENV_PATH}.bak-{int(time.time())}"; shutil.copy2(ENV_PATH, bk)
        print(dim(f"  existing .env saved to {os.path.basename(bk)}"))
    fd = os.open(ENV_PATH, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write("# Written by scripts/setup_wizard.py. Do not commit this file.\n")
        for k, v in ((k, v) for k, v in env.items() if v):
            f.write(f'{k}="{v}"\n' if " " in v or "[" in v else f"{k}={v}\n")
    print(f"\n  {green('✓')} wrote {bold('.env')} (permissions 600)\n")
    print(bold("  Start her:"))
    print(cyan("    set -a; source .env; set +a"))
    print(cyan("    python main_v2.py") + dim("        # Telegram"))
    if "DISCORD_TOKEN_ZARA" in env:
        print(cyan("    python discord_bot.py") + dim("     # Discord"))
    print(dim("\n  Re-check any time with:  python scripts/setup_wizard.py --check\n"))

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(red("\n  Cancelled. Nothing was written."))
        sys.exit(130)
