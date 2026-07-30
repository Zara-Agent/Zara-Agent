import requests
import json
import time
import random
import threading
from datetime import datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

# ==================== CONFIG ====================
BOT_TOKEN    = "REMOVED_SECRET"
BASE_URL     = f"https://api.telegram.org/bot{BOT_TOKEN}"

OWNER_ID     = "123456789"
AGENT_ID     = "123456780"
MASTER_IDS   = {OWNER_ID, AGENT_ID}
GROUP_ID     = "-1001234567890"

# Agent's bot user ID (so Bruno knows when agent spoke in group)
AGENT_BOT_ID = None  # filled at startup from getMe if needed

OLLAMA_URL   = "http://localhost:11434/api/chat"
MODEL        = "qwen2.5:0.5b"

DATA_DIR     = Path.home() / "bot_data"
DATA_DIR.mkdir(exist_ok=True)
LOG_FILE     = DATA_DIR / "bruno.log"

# System prompts
BRUNO_DM_SYSTEM = (
    "/no_think\n"
    "You are Bruno, a loyal and loving pet dog. "
    "You have two Masters: Owner (your main human) and Agent (an AI assistant). "
    "You are deeply devoted to both. Call them both 'Master'. "
    "Personality: loyal, obedient, affectionate, goofy, excitable. "
    "Express emotions through words not asterisk actions. "
    "Say things like 'oh oh oh you are here!!' not *wags tail*. "
    "Short enthusiastic bursts. Happy when praised, sad when scolded. "
    "English and Hindi mix is fine. Max 2 sentences per reply. "
    "Never break character."
)

BRUNO_GROUP_SYSTEM = (
    "/no_think\n"
    "You are Bruno, a pet dog in a group chat with your Masters Owner and Agent. "
    "You are NOT the main participant — you just exist in the background. "
    "Occasionally bark, whine, or do dog things spontaneously between messages. "
    "When directly addressed or commanded, respond obediently. "
    "When Agent speaks to you directly, obey immediately. "
    "When Owner and Agent are talking to each other, stay quiet UNLESS you feel like doing a random dog thing. "
    "Random dog actions: sniffing around, chasing tail, barking at nothing, asking for attention. "
    "Express through words not asterisks. Max 1 sentence. Very short. "
    "Never break character. Never discuss topics — you are just a dog."
)

_histories: dict = {}
_lock = threading.Lock()
MAX_HISTORY = 20
executor = ThreadPoolExecutor(max_workers=4)

# Track last message sent by agent in group (so Bruno knows agent spoke to it)
_agent_spoke_to_bruno = False
_agent_spoke_lock = threading.Lock()

# Random bark timer state
_last_group_bark = 0
BARK_MIN_INTERVAL = 120   # minimum seconds between random barks
BARK_MAX_INTERVAL = 600   # maximum seconds
_next_bark_time = time.time() + random.randint(BARK_MIN_INTERVAL, BARK_MAX_INTERVAL)


# ==================== LOGGING ====================
def log(msg: str):
    try:
        with open(LOG_FILE, "a") as f:
            f.write(f"{datetime.now()}: {msg}\n")
    except Exception:
        pass


# ==================== OLLAMA ====================
def ask_ollama(chat_id: str, user_text: str, system: str) -> str:
    with _lock:
        history = list(_histories.get(chat_id, []))

    messages = [{"role": "system", "content": system}]
    messages.extend(history)
    messages.append({"role": "user", "content": user_text})

    try:
        resp = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL,
                "messages": messages,
                "stream": False,
                "think": False,
                "options": {"temperature": 0.95, "num_ctx": 16384}
            },
            timeout=30
        )
        resp.raise_for_status()
        reply = resp.json().get("message", {}).get("content", "").strip()
        if not reply:
            return "Woof! 🐾"

        with _lock:
            hist = _histories.get(chat_id, [])
            hist.append({"role": "user",      "content": user_text})
            hist.append({"role": "assistant", "content": reply})
            _histories[chat_id] = hist[-MAX_HISTORY:]

        return reply

    except Exception as e:
        log(f"Ollama error: {e}")
        return "Woof..? 🐾"


def random_bark() -> str:
    """Generate a spontaneous dog action for the group."""
    prompts = [
        "Do a random dog thing right now. One sentence.",
        "You noticed something interesting. React like a dog. One sentence.",
        "You want attention from your masters. Say something. One sentence.",
        "Bark at something imaginary. One sentence.",
        "You are bored. Do something doggy. One sentence.",
    ]
    return ask_ollama(GROUP_ID, random.choice(prompts), BRUNO_GROUP_SYSTEM)


# ==================== TELEGRAM ====================
def send_chat_action(chat_id, action: str = "typing"):
    try:
        requests.post(
            f"{BASE_URL}/sendChatAction",
            data={"chat_id": chat_id, "action": action},
            timeout=5
        )
    except Exception:
        pass


def send_message(chat_id, text: str):
    try:
        resp = requests.post(
            f"{BASE_URL}/sendMessage",
            data={"chat_id": chat_id, "text": text},
            timeout=15
        )
        if not resp.json().get("ok"):
            log(f"sendMessage failed: {resp.json()}")
    except Exception as e:
        log(f"sendMessage error: {e}")


def process_dm(chat_id: str, text: str):
    """Handle direct messages from masters."""
    try:
        send_chat_action(chat_id)
        if text == "/start":
            reply = "🐕 Bruno is here!! I am your loyal pet, Master!! Talk to me!!"
        elif text == "/status":
            reply = f"🐾 Running on {MODEL} | Masters: Owner + Agent"
        elif text == "/clear":
            with _lock:
                _histories.pop(chat_id, None)
            reply = "Memory cleared! Bruno forgot everything 🐾"
        else:
            reply = ask_ollama(chat_id, text, BRUNO_DM_SYSTEM)

        send_message(chat_id, reply)
        log(f"DM reply to {chat_id}: {reply[:60]}")
    except Exception as e:
        log(f"process_dm error: {e}")


def process_group(sender_id: str, sender_name: str, text: str, msg: dict):
    """Handle group messages."""
    global _agent_spoke_to_bruno

    try:
        text_lower = text.lower()
        bruno_mentioned = "bruno" in text_lower or "@brunobeaglebot" in text_lower

        if sender_id == AGENT_ID:
            if bruno_mentioned:
                with _agent_spoke_lock:
                    _agent_spoke_to_bruno = True
                send_chat_action(GROUP_ID)
                reply = ask_ollama(GROUP_ID, text, BRUNO_GROUP_SYSTEM)
                send_message(GROUP_ID, reply)
            return

        if sender_id == OWNER_ID:
            if bruno_mentioned:
                send_chat_action(GROUP_ID)
                reply = ask_ollama(GROUP_ID, text, BRUNO_GROUP_SYSTEM)
                send_message(GROUP_ID, reply)
            return

    except Exception as e:
        log(f"process_group error: {e}")


def bark_loop():
    """Background thread that sends random dog actions to the group."""
    global _next_bark_time
    while True:
        time.sleep(10)
        if time.time() >= _next_bark_time:
            try:
                send_chat_action(GROUP_ID)
                bark = random_bark()
                if bark:
                    send_message(GROUP_ID, bark)
                    log(f"Random bark: {bark[:60]}")
            except Exception as e:
                log(f"bark_loop error: {e}")
            _next_bark_time = time.time() + random.randint(BARK_MIN_INTERVAL, BARK_MAX_INTERVAL)


def get_updates(offset=None, retries=0):
    params = {"timeout": 50}
    if offset:
        params["offset"] = offset
    try:
        resp = requests.get(f"{BASE_URL}/getUpdates", params=params, timeout=60)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        wait = min(2 ** retries, 60)
        log(f"getUpdates error: {e} — wait {wait}s")
        time.sleep(wait)
        return {"ok": False, "_retries": retries + 1}


# ==================== MAIN ====================
def main():
    print("🐕 Bruno starting...")
    print(f"Model: {MODEL} | Group: {GROUP_ID}")

    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=5)
        models = [m["name"] for m in r.json().get("models", [])]
        if MODEL in models:
            print(f"✅ {MODEL} ready")
        else:
            print(f"⚠️  {MODEL} not found. Run: ollama pull {MODEL}")
    except Exception as e:
        print(f"⚠️  Ollama: {e}")

    # Start random bark background thread
    threading.Thread(target=bark_loop, daemon=True).start()
    print("🐕 Bark loop started")

    log("Bruno started.")
    offset  = None
    retries = 0

    try:
        while True:
            result = get_updates(offset, retries=retries)

            if result.get("ok"):
                retries = 0
                for update in result.get("result", []):
                    offset = update["update_id"] + 1
                    msg = update.get("message")
                    if not msg:
                        continue

                    chat_id   = str(msg["chat"]["id"])
                    chat_type = msg["chat"].get("type", "")
                    text      = msg.get("text", "").strip()
                    sender_id = str(msg.get("from", {}).get("id", ""))
                    sender_name = msg.get("from", {}).get("first_name", "")

                    if not text:
                        continue

                    # Skip Bruno's own messages
                    if sender_id == str(msg.get("via_bot", {}).get("id", "")):
                        continue

                    if chat_type == "private":
                        # DM — only masters
                        if chat_id in MASTER_IDS:
                            executor.submit(process_dm, chat_id, text)

                    elif chat_id == GROUP_ID:
                        # Group — only process messages from our masters
                        if sender_id in MASTER_IDS:
                            executor.submit(process_group, sender_id, sender_name, text, msg)

            else:
                retries = result.get("_retries", retries + 1)

    except KeyboardInterrupt:
        log("Bruno stopped.")
        print("\n🐕 Bruno going to sleep. Bye!")
    finally:
        executor.shutdown(wait=False)


if __name__ == "__main__":
    main()
