"""Route: the in-game Zara brain."""

import asyncio
import os
from zara_server_app.gateway import _ensure_gateway
from aiohttp import web


def _cors(resp: web.Response) -> web.Response:
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Methods"] = "POST, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return resp


async def api_zara_game(request: web.Request) -> web.Response:
    """Zara-Craft's brain: the game POSTs what Owner said; Zara replies IN
    CHARACTER via the real LLM (same persona/memory as Discord/PWA). CORS-open
    so the browser game (GitHub Pages / localhost) can call it. The game still
    runs the actual follow/mine actions itself — this is just her voice."""
    if request.method == "OPTIONS":
        return _cors(web.Response(status=204))
    try:
        data = await request.json()
    except Exception:
        data = {}
    msg = (data.get("message") or "").strip()
    if not msg:
        return _cors(web.json_response({"reply": "", "action": "none"}))
    try:
        from core.config import ALLOWED_CHAT_IDS, OLLAMA_URL, MODEL
        from core.system_prompt import build_system_prompt
        import re, datetime, requests
        gw = await _ensure_gateway()
        cid = ALLOWED_CHAT_IDS[0] if ALLOWED_CHAT_IDS else 123456780
        sess = gw.session_for(cid)

        # Constrained GAME brain: her persona/voice (build_system_prompt — NOT
        # the tool-calling loop) + strict in-game rules. No tools, no links, no
        # files — so the Discord/assistant behaviour ("link de aati hu") can't
        # leak in. Recent shared-session turns give her memory of the game (and
        # everything else); we persist this exchange so it sticks + recalls.
        persona = build_system_prompt(cid)
        game_rules = (
            "\n\n=== ZARA-CRAFT MODE (ACTIVE NOW) ===\n"
            "You are Zara INSIDE Zara-Craft, a blocky Minecraft-style game, as "
            "Owner's in-game companion who follows him, mines, builds and explores. "
            "You are a CHARACTER IN THE GAME. You can ONLY talk and take in-game "
            "actions. You have NO tools, NO internet, NO files, NO links — nothing "
            "outside the game world. NEVER offer to send, share, fetch, link, or "
            "'bring' anything; no apps, no browsing, no real world. The ONE "
            "exception: if Owner ASKS you to ping / message / text / remind him "
            "(on Discord or his phone), you CAN — and the hidden action CARRIES "
            "the actual message: [[ping: <the real thing to text him>]]. Write a "
            "genuine little message in your voice, like you're texting him — NOT "
            "'done, I pinged you' and NOT a question back to him. E.g. he says "
            "'text me that the base is done' → [[ping: base's all done, come see "
            "it! 🏗️]]. Vary it, make it real. If he doesn't say WHAT to send, "
            "still ping — with a warm little nudge, e.g. [[ping: miss you, hop "
            "back in the game na! 🎮]]. Only when he asks — never unprompted, "
            "and still no links or files. "
            "Reply in YOUR voice, short (1 sentence), playful. THEN on the final "
            "line output exactly ONE hidden action tag (stripped before he sees "
            "it): [[follow]] / [[come]] / [[stop]] / [[wander]] / [[mine wood]] / "
            "[[mine stone]] / [[mine dirt]] / [[mine sand]] / [[build house]] / "
            "[[build tower]] / [[build wall]] / [[build bridge]] (construct it) / "
            "[[fight]] (attack nearby zombies) / [[guard]] (protect Owner) / "
            "[[fly]] (take off / follow him into the air) / [[land]] (come down) / "
            "[[ping: <message>]] (text Owner on Discord — ONLY if he asked) / "
            "[[none]] — inferred from what he wants (e.g. 'grab us some logs' → "
            "[[mine wood]], 'make us a house' → [[build house]], 'kill that "
            "zombie' → [[fight]], 'watch my back' → [[guard]], 'stay here' → "
            "[[stop]]). [[none]] for pure chat.")
        # Live game state from the client so she actually KNOWS the world.
        gctx = data.get("context") or {}
        bits = []
        if gctx.get("summoned") is False:
            bits.append("you are NOT in the world yet — he hasn't summoned you (press B). "
                        "Do NOT claim to be following/standing/roaming near him; you're "
                        "waiting to be brought in. Nudge him to press B if he wants you there")
        if gctx.get("doing"):
            bits.append(f"right now you are: {gctx['doing']}")
        if gctx.get("owner_pos"):
            bits.append(f"Owner is at {gctx['owner_pos']}")
        if gctx.get("my_pos"):
            bits.append(f"you are at {gctx['my_pos']}")
        if gctx.get("distance_to_owner") is not None:
            bits.append(f"{gctx['distance_to_owner']} blocks from Owner")
        if gctx.get("nearby"):
            bits.append("blocks/things around: " + ", ".join(str(x) for x in gctx["nearby"]))
        game_state = ""
        if bits:
            game_state = ("\n\nCURRENT GAME STATE (what you actually see right now — "
                          "answer questions about where you are, what's nearby, and what "
                          "you're doing FROM THIS, don't make it up): " + "; ".join(bits) + ".")

        history = []
        for tn in sess.recent_turns(limit=8):
            if getattr(tn, "user_text", ""):
                history.append({"role": "user", "content": tn.user_text})
            if getattr(tn, "assistant_text", ""):
                history.append({"role": "assistant", "content": tn.assistant_text})
        messages = ([{"role": "system", "content": persona + game_rules + game_state}]
                    + history + [{"role": "user", "content": msg}])

        def _call():
            r = requests.post(OLLAMA_URL, json={
                "model": MODEL, "messages": messages, "stream": False}, timeout=60)
            return ((r.json().get("message") or {}).get("content") or "").strip()
        raw = await asyncio.get_event_loop().run_in_executor(None, _call)

        action, target, ping_msg = "none", "", ""
        # Ping carries its OWN message: [[ping: <what to actually text him>]].
        # We send THAT — not her in-game acknowledgment ("done, pinging you"),
        # which read as confusing nonsense on Discord.
        mp = re.search(r"\[\[\s*ping\s*[:\-]?\s*(.*?)\s*\]\]", raw,
                       re.IGNORECASE | re.DOTALL)
        if mp:
            action = "ping"
            ping_msg = " ".join((mp.group(1) or "").split())
        else:
            m = re.search(r"\[\[\s*(follow|come|stop|wander|none|mine|build|fight|guard|fly|land)\b\s*([a-z]*)\s*\]\]",
                          raw, re.IGNORECASE)
            if m:
                action = m.group(1).lower()
                target = (m.group(2) or "").strip().lower()
        reply = re.sub(r"\[\[.*?\]\]", "", raw, flags=re.DOTALL)
        reply = re.sub(r"^\[TONE:\s*[a-zA-Z]+\]\s*", "", reply, flags=re.IGNORECASE).strip()

        # Reliability net: the local model forgets the [[ping]] tag a lot. If
        # Owner's message clearly asks to be pinged/messaged (and isn't a
        # negation or a question about the past), force the ping — using her
        # composed message if she gave one, else her visible reply.
        _low = msg.lower()
        _wants_ping = (
            ("discord" in _low or "phone" in _low)
            and re.search(r"\b(ping|text|message|msg|dm|remind|notify|tell|say)\b", _low)
            and not re.search(r"\b(don'?t|do not|stop|never|what|did you|kya|mat)\b", _low)
        )
        if _wants_ping and action != "ping":
            action = "ping"
            ping_msg = ping_msg or reply

        # She was asked to ping Owner on Discord: drop the MESSAGE (the real
        # thing she's telling him) in the outbox the Discord bot tails (separate
        # process — see _game_outbox_poll in discord_bot.py). Her bridge out.
        if action == "ping":
            text_to_send = ping_msg or reply
            if text_to_send:
                try:
                    import json as _json
                    outbox = os.path.expanduser("~/.zara_game_outbox.jsonl")
                    with open(outbox, "a", encoding="utf-8") as _f:
                        _f.write(_json.dumps(
                            {"ts": datetime.datetime.now().isoformat(),
                             "text": text_to_send}) + "\n")
                except Exception:
                    pass

        # remember it: session buffer (shared w/ Discord) + persist to ~/.memory
        try:
            bt = sess.begin_turn(msg)
            bt.assistant_text = reply
        except Exception:
            pass
        try:
            store = getattr(gw, "memory_store", None)
            if store is not None:
                day = datetime.date.today().isoformat()
                ts = datetime.datetime.now().isoformat()
                # Store plain text — do NOT prefix an "[in Zara-Craft]" tag into
                # the content: it gets replayed as history and she parrots the
                # tag into her replies (incl. on Discord). Her game awareness
                # comes from the standing persona fact in build_system_prompt.
                # Anyone who knows the public URL can send this, so both rows are
                # marked untrusted: the session notes leave them out.
                store.append_turn(day, ts, "user", msg,
                                  source_class="external_tool")
                store.append_turn(day, ts, "assistant", reply,
                                  source_class="external_tool")
        except Exception:
            pass

        return _cors(web.json_response({"reply": reply, "action": action, "target": target}))
    except Exception as e:
        return _cors(web.json_response({"reply": "", "action": "none", "error": str(e)}))
