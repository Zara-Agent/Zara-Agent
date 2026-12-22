# Gateway (the orchestrator) + modes

The brain's core: it takes your message, runs the tool loop, and returns Zara's
reply. Code: `gateway/gateway.py` + `gateway/agent_loop.py`.

## Gateway — `gateway/gateway.py`

The top-level orchestrator. Holds:

- the LLM client (per model / temperature),
- the `SkillRegistry` (all callable tools),
- the active `Sessions` (one per `chat_id`),
- the `MutationLog`,
- the `AgentLoop`.

Main entry points:

```python
gw = Gateway.from_config()             # sensible defaults
await gw.handle_user_message(...)      # text in → text out
await gw.start_cron(...)               # start the cron runner
await gw.shutdown()
```

It's the seam between the old `main.py`/`handlers.py` world and the v2
architecture — both run side by side (`ZARA_GATEWAY_PRIMARY=1` makes v2 the
main responder).

## The turn loop — `gateway/agent_loop.py`

One `run_turn(text)`:

1. Begin a turn in the session.
2. Build the system prompt (tools + persona + session context).
3. Build the messages list (history + new user turn).
4. Send to the LLM.
5. Parse the response for tool calls. **No tool calls → return the text. Done.**
6. Validate each tool call; a bad one injects a reprompt and loops back to 4.
7. Execute all valid tool calls **in parallel**.
8. Append tool results to the messages; loop back to 4.

The per-turn `status_q` is how the "reading AGENTS.md…", "looking at the photo…"
spinner updates reach the chat.

## Sessions

One `Session` per `chat_id`, holding the history plus per-chat flags:
`persona_mode`, `stt_lang` (see `voice-pipeline.md`), `voice_mode`, etc.

## Modes / personas — `core/system_prompt.py`

The active persona is stored in `DATA_DIR/zara_mode.json` (`{"mode": "..."}`)
and read by `get_zara_mode()` (30 s cache). Modes: **casual** (default,
warm Hinglish), **friday**, **jarvis**, **pro**.
Each is a text overlay in `_MODE_OVERLAYS`. Switch with `/mode <name>`.

Per-chat identity: the prompt is built for "Owner" by default, or for
`GUEST_NAME` in the chat whose id is `GUEST_CHAT_ID` (both env, optional).

Picking who talks is separate (`core/group_chat.py`): `/zoya`, `/myra`, `/sia`,
`/nova` or `/rhea` hands the chat to that girl, `/all` is a group chat with
everyone, `/zara` goes back. It is saved per chat as `active_persona`. While a
girl or the group is talking, Zara's memory is neither shown nor written; each
girl keeps her own notes in `DATA_DIR/agent_memories/<name>_chat.md`.

(Mode also drives the TTS voice — see `voice-pipeline.md`.)

## Local fallback brain

When the cloud LLM is unreachable, the gateway degrades to a **local**
model (`OLLAMA_FALLBACK_MODEL`, default `llama3.2:3b`) and prepends a
"⚠️ DEGRADED MODE" note, so Zara keeps answering instead of going dark. The
health watchdog (`watchdog.md`) is what detects the cloud outage.

## Gotchas

- Two handler worlds coexist (legacy + v2). A message can hit both — see
  `media-reactions.md` for how that caused a double reply.
- The loop runs tool calls in parallel; a tool that isn't safe to run
  concurrently must guard itself.
- Changing a mode's behaviour = edit its overlay in `_MODE_OVERLAYS`, not the
  base prompt.
