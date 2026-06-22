"""discord_setup_channels.py — one-off: ensure Zara's topic channels exist.

Connects with the Zara bot token, looks at each server it's in, and creates
any missing channels from the recommended set (idempotent — skips ones that
already exist). The channel names match core.config.DISCORD_CHANNEL_OWNERS so
each new channel auto-routes to the right agent. Run once:
    cd ~/files && source ~/.agent_env && python scripts/discord_setup_channels.py
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import discord
from core.config import DISCORD_TOKENS

# (channel name, short topic for the channel description)
WANT = [
    ("general",     "Chat with Zara"),
    ("coding",      "Rhea — write/fix/run code"),
    ("ai-ml-news",  "Nova — ML/AI papers & news"),
    ("research",    "Zoya — deep web research"),
    ("strategy",    "Sia — decisions, planning, trade-offs"),
    ("hiring",      "Myra — resume screening"),
    ("german",      "German practice & tutoring"),
    ("projects",    "Project tracking & ideas"),
    ("reminders",   "Set & list reminders"),
    ("email",       "Gmail triage — inbox & drafts"),
    ("docs",        "Ask-my-documents (Q&A over indexed files)"),
    ("portfolio",   "Portfolio-site analytics"),
    ("voice",       "Drop an audio clip → transcription + reply"),
    ("vision",      "Drop an image → description & analysis"),
    ("status",      "Zara's health alerts — service up/down/recover"),
]


async def main():
    token = DISCORD_TOKENS.get("zara", "")
    if not token:
        print("ERROR: DISCORD_TOKEN_ZARA not set")
        return
    intents = discord.Intents.default()
    client = discord.Client(intents=intents)

    @client.event
    async def on_ready():
        try:
            if not client.guilds:
                print("Zara isn't in any server yet — invite the bots first.")
            for guild in client.guilds:
                # Target category = wherever #general lives (the "Text
                # Channels" category), so new/stray channels join it.
                target_cat = None
                for c in guild.text_channels:
                    if c.name.lower() == "general":
                        target_cat = c.category
                        break
                existing = {c.name.lower(): c for c in guild.text_channels}
                print(f"\nServer: {guild.name} (category: "
                      f"{target_cat.name if target_cat else 'none'})")
                for name, topic in WANT:
                    ch = existing.get(name.lower())
                    try:
                        if ch is None:
                            await guild.create_text_channel(
                                name, topic=topic, category=target_cat)
                            print(f"  ✅ created: #{name}")
                        elif target_cat is not None and ch.category != target_cat:
                            await ch.edit(category=target_cat)
                            print(f"  ↪️ moved into category: #{name}")
                        else:
                            print(f"  • ok:      #{name}")
                    except Exception as e:  # noqa: BLE001
                        print(f"  ⚠️ failed:  #{name} — {e}")
        finally:
            await client.close()

    await client.start(token)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
