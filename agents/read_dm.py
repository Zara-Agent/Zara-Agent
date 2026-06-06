import os
import asyncio
import sys
from telethon import TelegramClient
from telethon.sessions import StringSession

async def main():
    api_id = int(os.environ.get("TELETHON_API_ID"))
    api_hash = os.environ.get("TELETHON_API_HASH")
    session_str = os.environ.get("TELETHON_SESSION")
    
    if not session_str:
        print("Error: TELETHON_SESSION is not set in environment.")
        return
        
    client = TelegramClient(StringSession(session_str), api_id, api_hash)
    await client.connect()
    
    print("Populating entity cache...")
    await client.get_dialogs()
    
    chat_id = 123456789
    messages = await client.get_messages(chat_id, limit=100)
    print("--- RAW TELEGRAM DM MESSAGES ---")
    for msg in reversed(messages):
        sender = "Owner" if msg.sender_id == chat_id else "Zara"
        date_str = msg.date.strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{date_str}] {sender}: {msg.text or ''}")
        if msg.media:
            print(f"   [Media: {type(msg.media).__name__}]")
    print("--------------------------------")

if __name__ == "__main__":
    asyncio.run(main())
