import sys
sys.path.insert(0, "/data/data/com.termux/files/home/files")
from cron import scheduled_agents as sa
from core.config import ALLOWED_CHAT_IDS

chat_id = ALLOWED_CHAT_IDS[0]
print("chat_id:", chat_id)

# avoid duplicates if re-run: drop any existing daily-news tasks for this chat
existing = sa.list_tasks(chat_id)
for t in existing:
    if t["schedule"] == "0 10,22 * * *" and t["agent"] in ("researcher", "ml_intern"):
        sa.cancel_task(t["id"], chat_id)
        print("removed old:", t["id"], t["agent"])

a = sa.add_task(chat_id, "0 10,22 * * *", "researcher",
    "Give Owner a sharp briefing of the biggest TECH news from the last ~12 hours "
    "(launches, company moves, hardware, software, policy). Lead with what matters most.")
b = sa.add_task(chat_id, "0 10,22 * * *", "ml_intern",
    "Give Owner a briefing of the biggest ML/AI RESEARCH news from the last ~12 hours "
    "(model releases, papers, benchmarks, lab announcements). Use deep_research.")
print("created:", a["id"], "researcher |", b["id"], "ml_intern")
print("\nall tasks for chat:")
for t in sa.list_tasks(chat_id):
    print(" -", t["id"], t["agent"], t["schedule"], "::", t["task"][:50])
