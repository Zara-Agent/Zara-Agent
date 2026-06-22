import sys
sys.path.insert(0, "/data/data/com.termux/files/home/files")
from cron import scheduled_agents as sa
from core.config import ALLOWED_CHAT_IDS
chat_id = ALLOWED_CHAT_IDS[0]

# 1st of every month, 09:00 — dedupe on re-run
for t in sa.list_tasks(chat_id):
    if t["schedule"] == "0 9 1 * *":
        sa.cancel_task(t["id"], chat_id)

a = sa.add_task(chat_id, "0 9 1 * *", "researcher",
    "Compile a 'LAST 30 DAYS' tech recap for Owner: the month's most important "
    "launches, company moves, hardware/software shifts and policy. Group by theme, "
    "lead with what mattered most, cite sources.")
b = sa.add_task(chat_id, "0 9 1 * *", "ml_intern",
    "Compile a 'LAST 30 DAYS' ML/AI recap for Owner: the month's biggest model "
    "releases, standout papers, benchmark shifts and lab moves. Use deep_research; "
    "group by theme and cite sources.")
print("monthly recaps created:", a["id"], "/", b["id"])
for t in sa.list_tasks(chat_id):
    print(" -", t["id"], t["agent"], t["schedule"], "::", t["task"][:45])
