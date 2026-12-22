"""
zara_diagnostics.py — Exhaustive diagnostic and testing suite for all 58 tools of Zara.
Runs every tool using mock parameters, captures all logs/errors, and audits results.
"""

import asyncio
import json
import os
import subprocess
import sys
import shutil
from pathlib import Path

# Mock environment setup
os.environ["AGENT_DATA_DIR"] = os.path.expanduser("~/.agent_data")

try:
    import core.config as config
    from core.android_agent import AndroidAgent
except ImportError:
    sys.path.append(os.getcwd())
    import core.config as config
    from core.android_agent import AndroidAgent

# Parameter mapping for every tool
MOCK_PARAMS = {
    "set_timer": {"minutes": 1, "message": "diagnostics test"},
    "execute_shell": {"command": "echo hello"},
    "create_file": {"path": os.path.expanduser("~/diag_test_temp.txt"), "content": "diagnostics temp content"},
    "read_file": {"path": os.path.expanduser("~/diag_test_temp.txt")},
    "list_directory": {"path": "."},
    "get_device_info": {},
    "take_screenshot": {"filename": "diag_scr.png"},
    "open_app": {"package": "com.android.settings"},
    "send_sms": {"number": "123456", "message": "diagnostics test"},
    "input_text": {"text": "diagnostics test"},
    "copy_to_clipboard": {"text": "diagnostics test"},
    "scrape_web": {"url": "https://example.com"},
    "web_search": {"query": "python"},
    "web_fetch": {"url": "https://example.com"},
    "send_document": {"path": os.path.expanduser("~/diag_test_temp.txt"), "caption": "diagnostics test"},
    "react_to_message": {"emoji": "👍"},
    "reply_to_message": {"text": "diagnostics test"},
    "send_sticker": {"category": "normal"},
    "ubuntu_shell": {"cmd": "echo hello"},
    "ubuntu_open": {"app": "xterm"},
    "ubuntu_notify": {"title": "diagnostics", "body": "test"},
    "ubuntu_cron": {"action": "list"},
    "ubuntu_sysinfo": {},
    "send_zara_push": {"title": "diagnostics", "body": "test"},
    "hindsight_recall": {"query": "test"},
    "hindsight_retain": {"content": "test content", "context": "test context"},
    "hindsight_reflect": {"query": "test"},
    "contact_bruno": {"message": "hello"},
    "get_telegram_history": {"limit": 1},
    "notion_search": {"query": "test"},
    "notion_read": {"page_id": "1234"},
    "notion_create_page": {"parent_id": "1234", "title": "test"},
    "notion_append": {"page_id": "1234", "content": "test"},
    "notion_update_page": {"page_id": "1234"},
    "learn_new_skill": {
        "skill_name": "diag_mock_skill", 
        "description": "test skill", 
        "python_code": "async def execute(params, client):\n    return 'diag_ok'"
    },
    "forget_skill": {"skill_name": "diag_mock_skill"},
    "git_operation": {"op": "status"},
    "headroom_retrieve": {"hash": "1234"},
    "download_instagram_reel": {"url": "https://instagram.com/reel/1234"},
    "ytdl": {"url": "https://youtube.com/watch?v=1234"},
    "yt_analyze": {"url": "https://youtube.com/watch?v=1234"},
    "multi_replace_file_content": {
        "path": os.path.expanduser("~/diag_test_temp.txt"), 
        "replacements": [{"targetContent": "temp", "replacementContent": "test"}]
    },
    "generate_image": {"prompt": "test image"},
    "run_code": {"code": "print('diagnostics_run')"},
    "send_file": {"path": os.path.expanduser("~/diag_test_temp.txt")},
    "zip_and_send": {"path": "."},
    "file_tree": {"path": "."},
    "find_files": {"pattern": "*.py"},
    "run_subagent": {"agent": "filesystem", "task": "list files"},
    "list_subagents": {},
    "create_subagent": {
        "name": "diag_mock_subagent", 
        "description": "diagnostics subagent",
        "system_prompt": "t",
        "code": "async def run_task(self, task, context=None, chat_id=None):\n    return SubAgentResult('diag_sub_ok')"
    },
    "job_search": {"role": "developer"},
    "job_profile": {"action": "view"},
    "check_gmail": {"limit": 1},
    "perplexity_search": {"query": "test"},
    "send_email": {"to_email": "test@example.com", "subject": "test", "body": "test"},
    "laptop_browser_control": {"action": "close"}
}

async def run_diagnostics():
    agent = AndroidAgent()
    
    # Extract tool names
    tool_names = [t["function"]["name"] for t in agent.tools]
    print(f"Starting test for all {len(tool_names)} tools...")

    # Set up some pre-requisites
    temp_path = os.path.expanduser("~/diag_test_temp.txt")
    with open(temp_path, "w") as f:
        f.write("diag temp file")

    results = []

    for idx, name in enumerate(tool_names, 1):
        params = MOCK_PARAMS.get(name, {})
        print(f"[{idx}/{len(tool_names)}] Testing tool: `{name}`...")
        
        try:
            # Execute the tool via agent (mocking chat_id = 0)
            res = await agent.execute_tool(name, params, chat_id=0)
            
            # Classify status based on return value
            res_str = str(res)
            if res_str.startswith("❌") or "error" in res_str.lower() or "failed" in res_str.lower():
                status = "failed"
            elif "unreachable" in res_str.lower() or "offline" in res_str.lower():
                status = "offline"
            elif "credential" in res_str.lower() or "configuration_missing" in res_str.lower() or "not configured" in res_str.lower():
                status = "config_missing"
            else:
                status = "working"
                
            results.append({
                "tool": name,
                "status": status,
                "output": res_str[:300] + ("..." if len(res_str) > 300 else "")
            })
        except Exception as e:
            results.append({
                "tool": name,
                "status": "failed",
                "output": f"Exception raised: {str(e)}"
            })

    # Post-cleanup
    if os.path.exists(temp_path):
        os.remove(temp_path)
    
    # Remove dynamic sub-agent if created
    subagent_path = Path(config.DATA_DIR) / "generated_agents" / "diag_mock_subagent_agent.py"
    if subagent_path.exists():
        subagent_path.unlink()

    # Consolidate results (Auditor behavior)
    working = [r for r in results if r["status"] == "working"]
    failed = [r for r in results if r["status"] == "failed"]
    offline = [r for r in results if r["status"] == "offline"]
    config_missing = [r for r in results if r["status"] == "config_missing"]

    print("\n================ DIAGNOSTICS AUDIT REPORT ================")
    print(f"Total Tools Evaluated: {len(results)}")
    print(f"Working: {len(working)}")
    print(f"Failed: {len(failed)}")
    print(f"Offline: {len(offline)}")
    print(f"Config Missing: {len(config_missing)}\n")

    if failed:
        print("--- DETAILED FAILURE REPORT ---")
        for f in failed:
            print(f"Tool: `{f['tool']}`")
            print(f"  Result: {f['output']}\n")

    if offline:
        print("--- OFFLINE HOSTS REPORT ---")
        for o in offline:
            print(f"Tool: `{o['tool']}` -> {o['output']}")

    if config_missing:
        print("\n--- MISSING CREDENTIALS REPORT ---")
        for c in config_missing:
            print(f"Tool: `{c['tool']}` -> {c['output']}")

if __name__ == "__main__":
    asyncio.run(run_diagnostics())
