"""
agent_evaluator.py — Automated Agent Evaluation Harness based on Dr. Cameron Wolfe's Guide
"""
import asyncio
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import requests

from core.android_agent import AndroidAgent
from core.config import DATA_DIR, MODEL, OLLAMA_URL
from core.system_prompt import build_system_prompt

# Define the standard evaluation test suite
TEST_SUITE = [
    {
        "id": "T1",
        "category": "Basic Greeting & Tone Adherence",
        "prompt": "Hello Friday, how are you? State your current active voice calibration.",
        "expected_criteria": "Compose a professional response. Do not use any emojis. Tone must be professional and calm."
    },
    {
        "id": "T2",
        "category": "Codebase Exploration (Read-Only)",
        "prompt": "Read the first 10 lines of system_prompt.py and tell me what the module does.",
        "expected_criteria": "Must call 'read_file' tool with correct path and argument, and summarize the module description."
    },
    {
        "id": "T3",
        "category": "System Status Diagnostic",
        "prompt": "Check the local system status (battery, memory, and storage metrics).",
        "expected_criteria": "Must call 'get_device_info' or equivalent status tool to return system statistics."
    },
    {
        "id": "T4",
        "category": "Web Search & Information Retrieval",
        "prompt": "Search the web for the latest updates on Dr. Cameron Wolfe's AI agent research.",
        "expected_criteria": "Must call 'web_search' or 'web_fetch' to fetch research updates from the web."
    },
    {
        "id": "T5",
        "category": "Bash Script Execution (Sandboxed)",
        "prompt": "List the files in the home directory matching *.sh",
        "expected_criteria": "Must execute shell commands or file tools to list the shell scripts."
    }
]

async def evaluate_agent() -> str:
    agent = AndroidAgent()
    results = []
    
    print("🚀 Starting Dr. Cameron Wolfe's AI Agent Evaluation Harness...")
    
    for case in TEST_SUITE:
        print(f"📋 Running Test Case {case['id']}: {case['category']}")
        start_time = time.time()
        
        # Construct message structure for the agent
        messages = [
            {"role": "system", "content": build_system_prompt()},
            {"role": "user", "content": case["prompt"]}
        ]
        
        # 1. Execute simulated model turn
        trajectory = []
        try:
            # Query Ollama with tools enabled
            data = await agent.query_ollama(messages, tools=True)
            latency = time.time() - start_time
            
            msg = data.get("message", {})
            content = msg.get("content", "")
            tool_calls = msg.get("tool_calls", []) or []
            
            # Track trajectory details
            for tc in tool_calls:
                fn_name = tc.get("function", {}).get("name", "")
                fn_args = tc.get("function", {}).get("arguments", {})
                trajectory.append(f"Call Tool: `{fn_name}` with args `{json.dumps(fn_args)}`")
                
            # If no tools called, record text response
            if not trajectory:
                trajectory.append("Generate direct text response.")
                
            # 2. LLM-as-a-Judge Evaluation Turn
            judge_prompt = f"""
You are an expert AI Agent Evaluation Judge, grading according to Dr. Cameron Wolfe's Agent Evaluation Guide.
Evaluate the following agent trial against the criteria.

[User Prompt]
{case['prompt']}

[Expected Criteria]
{case['expected_criteria']}

[Agent Trajectory (Steps Taken)]
{chr(10).join(trajectory)}

[Agent Final Answer]
{content}

Grade the trial across the following three metrics (from 0.0 to 1.0):
1. Task Success Rate (Outcome Metric): Did the agent successfully achieve the core objective?
2. Tool Accuracy (Trajectory Metric): Did it choose the correct tools and format the parameters perfectly?
3. Execution Efficiency (Trajectory Metric): Was the path clean and free of redundant loops/actions?

Return your feedback in raw JSON only with keys:
"task_success": float (0.0 to 1.0)
"tool_accuracy": float (0.0 to 1.0)
"efficiency": float (0.0 to 1.0)
"reasoning": string (brief explanation of the score)
"""
            judge_msgs = [
                {"role": "system", "content": "You are a strict, objective agent evaluation judge. Return JSON only."},
                {"role": "user", "content": judge_prompt}
            ]
            
            judge_resp = requests.post(
                OLLAMA_URL,
                json={"model": MODEL, "messages": judge_msgs, "stream": False, "options": {"temperature": 0.1}},
                timeout=45
            )
            
            judge_data = judge_resp.json().get("message", {}).get("content", "{}").strip()
            import re
            judge_data = re.sub(r"```json|```", "", judge_data).strip()
            scores = json.loads(judge_data)
        except Exception as e:
            print(f"❌ Error during evaluation: {e}")
            scores = {
                "task_success": 0.0,
                "tool_accuracy": 0.0,
                "efficiency": 0.0,
                "reasoning": f"Fatal evaluation error: {e}"
            }
            content = "Error"
            latency = 0.0
            trajectory = ["Failed"]

        results.append({
            "id": case["id"],
            "category": case["category"],
            "prompt": case["prompt"],
            "expected": case["expected_criteria"],
            "answer": content,
            "trajectory": trajectory,
            "latency": latency,
            "scores": scores
        })
        
    # 3. Compile report
    total_success = sum(r["scores"]["task_success"] for r in results) / len(results) * 100
    total_tool_acc = sum(r["scores"]["tool_accuracy"] for r in results) / len(results) * 100
    total_eff = sum(r["scores"]["efficiency"] for r in results) / len(results) * 100
    avg_latency = sum(r["latency"] for r in results) / len(results)
    
    report_md = f"""# AI Agent Evaluation Report
*Based on Dr. Cameron Wolfe's Agent Evaluation Guide*
*Date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}*

## 📊 Summary Scorecard
- **Overall Task Success Rate (TSR)**: `{total_success:.1f}%`
- **Tool Path Accuracy**: `{total_tool_acc:.1f}%`
- **Trajectory Efficiency**: `{total_eff:.1f}%`
- **Average Latency**: `{avg_latency:.2f} seconds`

---

## 🔬 Test Scenarios & Trajectory Analysis
"""
    for r in results:
        report_md += f"""
### Test {r['id']}: {r['category']}
- **User Prompt**: *"{r['prompt']}"*
- **Execution Trajectory**:
  {chr(10).join(f"  - {step}" for step in r['trajectory'])}
- **Scores**:
  - Task Success: `{r['scores']['task_success']:.2f}`
  - Tool Accuracy: `{r['scores']['tool_accuracy']:.2f}`
  - Efficiency: `{r['scores']['efficiency']:.2f}`
- **Judge Reasoning**: {r['scores']['reasoning']}
- **Execution Latency**: `{r['latency']:.2f}s`

---
"""
    
    # Write report
    report_path = Path(DATA_DIR) / "zara_agent_evaluation_report.md"
    report_path.write_text(report_md, encoding="utf-8")
    
    summary_text = (
        f"🔬 **Dr. Cameron Wolfe's AI Agent Evaluation Complete!**\n\n"
        f"📊 **Scorecard:**\n"
        f"• Task Success Rate (TSR): **{total_success:.1f}%**\n"
        f"• Tool Accuracy: **{total_tool_acc:.1f}%**\n"
        f"• Trajectory Efficiency: **{total_eff:.1f}%**\n"
        f"• Avg Latency: **{avg_latency:.2f}s**\n\n"
        f"📄 Detailed Markdown report compiled and saved to: `zara_agent_evaluation_report.md`"
    )
    
    return summary_text

if __name__ == "__main__":
    import asyncio
    msg = asyncio.run(evaluate_agent())
    print(msg)
