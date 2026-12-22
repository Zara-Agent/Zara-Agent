"""
tool_evolver.py — Genetic evolution system for self-modifying tool code.
Tools that fail are evolved via LLM; successful variants become champions.
"""
import hashlib
import json
import logging
import sqlite3
import time
from typing import Dict, List, Optional

import requests

from core.config import GENE_POOL_PATH, EVOLUTION_MODEL, OLLAMA_GENERATE_URL
from core.security import validate_evolved_code

logger = logging.getLogger(__name__)


class GeneticEvolver:
    def __init__(self):
        self.conn    = sqlite3.connect(GENE_POOL_PATH, check_same_thread=False)
        self.session = requests.Session()
        self._init_db()

    def _init_db(self):
        cur = self.conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS genes (
                gene_id TEXT PRIMARY KEY,
                tool_name TEXT NOT NULL,
                code TEXT NOT NULL,
                fitness_score REAL DEFAULT 0.0,
                success_count INTEGER DEFAULT 0,
                fail_count INTEGER DEFAULT 0,
                birth_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                parent_id TEXT,
                mutation_reason TEXT,
                avg_execution_time REAL DEFAULT 0.0,
                is_champion INTEGER DEFAULT 0
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS execution_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                gene_id TEXT,
                tool_name TEXT,
                input_hash TEXT,
                output TEXT,
                error TEXT,
                execution_time REAL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (gene_id) REFERENCES genes(gene_id)
            )
        """)
        self.conn.commit()

    # ── champion ──────────────────────────────────────────────────────────────
    def get_champion(self, tool_name: str) -> Optional[Dict]:
        cur = self.conn.cursor()
        cur.execute("""
            SELECT gene_id, code FROM genes
            WHERE tool_name = ? AND is_champion = 1
            ORDER BY fitness_score DESC, success_count DESC
            LIMIT 1
        """, (tool_name,))
        row = cur.fetchone()
        return {"id": row[0], "code": row[1]} if row else None

    def promote_gene(self, gene_id: str, tool_name: str):
        cur = self.conn.cursor()
        cur.execute("UPDATE genes SET is_champion = 0 WHERE tool_name = ?", (tool_name,))
        cur.execute("UPDATE genes SET is_champion = 1 WHERE gene_id = ?", (gene_id,))
        self.conn.commit()

    # ── sandbox execution ─────────────────────────────────────────────────────
    def sandbox_execute(self, code: str, context: Dict) -> Dict:
        safe_globals = {
            "__builtins__": {
                "len": len, "str": str, "int": int, "float": float,
                "dict": dict, "list": list, "print": print,
                "json": json, "re": __import__("re"), "time": time,
                "hashlib": hashlib, "datetime": __import__("datetime").datetime,
                "timedelta": __import__("datetime").timedelta,
                "subprocess": __import__("subprocess"),
                "os": __import__("os"),
            },
            "context": context,
            "result": None,
        }
        start = time.time()
        try:
            exec(code, safe_globals)
            return {
                "status": "success",
                "data": safe_globals["result"],
                "execution_time": time.time() - start,
            }
        except Exception as e:
            return {
                "status": "error",
                "error": f"{type(e).__name__}: {str(e)}",
                "execution_time": time.time() - start,
            }

    # ── evolution ─────────────────────────────────────────────────────────────
    async def evolve_tool(
        self,
        tool_name: str,
        failed_code: Optional[str],
        error_msg: str,
        context: Dict,
    ) -> Optional[str]:
        try:
            prompt = f"""You are an expert Python programmer fixing Android automation code.

TOOL: {tool_name}
FAILED CODE:
```python
{failed_code or "# No previous code - create from scratch"}
```
ERROR: {error_msg}
CONTEXT: {json.dumps(context, indent=2, default=str)[:500]}

TASK: Write a Python function that:
1. Is named `execute`
2. Takes no arguments (uses `context` dict from global scope)
3. Stores output in `result` variable
4. Handles the specific error above
5. Uses only safe builtins: json, re, subprocess, os.path, time, datetime
6. Has timeout handling and error recovery

Return ONLY the Python code, no explanation."""

            response = self.session.post(
                OLLAMA_GENERATE_URL,
                json={
                    "model": EVOLUTION_MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.3},
                },
                timeout=30.0,
            )
            generated = response.json().get("response", "")

            # Extract code block
            import re
            code_match = re.search(r'```python\s*(.*?)\s*```', generated, re.DOTALL)
            if code_match:
                new_code = code_match.group(1)
            else:
                lines      = generated.split('\n')
                code_lines = []
                in_code    = False
                for line in lines:
                    if line.strip().startswith('def ') or in_code:
                        in_code = True
                        code_lines.append(line)
                new_code = '\n'.join(code_lines)
            
            new_code = new_code.strip()
            # Auto-heal evolved code missing direct global 'result' assignment
            if "def execute(" in new_code and "result =" not in new_code and "result=" not in new_code:
                new_code += "\n\nresult = execute()"

            if not validate_evolved_code(new_code):
                logger.error("Generated code failed validation")
                return None

            gene_id = hashlib.sha256(new_code.encode()).hexdigest()[:16]
            cur = self.conn.cursor()
            cur.execute(
                "INSERT INTO genes (gene_id, tool_name, code, parent_id, mutation_reason)"
                " VALUES (?, ?, ?, ?, ?)",
                (
                    gene_id, tool_name, new_code,
                    failed_code[:50] if failed_code else None,
                    error_msg[:100],
                ),
            )
            self.conn.commit()
            logger.info(f"Evolved new gene {gene_id} for {tool_name}")
            return gene_id

        except Exception as e:
            logger.error(f"Evolution failed: {e}")
            return None

    # ── fitness tracking ──────────────────────────────────────────────────────
    def log_execution(self, gene_id: str, tool_name: str, context: Dict, result: Dict):
        cur     = self.conn.cursor()
        success = 1 if result["status"] == "success" else 0
        failed  = 0 if result["status"] == "success" else 1

        cur.execute("""
            UPDATE genes
            SET success_count = success_count + ?,
                fail_count = fail_count + ?,
                avg_execution_time = (avg_execution_time + ?) / 2.0,
                fitness_score = CASE
                    WHEN ? == 1 THEN fitness_score + 1.0
                    ELSE fitness_score - 2.0
                END
            WHERE gene_id = ?
        """, (success, failed, result.get("execution_time", 0), success, gene_id))

        input_hash = hashlib.sha256(
            json.dumps(context, sort_keys=True).encode()
        ).hexdigest()
        cur.execute(
            "INSERT INTO execution_log"
            " (gene_id, tool_name, input_hash, output, error, execution_time)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (
                gene_id, tool_name, input_hash,
                json.dumps(result.get("data"))[:500] if result["status"] == "success" else None,
                result.get("error"),
                result.get("execution_time", 0),
            ),
        )
        self.conn.commit()

    # ── genealogy / reset ─────────────────────────────────────────────────────
    def get_genealogy(self, tool_name: Optional[str] = None) -> List[Dict]:
        cur = self.conn.cursor()
        if tool_name:
            cur.execute("""
                SELECT tool_name, gene_id, fitness_score, success_count, fail_count,
                       mutation_reason, is_champion, birth_time
                FROM genes WHERE tool_name = ? ORDER BY birth_time DESC LIMIT 10
            """, (tool_name,))
        else:
            cur.execute("""
                SELECT tool_name, gene_id, fitness_score, success_count, fail_count,
                       mutation_reason, is_champion, birth_time
                FROM genes ORDER BY birth_time DESC LIMIT 20
            """)
        cols = ["tool", "gene", "fitness", "success", "fail", "reason", "champion", "born"]
        return [dict(zip(cols, row)) for row in cur.fetchall()]

    def reset_tool(self, tool_name: str):
        cur = self.conn.cursor()
        cur.execute("DELETE FROM genes WHERE tool_name = ?", (tool_name,))
        cur.execute("DELETE FROM execution_log WHERE tool_name = ?", (tool_name,))
        self.conn.commit()
