#!/usr/bin/env python3
"""
Coding Agent - First Principles Implementation
A minimal, functional coding agent that:
1. Plans tasks into steps
2. Explores the codebase (read files, map structure)
3. Reasons about changes needed
4. Edits files safely
5. Verifies via running commands
6. Loops until done
"""

import os
import re
import subprocess
import json
import ast
import sys
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple
from enum import Enum

# Add project root to path for utils import
PROJECT_ROOT = Path(__file__).parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class StepStatus(Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    DONE = "done"
    FAILED = "failed"


@dataclass
class Step:
    id: int
    description: str
    status: StepStatus = StepStatus.PENDING
    result: str = ""
    
    def mark_done(self, result: str = ""):
        self.status = StepStatus.DONE
        self.result = result
    
    def mark_failed(self, error: str):
        self.status = StepStatus.FAILED
        self.result = error


@dataclass
class Task:
    description: str
    steps: List[Step] = field(default_factory=list)
    current_step: int = 0
    context: Dict[str, Any] = field(default_factory=dict)
    
    def add_step(self, description: str) -> Step:
        step = Step(id=len(self.steps) + 1, description=description)
        self.steps.append(step)
        return step
    
    def get_current_step(self) -> Optional[Step]:
        if self.current_step < len(self.steps):
            return self.steps[self.current_step]
        return None
    
    def advance(self):
        if self.current_step < len(self.steps):
            self.current_step += 1
    
    def is_complete(self) -> bool:
        return self.current_step >= len(self.steps)


class FileManager:
    """Handles all file operations - the 'explore' and 'edit' capabilities."""
    
    def __init__(self, root: str = "."):
        self.root = Path(root).resolve()
    
    def read_file(self, path: str) -> Tuple[bool, str]:
        """Read a file, return (success, content_or_error)."""
        try:
            full_path = self.root / path
            if not full_path.exists():
                return False, f"File not found: {path}"
            content = full_path.read_text(encoding='utf-8')
            return True, content
        except Exception as e:
            return False, str(e)
    
    def write_file(self, path: str, content: str) -> Tuple[bool, str]:
        """Write a file, creating directories if needed."""
        try:
            full_path = self.root / path
            full_path.parent.mkdir(parents=True, exist_ok=True)
            full_path.write_text(content, encoding='utf-8')
            return True, f"Wrote {len(content)} chars to {path}"
        except Exception as e:
            return False, str(e)
    
    def edit_file(self, path: str, old: str, new: str) -> Tuple[bool, str]:
        """Replace 'old' with 'new' in file. Validates Python syntax if .py file."""
        try:
            full_path = self.root / path
            if not full_path.exists():
                return False, f"File not found: {path}"
            
            content = full_path.read_text(encoding='utf-8')
            if old not in content:
                return False, f"Pattern not found in {path}"
            
            new_content = content.replace(old, new, 1)
            
            # Validate Python syntax if it's a Python file
            if path.endswith('.py'):
                try:
                    ast.parse(new_content)
                except SyntaxError as e:
                    return False, f"Syntax error after edit: {e}"
            
            full_path.write_text(new_content, encoding='utf-8')
            return True, f"Edited {path}"
        except Exception as e:
            return False, str(e)
    
    def list_directory(self, path: str = ".") -> Tuple[bool, str]:
        """List contents of a directory."""
        try:
            full_path = self.root / path
            if not full_path.exists():
                return False, f"Directory not found: {path}"
            items = []
            for item in sorted(full_path.iterdir()):
                prefix = "📁 " if item.is_dir() else "📄 "
                items.append(f"{prefix}{item.name}")
            return True, "\n".join(items)
        except Exception as e:
            return False, str(e)
    
    def grep(self, pattern: str, path: str = ".") -> Tuple[bool, str]:
        """Search for pattern in files."""
        try:
            full_path = self.root / path
            matches = []
            if full_path.is_file():
                files = [full_path]
            else:
                files = list(full_path.rglob("*"))
            
            for file_path in files:
                if file_path.is_file() and not any(part.startswith('.') for part in file_path.parts):
                    try:
                        content = file_path.read_text(encoding='utf-8', errors='ignore')
                        if pattern in content:
                            lines = content.split('\n')
                            for i, line in enumerate(lines, 1):
                                if pattern in line:
                                    rel_path = file_path.relative_to(self.root)
                                    matches.append(f"{rel_path}:{i}:{line.strip()}")
                    except:
                        continue
            
            if matches:
                return True, "\n".join(matches[:50])  # Limit results
            return True, "No matches found"
        except Exception as e:
            return False, str(e)
    
    def repo_map(self, path: str = ".") -> Tuple[bool, str]:
        """Generate a structural map of Python files."""
        try:
            full_path = self.root / path
            python_files = list(full_path.rglob("*.py"))
            
            lines = [f"Repository map for: {path}", "=" * 50]
            
            for py_file in sorted(python_files):
                if any(part.startswith('.') for part in py_file.parts):
                    continue
                
                rel_path = py_file.relative_to(self.root)
                lines.append(f"\n📄 {rel_path}")
                
                try:
                    content = py_file.read_text(encoding='utf-8')
                    tree = ast.parse(content)
                    
                    for node in ast.iter_child_nodes(tree):
                        if isinstance(node, ast.ClassDef):
                            methods = [n.name for n in node.body if isinstance(n, ast.FunctionDef)]
                            methods_str = f" (methods: {', '.join(methods[:5])})" if methods else ""
                            lines.append(f"  class {node.name}{methods_str}")
                        elif isinstance(node, ast.FunctionDef):
                            lines.append(f"  def {node.name}()")
                except:
                    lines.append("  [parse error]")
            
            return True, "\n".join(lines)
        except Exception as e:
            return False, str(e)


class CommandRunner:
    """Runs shell commands for verification."""
    
    def __init__(self, root: str = "."):
        self.root = Path(root).resolve()
    
    def run(self, command: str, timeout: int = 30) -> Tuple[bool, str]:
        """Run a command, return (success, output)."""
        try:
            # Security: only allow safe commands
            allowed = ['python', 'pytest', 'python3', 'git', 'ls', 'cat', 'echo', 'node', 'npm']
            cmd_parts = command.split()
            if cmd_parts[0] not in allowed:
                return False, f"Command '{cmd_parts[0]}' not in allowlist"
            
            result = subprocess.run(
                command,
                shell=True,
                cwd=self.root,
                capture_output=True,
                text=True,
                timeout=timeout
            )
            
            output = result.stdout
            if result.stderr:
                output += "\n[stderr] " + result.stderr
            
            return result.returncode == 0, output
        except subprocess.TimeoutExpired:
            return False, f"Command timed out after {timeout}s"
        except Exception as e:
            return False, str(e)


class Planner:
    """Breaks down tasks into steps."""
    
    def plan(self, task_description: str) -> Task:
        """Create a plan for the given task."""
        task = Task(description=task_description)
        
        # Simple heuristic planning based on keywords
        desc_lower = task_description.lower()
        
        if "create" in desc_lower or "write" in desc_lower or "implement" in desc_lower:
            task.add_step("Analyze requirements and plan structure")
            task.add_step("Create/modify necessary files")
            task.add_step("Verify the implementation works")
        elif "fix" in desc_lower or "bug" in desc_lower or "error" in desc_lower:
            task.add_step("Explore codebase to locate the issue")
            task.add_step("Identify root cause")
            task.add_step("Apply minimal fix")
            task.add_step("Verify fix with tests")
        elif "refactor" in desc_lower or "clean" in desc_lower:
            task.add_step("Map current codebase structure")
            task.add_step("Identify refactoring targets")
            task.add_step("Apply refactoring safely")
            task.add_step("Verify no regressions")
        else:
            task.add_step("Explore the codebase")
            task.add_step("Determine necessary changes")
            task.add_step("Implement changes")
            task.add_step("Verify results")
        
        return task


class CodingAgent:
    """The main agent that orchestrates planning, exploration, editing, and verification."""
    
    def __init__(self, root: str = "."):
        self.root = Path(root).resolve()
        self.files = FileManager(root)
        self.commands = CommandRunner(root)
        self.planner = Planner()
        self.history: List[Dict] = []
    
    def log(self, action: str, details: str):
        """Log an action for transparency."""
        entry = {"action": action, "details": details}
        self.history.append(entry)
        print(f"[{action}] {details}")
    
    def execute_step(self, task: Task, step: Step) -> bool:
        """Execute a single step using available tools."""
        step.status = StepStatus.IN_PROGRESS
        desc_lower = step.description.lower()
        
        self.log("STEP_START", f"#{step.id}: {step.description}")
        
        try:
            # Exploration steps
            if "explore" in desc_lower or "locate" in desc_lower or "find" in desc_lower:
                if "map" in desc_lower:
                    success, result = self.files.repo_map()
                else:
                    # Try to grep for relevant terms
                    keywords = self._extract_keywords(task.description)
                    if keywords:
                        success, result = self.files.grep(keywords[0])
                    else:
                        success, result = self.files.list_directory()
                task.context['exploration'] = result
                step.mark_done(result)
                self.log("EXPLORE", result[:200] + "..." if len(result) > 200 else result)
                return True
            
            # Analysis/Reasoning steps
            elif "analyze" in desc_lower or "identify" in desc_lower or "plan" in desc_lower:
                analysis = self._analyze(task)
                step.mark_done(analysis)
                self.log("ANALYZE", analysis)
                return True
            
            # Implementation steps
            elif "create" in desc_lower or "write" in desc_lower or "implement" in desc_lower:
                return self._handle_implementation(task, step)
            
            elif "modify" in desc_lower or "edit" in desc_lower or "fix" in desc_lower:
                return self._handle_edit(task, step)
            
            # Verification steps
            elif "verify" in desc_lower or "test" in desc_lower:
                return self._handle_verification(task, step)
            
            else:
                # Generic step - try to infer from context
                return self._handle_generic(task, step)
                
        except Exception as e:
            step.mark_failed(str(e))
            self.log("ERROR", str(e))
            return False
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract potential search keywords from text."""
        # Simple extraction of capitalized or quoted words
        words = re.findall(r'\b[A-Z][a-z]+\b', text)
        return words[:3] if words else []
    
    def _analyze(self, task: Task) -> str:
        """Analyze the current context and produce a plan."""
        exploration = task.context.get('exploration', '')
        return f"Based on exploration:\n{exploration[:500]}\n\nPlan: Implement minimal changes to achieve goal."
    
    def _handle_implementation(self, task: Task, step: Step) -> bool:
        """Handle file creation/writing."""
        # Extract filename from context or create default
        desc = task.description.lower()
        
        # Try to find a filename in the description
        filename_match = re.search(r'(\w+\.py)', desc)
        if filename_match:
            filename = filename_match.group(1)
        else:
            filename = "output.py"
        
        # Generate basic content based on task
        content = self._generate_code(task.description)
        
        success, result = self.files.write_file(filename, content)
        if success:
            step.mark_done(f"Created {filename}")
            task.context['last_file'] = filename
        else:
            step.mark_failed(result)
        return success
    
    def _handle_edit(self, task: Task, step: Step) -> bool:
        """Handle file modifications."""
        # This would need more context about what to change
        # For now, mark as needing manual specification
        step.mark_done("Edit requires specific old/new patterns - specify in task")
        return True
    
    def _handle_verification(self, task: Task, step: Step) -> bool:
        """Run verification commands."""
        last_file = task.context.get('last_file', '')
        
        if last_file.endswith('.py'):
            # Try to run the file or pytest
            success, result = self.commands.run(f"python {last_file}")
            if not success and 'pytest' in task.description.lower():
                success, result = self.commands.run("pytest -q")
        else:
            success, result = self.commands.run("ls -la")
        
        if success:
            step.mark_done(f"Verification passed:\n{result}")
        else:
            step.mark_failed(f"Verification failed:\n{result}")
        return success
    
    def _handle_generic(self, task: Task, step: Step) -> bool:
        """Handle generic steps."""
        step.mark_done("Completed (generic step)")
        return True
    
    def _generate_code(self, description: str) -> str:
        """Generate basic code structure based on description."""
        return f'''#!/usr/bin/env python3
"""
Generated based on: {description}
"""

def main():
    """Main entry point."""
    print("Hello from generated code!")
    # TODO: Implement based on: {description}

if __name__ == "__main__":
    main()
'''
    
    def run(self, task_description: str) -> Dict:
        """Run the full agent loop on a task."""
        self.log("TASK_START", task_description)
        
        # Plan
        task = self.planner.plan(task_description)
        self.log("PLAN", f"Created {len(task.steps)} steps")
        for s in task.steps:
            print(f"  {s.id}. {s.description}")
        
        # Execute
        while not task.is_complete():
            step = task.get_current_step()
            if not step:
                break
            
            success = self.execute_step(task, step)
            if not success and step.status == StepStatus.FAILED:
                self.log("HALT", f"Step {step.id} failed, stopping")
                break
            
            task.advance()
        
        # Summary
        completed = sum(1 for s in task.steps if s.status == StepStatus.DONE)
        failed = sum(1 for s in task.steps if s.status == StepStatus.FAILED)
        
        summary = {
            "task": task_description,
            "total_steps": len(task.steps),
            "completed": completed,
            "failed": failed,
            "steps": [
                {
                    "id": s.id,
                    "description": s.description,
                    "status": s.status.value,
                    "result": s.result[:200] if s.result else ""
                }
                for s in task.steps
            ]
        }
        
        self.log("TASK_END", f"Completed {completed}/{len(task.steps)} steps")
        return summary


def main():
    """CLI entry point."""
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python coding_agent.py '<task description>'")
        print("\nExample:")
        print('  python coding_agent.py "Create a hello world script"')
        sys.exit(1)
    
    task_description = sys.argv[1]
    agent = CodingAgent()
    result = agent.run(task_description)
    
    print("\n" + "=" * 50)
    print("FINAL RESULT:")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
