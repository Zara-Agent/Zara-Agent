#!/usr/bin/env python3
"""
Example usage of the Coding Agent.
Demonstrates how to use the agent programmatically.
"""

import os
import sys
from pathlib import Path

# Import the agent
from coding_agent import CodingAgent, FileManager, CommandRunner


def demo_file_operations():
    """Demonstrate file manager capabilities."""
    print("=" * 60)
    print("DEMO: File Operations")
    print("=" * 60)
    
    fm = FileManager(".")
    
    # Create a sample file
    print("\n1. Creating a sample file...")
    success, msg = fm.write_file("demo_sample.py", '''
def greet(name):
    return f"Hello, {name}!"

if __name__ == "__main__":
    print(greet("World"))
''')
    print(f"   Result: {msg}")
    
    # Read it back
    print("\n2. Reading the file...")
    success, content = fm.read_file("demo_sample.py")
    print(f"   Content preview:\n   {content[:100]}...")
    
    # Edit it
    print("\n3. Editing the file...")
    success, msg = fm.edit_file("demo_sample.py", 'def greet(name):', 'def greet(name: str) -> str:')
    print(f"   Result: {msg}")
    
    # Verify edit
    success, content = fm.read_file("demo_sample.py")
    print(f"   New content:\n{content}")
    
    # List directory
    print("\n4. Listing directory...")
    success, listing = fm.list_directory(".")
    print(f"   Files: {listing[:200]}...")
    
    # Grep
    print("\n5. Searching for 'greet'...")
    success, matches = fm.grep("greet")
    print(f"   Matches:\n{matches}")
    
    # Repo map
    print("\n6. Generating repo map...")
    success, map_str = fm.repo_map(".")
    print(f"   Map:\n{map_str[:500]}...")
    
    # Cleanup
    os.remove("demo_sample.py")
    print("\n✓ File operations demo complete")


def demo_command_runner():
    """Demonstrate command execution."""
    print("\n" + "=" * 60)
    print("DEMO: Command Runner")
    print("=" * 60)
    
    cr = CommandRunner(".")
    
    print("\n1. Running 'echo' command...")
    success, output = cr.run("echo 'Hello from agent'")
    print(f"   Success: {success}, Output: {output.strip()}")
    
    print("\n2. Running Python...")
    success, output = cr.run("python -c \"print(2+2)\" ")
    print(f"   Success: {success}, Output: {output.strip()}")
    
    print("\n3. Attempting disallowed command...")
    success, output = cr.run("curl example.com")
    print(f"   Success: {success}, Output: {output}")
    
    print("\n✓ Command runner demo complete")


def demo_agent_task():
    """Demonstrate full agent running a task."""
    print("\n" + "=" * 60)
    print("DEMO: Full Agent Task")
    print("=" * 60)
    
    agent = CodingAgent(".")
    
    print("\nRunning agent with task: 'Create a greeting module'")
    print("-" * 60)
    
    result = agent.run("Create a greeting module")
    
    print("-" * 60)
    print(f"\nTask completed: {result['completed']}/{result['total_steps']} steps")
    print(f"Files created: Check output.py in current directory")
    
    # Show the created file
    if os.path.exists("output.py"):
        print("\nGenerated file content:")
        with open("output.py") as f:
            print(f.read())
        os.remove("output.py")
    
    print("\n✓ Agent task demo complete")


def demo_planning():
    """Demonstrate task planning."""
    print("\n" + "=" * 60)
    print("DEMO: Task Planning")
    print("=" * 60)
    
    from coding_agent import Planner
    
    planner = Planner()
    
    tasks = [
        "Create a web scraper",
        "Fix the authentication bug",
        "Refactor the database module"
    ]
    
    for task_desc in tasks:
        print(f"\nTask: {task_desc}")
        task = planner.plan(task_desc)
        print("Plan:")
        for step in task.steps:
            print(f"  {step.id}. {step.description}")
    
    print("\n✓ Planning demo complete")


def main():
    """Run all demos."""
    print("\n" + "=" * 60)
    print("CODING AGENT - FIRST PRINCIPLES IMPLEMENTATION")
    print("=" * 60)
    
    demo_file_operations()
    demo_command_runner()
    demo_planning()
    demo_agent_task()
    
    print("\n" + "=" * 60)
    print("ALL DEMOS COMPLETE")
    print("=" * 60)
    print("\nThe coding agent demonstrates:")
    print("  1. Planning - breaking tasks into steps")
    print("  2. Exploration - reading files, mapping codebase")
    print("  3. Reasoning - analyzing and deciding")
    print("  4. Editing - safely modifying files")
    print("  5. Verification - running commands to verify")
    print("  6. Looping - continuing until task is done")


if __name__ == "__main__":
    main()
