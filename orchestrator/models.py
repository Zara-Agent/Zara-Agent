"""
models.py — Core data models for the Autonomous AI Agent Orchestrator.

Phase 1 MVP: Simple linear task decomposition.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from typing import Any, Dict, List, Optional, Set


class TaskStatus(Enum):
    """Execution states for a task in the orchestration lifecycle."""
    PENDING = auto()      # Task created but not yet started
    RUNNING = auto()      # Task is currently executing
    COMPLETED = auto()    # Task finished successfully
    FAILED = auto()       # Task failed with error
    BLOCKED = auto()      # Task waiting for dependencies
    CANCELLED = auto()    # Task was cancelled before completion


@dataclass
class TaskResult:
    """Result of task execution."""
    success: bool
    output: Any = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.utcnow)

    @property
    def is_ok(self) -> bool:
        return self.success and self.error is None


@dataclass
class Task:
    """
    A single unit of work in the orchestration DAG.
    
    Phase 1: Linear execution (dependencies form a simple chain).
    Phase 2+: Full DAG support with parallel execution.
    """
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    name: str = "unnamed_task"
    description: str = ""
    agent_type: str = "default"  # Maps to AgentRegistry
    
    # Task configuration
    prompt: str = ""  # The actual work to be done
    tools: List[str] = field(default_factory=list)  # Required tool names
    
    # Execution state
    status: TaskStatus = TaskStatus.PENDING
    result: Optional[TaskResult] = None
    
    # DAG relationships (Phase 1: single predecessor for linear chain)
    dependencies: Set[str] = field(default_factory=set)  # Task IDs that must complete first
    
    # Metadata
    created_at: datetime = field(default_factory=datetime.utcnow)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    
    # Context from blackboard (keys to read/write)
    input_keys: List[str] = field(default_factory=list)
    output_keys: List[str] = field(default_factory=list)
    
    def mark_running(self) -> None:
        """Transition task to RUNNING state."""
        self.status = TaskStatus.RUNNING
        self.started_at = datetime.utcnow()
    
    def mark_completed(self, result: TaskResult) -> None:
        """Transition task to COMPLETED state."""
        self.status = TaskStatus.COMPLETED
        self.result = result
        self.completed_at = datetime.utcnow()
    
    def mark_failed(self, error: str, output: Any = None) -> None:
        """Transition task to FAILED state."""
        self.status = TaskStatus.FAILED
        self.result = TaskResult(success=False, output=output, error=error)
        self.completed_at = datetime.utcnow()
    
    def mark_blocked(self) -> None:
        """Transition task to BLOCKED state (waiting on dependencies)."""
        self.status = TaskStatus.BLOCKED
    
    def mark_cancelled(self) -> None:
        """Transition task to CANCELLED state."""
        self.status = TaskStatus.CANCELLED
        self.completed_at = datetime.utcnow()
    
    @property
    def is_terminal(self) -> bool:
        """Check if task has reached a terminal state."""
        return self.status in {
            TaskStatus.COMPLETED,
            TaskStatus.FAILED,
            TaskStatus.CANCELLED
        }
    
    @property
    def duration_ms(self) -> Optional[int]:
        """Calculate task duration in milliseconds."""
        if self.started_at is None:
            return None
        end = self.completed_at or datetime.utcnow()
        return int((end - self.started_at).total_seconds() * 1000)


@dataclass
class TaskDAG:
    """
    Directed Acyclic Graph of tasks for execution.
    
    Phase 1 MVP: Linear chain of tasks (each task depends on previous).
    """
    tasks: Dict[str, Task] = field(default_factory=dict)
    root_task_id: Optional[str] = None
    
    def add_task(self, task: Task) -> Task:
        """Add a task to the DAG."""
        self.tasks[task.id] = task
        if self.root_task_id is None:
            self.root_task_id = task.id
        return task
    
    def get_task(self, task_id: str) -> Optional[Task]:
        """Retrieve a task by ID."""
        return self.tasks.get(task_id)
    
    def get_ready_tasks(self) -> List[Task]:
        """
        Get all tasks that are ready to execute.
        A task is ready when all dependencies are completed.
        """
        ready = []
        for task in self.tasks.values():
            if task.status != TaskStatus.PENDING:
                continue
            
            # Check if all dependencies are completed
            deps_completed = all(
                self.tasks.get(dep_id) is not None and 
                self.tasks[dep_id].status == TaskStatus.COMPLETED
                for dep_id in task.dependencies
            )
            if deps_completed:
                ready.append(task)
        return ready
    
    def get_next_linear_task(self) -> Optional[Task]:
        """
        Phase 1: Get the next task in linear sequence.
        Returns the first PENDING task whose dependencies are all completed.
        """
        for task in self.tasks.values():
            if task.status == TaskStatus.PENDING:
                deps_completed = all(
                    self.tasks.get(dep_id) is not None and 
                    self.tasks[dep_id].status == TaskStatus.COMPLETED
                    for dep_id in task.dependencies
                )
                if deps_completed:
                    return task
        return None
    
    @property
    def is_complete(self) -> bool:
        """Check if all tasks have reached a terminal state."""
        return all(task.is_terminal for task in self.tasks.values())
    
    @property
    def has_failures(self) -> bool:
        """Check if any task has failed."""
        return any(
            task.status == TaskStatus.FAILED 
            for task in self.tasks.values()
        )
    
    def create_linear_chain(self, task_configs: List[Dict[str, Any]]) -> List[Task]:
        """
        Create a linear chain of tasks (Phase 1 MVP).
        Each task depends on the previous one.
        """
        tasks = []
        prev_task_id: Optional[str] = None
        
        for config in task_configs:
            task = Task(**config)
            if prev_task_id:
                task.dependencies.add(prev_task_id)
            self.add_task(task)
            tasks.append(task)
            prev_task_id = task.id
        
        return tasks
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize DAG to dictionary."""
        return {
            "tasks": {
                tid: {
                    "id": t.id,
                    "name": t.name,
                    "description": t.description,
                    "agent_type": t.agent_type,
                    "status": t.status.name,
                    "dependencies": list(t.dependencies),
                    "result": {
                        "success": t.result.success,
                        "error": t.result.error,
                    } if t.result else None,
                }
                for tid, t in self.tasks.items()
            },
            "root_task_id": self.root_task_id,
            "is_complete": self.is_complete,
            "has_failures": self.has_failures,
        }
