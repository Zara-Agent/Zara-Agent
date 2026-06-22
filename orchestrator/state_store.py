"""
state_store.py — State persistence abstraction for the Orchestrator.

Provides pluggable backends for task state persistence:
- MemoryStateStore: In-memory storage (default for Phase 1 MVP)
- RedisStateStore: Redis backend (Phase 2+)
- PostgresStateStore: PostgreSQL backend (Phase 2+)

ECC Standards:
    - Explicit backend selection via factory
    - Async-first for I/O bound operations
    - Fail fast with clear error messages
"""
from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from .models import Task, TaskDAG, TaskStatus

logger = logging.getLogger(__name__)


class StateStore(ABC):
    """Abstract base class for state persistence backends."""
    
    @abstractmethod
    async def save_task(self, task: Task) -> bool:
        """Persist a single task."""
        pass
    
    @abstractmethod
    async def load_task(self, task_id: str) -> Optional[Task]:
        """Load a task by ID."""
        pass
    
    @abstractmethod
    async def save_dag(self, dag: TaskDAG) -> bool:
        """Persist an entire DAG."""
        pass
    
    @abstractmethod
    async def load_dag(self, dag_id: str) -> Optional[TaskDAG]:
        """Load a DAG by root task ID."""
        pass
    
    @abstractmethod
    async def list_active_dags(self) -> List[str]:
        """List IDs of all active (non-complete) DAGs."""
        pass
    
    @abstractmethod
    async def delete_dag(self, dag_id: str) -> bool:
        """Delete a DAG and all its tasks."""
        pass
    
    @abstractmethod
    async def checkpoint(self, dag: TaskDAG) -> bool:
        """Atomic checkpoint: save DAG and all tasks."""
        pass


class MemoryStateStore(StateStore):
    """
    In-memory state store for Phase 1 MVP.
    
    Non-persistent — data is lost on process restart.
    Suitable for testing and single-session orchestration.
    """
    
    def __init__(self):
        self._tasks: Dict[str, Task] = {}
        self._dags: Dict[str, TaskDAG] = {}
        self._checkpoints: Dict[str, Dict[str, Any]] = {}
    
    async def save_task(self, task: Task) -> bool:
        """Store task in memory."""
        self._tasks[task.id] = task
        return True
    
    async def load_task(self, task_id: str) -> Optional[Task]:
        """Retrieve task from memory."""
        return self._tasks.get(task_id)
    
    async def save_dag(self, dag: TaskDAG) -> bool:
        """Store DAG in memory."""
        if dag.root_task_id is None:
            raise ValueError("DAG must have a root_task_id")
        self._dags[dag.root_task_id] = dag
        return True
    
    async def load_dag(self, dag_id: str) -> Optional[TaskDAG]:
        """Retrieve DAG from memory."""
        return self._dags.get(dag_id)
    
    async def list_active_dags(self) -> List[str]:
        """List IDs of DAGs that are not complete."""
        active = []
        for dag_id, dag in self._dags.items():
            if not dag.is_complete:
                active.append(dag_id)
        return active
    
    async def delete_dag(self, dag_id: str) -> bool:
        """Remove DAG and its tasks from memory."""
        dag = self._dags.pop(dag_id, None)
        if dag:
            for task_id in dag.tasks:
                self._tasks.pop(task_id, None)
            return True
        return False
    
    async def checkpoint(self, dag: TaskDAG) -> bool:
        """Atomic in-memory checkpoint."""
        if dag.root_task_id is None:
            raise ValueError("DAG must have a root_task_id")
        
        # Store all tasks
        for task in dag.tasks.values():
            self._tasks[task.id] = task
        
        # Store DAG
        self._dags[dag.root_task_id] = dag
        
        # Store checkpoint metadata
        self._checkpoints[dag.root_task_id] = {
            "timestamp": datetime.utcnow().isoformat(),
            "task_count": len(dag.tasks),
            "is_complete": dag.is_complete,
        }
        
        return True
    
    def get_stats(self) -> Dict[str, Any]:
        """Get storage statistics."""
        return {
            "tasks": len(self._tasks),
            "dags": len(self._dags),
            "checkpoints": len(self._checkpoints),
        }
    
    def clear(self) -> None:
        """Clear all stored data."""
        self._tasks.clear()
        self._dags.clear()
        self._checkpoints.clear()


class FileStateStore(StateStore):
    """
    JSON file-based state store for Phase 1 MVP.
    
    Provides basic persistence without external dependencies.
    Not recommended for production (no concurrency control).
    """
    
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._memory = MemoryStateStore()
        self._loaded = False
    
    def _dag_path(self, dag_id: str) -> Path:
        return self.data_dir / f"dag_{dag_id}.json"
    
    def _task_to_dict(self, task: Task) -> Dict[str, Any]:
        """Serialize task to dictionary."""
        return {
            "id": task.id,
            "name": task.name,
            "description": task.description,
            "agent_type": task.agent_type,
            "prompt": task.prompt,
            "tools": task.tools,
            "status": task.status.name,
            "result": {
                "success": task.result.success,
                "output": task.result.output,
                "error": task.result.error,
                "metadata": task.result.metadata,
                "timestamp": task.result.timestamp.isoformat(),
            } if task.result else None,
            "dependencies": list(task.dependencies),
            "created_at": task.created_at.isoformat(),
            "started_at": task.started_at.isoformat() if task.started_at else None,
            "completed_at": task.completed_at.isoformat() if task.completed_at else None,
            "input_keys": task.input_keys,
            "output_keys": task.output_keys,
        }
    
    def _task_from_dict(self, data: Dict[str, Any]) -> Task:
        """Deserialize task from dictionary."""
        from .models import TaskResult
        
        task = Task(
            id=data["id"],
            name=data["name"],
            description=data["description"],
            agent_type=data["agent_type"],
            prompt=data["prompt"],
            tools=data["tools"],
            status=TaskStatus[data["status"]],
            dependencies=set(data["dependencies"]),
            input_keys=data["input_keys"],
            output_keys=data["output_keys"],
        )
        
        # Parse timestamps
        task.created_at = datetime.fromisoformat(data["created_at"])
        if data["started_at"]:
            task.started_at = datetime.fromisoformat(data["started_at"])
        if data["completed_at"]:
            task.completed_at = datetime.fromisoformat(data["completed_at"])
        
        # Parse result
        if data["result"]:
            task.result = TaskResult(
                success=data["result"]["success"],
                output=data["result"]["output"],
                error=data["result"]["error"],
                metadata=data["result"]["metadata"],
            )
        
        return task
    
    async def save_task(self, task: Task) -> bool:
        """Save task to memory (file persistence happens at DAG level)."""
        return await self._memory.save_task(task)
    
    async def load_task(self, task_id: str) -> Optional[Task]:
        """Load task from memory."""
        return await self._memory.load_task(task_id)
    
    async def save_dag(self, dag: TaskDAG) -> bool:
        """Persist DAG to JSON file."""
        if dag.root_task_id is None:
            raise ValueError("DAG must have a root_task_id")
        
        data = {
            "root_task_id": dag.root_task_id,
            "tasks": {tid: self._task_to_dict(t) for tid, t in dag.tasks.items()},
            "saved_at": datetime.utcnow().isoformat(),
        }
        
        path = self._dag_path(dag.root_task_id)
        try:
            path.write_text(json.dumps(data, indent=2))
            await self._memory.save_dag(dag)
            return True
        except Exception as e:
            logger.error(f"Failed to save DAG {dag.root_task_id}: {e}")
            return False
    
    async def load_dag(self, dag_id: str) -> Optional[TaskDAG]:
        """Load DAG from JSON file."""
        # Check memory first
        dag = await self._memory.load_dag(dag_id)
        if dag:
            return dag
        
        # Load from file
        path = self._dag_path(dag_id)
        if not path.exists():
            return None
        
        try:
            data = json.loads(path.read_text())
            dag = TaskDAG()
            dag.root_task_id = data["root_task_id"]
            
            for tid, tdata in data["tasks"].items():
                task = self._task_from_dict(tdata)
                dag.tasks[tid] = task
            
            await self._memory.save_dag(dag)
            return dag
        except Exception as e:
            logger.error(f"Failed to load DAG {dag_id}: {e}")
            return None
    
    async def list_active_dags(self) -> List[str]:
        """List active DAGs from files."""
        active = []
        for path in self.data_dir.glob("dag_*.json"):
            dag_id = path.stem[4:]  # Remove "dag_" prefix
            dag = await self.load_dag(dag_id)
            if dag and not dag.is_complete:
                active.append(dag_id)
        return active
    
    async def delete_dag(self, dag_id: str) -> bool:
        """Delete DAG file and memory."""
        path = self._dag_path(dag_id)
        if path.exists():
            path.unlink()
        return await self._memory.delete_dag(dag_id)
    
    async def checkpoint(self, dag: TaskDAG) -> bool:
        """Atomic checkpoint to file."""
        return await self.save_dag(dag)


def create_state_store(backend: str = "memory", **kwargs) -> StateStore:
    """
    Factory function to create state store backends.
    
    Args:
        backend: One of "memory", "file", "redis", "postgres"
        **kwargs: Backend-specific configuration
    
    Returns:
        Configured StateStore instance
    
    Raises:
        ValueError: If backend is not supported
    """
    backend = backend.lower()
    
    if backend == "memory":
        return MemoryStateStore()
    elif backend == "file":
        data_dir = kwargs.get("data_dir", Path(".orchestrator_data"))
        return FileStateStore(Path(data_dir))
    elif backend == "redis":
        raise NotImplementedError(
            "Redis backend is planned for Phase 2. "
            "Use 'memory' or 'file' for Phase 1 MVP."
        )
    elif backend == "postgres":
        raise NotImplementedError(
            "PostgreSQL backend is planned for Phase 2. "
            "Use 'memory' or 'file' for Phase 1 MVP."
        )
    else:
        raise ValueError(f"Unknown state store backend: {backend}")
