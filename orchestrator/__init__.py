"""
orchestrator — Autonomous AI Agent Orchestrator (Phase 1 MVP)

A system for decomposing complex user goals into smaller tasks and
delegating them to a swarm of specialized AI agents, managing their
state, and synthesizing the final output.

Core Components:
    Orchestrator      — High-reasoning model managing the state machine
    TaskDAG          — DAG-based task decomposition and execution
    Blackboard       — Shared memory space for agent communication
    StateStore       — Persistence abstraction (Redis/PostgreSQL)
    ToolGateway      — Standardized interface for shell/web/API calls
    AgentRegistry    — System to define and load specialized agents
    VerificationLoop — Automated output checking against requirements
    HITLController   — Human-in-the-loop approval system

Phase 1 (MVP): Simple linear delegation
Phase 2 (Future): Parallel task execution
Phase 3 (Future): Auto-fix loop
Phase 4 (Future): Visualization dashboard

ECC Standards:
    - Explicit is better than implicit
    - Composition over inheritance
    - Fail fast with clear error messages
    - Async-first for I/O bound operations
"""

from .models import Task, TaskStatus, TaskResult, TaskDAG
from .blackboard import Blackboard, BlackboardEntry
from .state_store import StateStore, MemoryStateStore
from .tool_gateway import ToolGateway, ToolResult, ToolCategory
from .agent_registry import AgentRegistry, AgentSpec
from .verification import VerificationLoop, VerificationResult
from .hitl import HITLController, HITLRequest, HITLResponse
from .orchestrator import Orchestrator, OrchestratorConfig, ExecutionContext

__all__ = [
    # Models
    "Task",
    "TaskStatus",
    "TaskResult",
    "TaskDAG",
    # Blackboard
    "Blackboard",
    "BlackboardEntry",
    # State Store
    "StateStore",
    "MemoryStateStore",
    # Tool Gateway
    "ToolGateway",
    "ToolResult",
    "ToolCategory",
    # Agent Registry
    "AgentRegistry",
    "AgentSpec",
    # Verification
    "VerificationLoop",
    "VerificationResult",
    # HITL
    "HITLController",
    "HITLRequest",
    "HITLResponse",
    # Orchestrator
    "Orchestrator",
    "OrchestratorConfig",
    "ExecutionContext",
]

__version__ = "0.1.0-phase1"
