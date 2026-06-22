"""
blackboard.py — Shared memory space for agent communication.

A blackboard pattern implementation where agents can read/write context
to share intermediate results and coordinate work.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Set
from threading import Lock


@dataclass
class BlackboardEntry:
    """A single entry in the blackboard."""
    key: str
    value: Any
    agent_id: Optional[str] = None  # Which agent wrote this
    timestamp: datetime = field(default_factory=datetime.utcnow)
    ttl_seconds: Optional[int] = None  # Time-to-live for ephemeral data
    
    @property
    def is_expired(self) -> bool:
        """Check if this entry has expired (if TTL was set)."""
        if self.ttl_seconds is None:
            return False
        age = (datetime.utcnow() - self.timestamp).total_seconds()
        return age > self.ttl_seconds


class Blackboard:
    """
    Shared memory space for agent communication.
    
    Implements the blackboard pattern where multiple agents can
    read and write shared context to coordinate their work.
    """
    
    def __init__(self, namespace: str = "default"):
        self.namespace = namespace
        self._entries: Dict[str, BlackboardEntry] = {}
        self._lock = Lock()
        self._subscribers: List[callable] = []
    
    def write(
        self,
        key: str,
        value: Any,
        agent_id: Optional[str] = None,
        ttl_seconds: Optional[int] = None,
    ) -> BlackboardEntry:
        """
        Write a value to the blackboard.
        
        Args:
            key: Unique identifier for this entry
            value: Any JSON-serializable value
            agent_id: Optional ID of the agent writing this
            ttl_seconds: Optional TTL for ephemeral data
        
        Returns:
            The created BlackboardEntry
        """
        entry = BlackboardEntry(
            key=key,
            value=value,
            agent_id=agent_id,
            ttl_seconds=ttl_seconds,
        )
        with self._lock:
            self._entries[key] = entry
        self._notify_subscribers("write", key, entry)
        return entry
    
    def read(self, key: str, default: Any = None) -> Any:
        """
        Read a value from the blackboard.
        
        Args:
            key: The key to look up
            default: Default value if key not found
        
        Returns:
            The stored value or default
        """
        with self._lock:
            entry = self._entries.get(key)
            if entry is None or entry.is_expired:
                return default
            return entry.value
    
    def read_entry(self, key: str) -> Optional[BlackboardEntry]:
        """Read the full entry including metadata."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None or entry.is_expired:
                return None
            return entry
    
    def delete(self, key: str) -> bool:
        """Delete an entry from the blackboard."""
        with self._lock:
            if key in self._entries:
                del self._entries[key]
                self._notify_subscribers("delete", key, None)
                return True
            return False
    
    def keys(self, prefix: Optional[str] = None) -> List[str]:
        """
        Get all keys, optionally filtered by prefix.
        
        Expired entries are automatically cleaned up.
        """
        with self._lock:
            # Clean expired entries
            expired = [k for k, e in self._entries.items() if e.is_expired]
            for k in expired:
                del self._entries[k]
            
            keys = list(self._entries.keys())
            if prefix:
                keys = [k for k in keys if k.startswith(prefix)]
            return keys
    
    def get_all(self, prefix: Optional[str] = None) -> Dict[str, Any]:
        """Get all non-expired values as a dictionary."""
        with self._lock:
            result = {}
            for key, entry in list(self._entries.items()):
                if entry.is_expired:
                    del self._entries[key]
                    continue
                if prefix is None or key.startswith(prefix):
                    result[key] = entry.value
            return result
    
    def clear(self) -> None:
        """Clear all entries from the blackboard."""
        with self._lock:
            self._entries.clear()
        self._notify_subscribers("clear", None, None)
    
    def subscribe(self, callback: callable) -> None:
        """Subscribe to blackboard changes."""
        self._subscribers.append(callback)
    
    def unsubscribe(self, callback: callable) -> None:
        """Unsubscribe from blackboard changes."""
        if callback in self._subscribers:
            self._subscribers.remove(callback)
    
    def _notify_subscribers(self, event: str, key: Optional[str], entry: Optional[BlackboardEntry]) -> None:
        """Notify all subscribers of a change."""
        for callback in self._subscribers:
            try:
                callback(event, key, entry)
            except Exception:
                pass  # Don't let subscriber errors break the blackboard
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize blackboard to dictionary."""
        return {
            "namespace": self.namespace,
            "entries": {
                k: {
                    "key": e.key,
                    "value": e.value,
                    "agent_id": e.agent_id,
                    "timestamp": e.timestamp.isoformat(),
                }
                for k, e in self._entries.items()
                if not e.is_expired
            },
        }
    
    def __len__(self) -> int:
        """Return the number of non-expired entries."""
        with self._lock:
            return sum(1 for e in self._entries.values() if not e.is_expired)
    
    def __contains__(self, key: str) -> bool:
        """Check if a key exists and is not expired."""
        with self._lock:
            entry = self._entries.get(key)
            return entry is not None and not entry.is_expired
