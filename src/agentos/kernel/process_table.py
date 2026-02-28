"""
kernel/process_table.py — The kernel's process registry.

Analogous to the process table in a real OS kernel.
Single source of truth for every agent instance in the system.
Thread-safe via asyncio (single event loop).
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import structlog

from agentos.models.agent import AgentRecord, AgentStatus, AgentType

logger = structlog.get_logger(__name__)


# Priority mapping: lower number = runs first
AGENT_PRIORITY: dict[AgentType, int] = {
    AgentType.SAFETY:    0,   # Safety always highest priority
    AgentType.PLANNING:  1,
    AgentType.RETRIEVAL: 2,
    AgentType.REASONING: 2,
    AgentType.EXECUTION: 3,
}


class ProcessTable:
    """
    In-memory registry of all agent instances.
    All operations are synchronous (no I/O) — this must be fast.
    """

    def __init__(self) -> None:
        self._table: dict[str, AgentRecord] = {}

    def create(
        self,
        agent_type: AgentType,
        task_id: str,
        agent_id: str | None = None,
    ) -> AgentRecord:
        """Register a new agent. Returns the AgentRecord."""
        aid = agent_id or f"{agent_type.value}-{str(uuid.uuid4())[:8]}"
        if aid in self._table:
            raise ValueError(f"Agent {aid} already exists in process table")

        record = AgentRecord(
            agent_id=aid,
            agent_type=agent_type,
            task_id=task_id,
            status=AgentStatus.IDLE,
            priority=AGENT_PRIORITY.get(agent_type, 2),
        )
        self._table[aid] = record
        logger.debug("process_created", agent_id=aid, agent_type=agent_type.value, task_id=task_id)
        return record

    def get(self, agent_id: str) -> AgentRecord | None:
        return self._table.get(agent_id)

    def get_or_raise(self, agent_id: str) -> AgentRecord:
        record = self._table.get(agent_id)
        if record is None:
            raise KeyError(f"Agent {agent_id} not found in process table")
        return record

    def update_status(self, agent_id: str, status: AgentStatus) -> None:
        record = self.get_or_raise(agent_id)
        old = record.status
        record.status = status
        logger.debug("process_status_change", agent_id=agent_id, old=old.value, new=status.value)

    def terminate(self, agent_id: str) -> None:
        import time
        record = self.get_or_raise(agent_id)
        record.status = AgentStatus.TERMINATED
        record.ended_at = time.time()

    def remove(self, agent_id: str) -> AgentRecord | None:
        return self._table.pop(agent_id, None)

    def get_by_task(self, task_id: str) -> list[AgentRecord]:
        return [r for r in self._table.values() if r.task_id == task_id]

    def get_runnable(self) -> list[AgentRecord]:
        """Return agents that are IDLE or RUNNING, sorted by priority."""
        runnable = [
            r for r in self._table.values()
            if r.status in (AgentStatus.IDLE, AgentStatus.RUNNING)
        ]
        return sorted(runnable, key=lambda r: r.priority)

    def list_all(self) -> list[dict[str, Any]]:
        return [r.to_dict() for r in self._table.values()]

    @property
    def total_count(self) -> int:
        return len(self._table)

    @property
    def running_count(self) -> int:
        return sum(1 for r in self._table.values() if r.status == AgentStatus.RUNNING)
