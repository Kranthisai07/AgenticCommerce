"""
models/agent.py — Core agent data models.

These are the ground-truth data structures for everything the kernel tracks.
All other components import from here. Never define agent-related types elsewhere.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class AgentType(str, Enum):
    PLANNING   = "planning"
    RETRIEVAL  = "retrieval"
    REASONING  = "reasoning"
    EXECUTION  = "execution"
    SAFETY     = "safety"


class AgentStatus(str, Enum):
    IDLE        = "idle"
    RUNNING     = "running"
    SUSPENDED   = "suspended"
    WAITING     = "waiting"     # waiting for message or tool result
    TERMINATED  = "terminated"
    FAILED      = "failed"


@dataclass
class AgentMetrics:
    """Per-agent counters updated in real time by the kernel."""
    tool_calls_total:     int   = 0
    tool_calls_blocked:   int   = 0
    messages_sent:        int   = 0
    messages_received:    int   = 0
    l1_reads:             int   = 0
    l1_writes:            int   = 0
    l2_reads:             int   = 0
    llm_calls:            int   = 0
    llm_tokens_used:      int   = 0
    total_runtime_ms:     float = 0.0


@dataclass
class AgentRecord:
    """
    The kernel's process table entry for a single agent instance.
    Analogous to a PCB (Process Control Block) in a real OS.
    """
    agent_id:    str
    agent_type:  AgentType
    task_id:     str
    status:      AgentStatus            = AgentStatus.IDLE
    created_at:  float                  = field(default_factory=time.time)
    started_at:  float | None           = None
    ended_at:    float | None           = None

    # Inter-agent communication
    inbox:       asyncio.Queue[Any]     = field(default_factory=asyncio.Queue)

    # L1 memory — owned exclusively by this agent
    context_l1:  dict[str, Any]         = field(default_factory=dict)

    # Audit trail — every tool call this agent made
    tool_calls:  list[Any]              = field(default_factory=list)  # list[ToolCallRecord]

    # Live metrics
    metrics:     AgentMetrics           = field(default_factory=AgentMetrics)

    # Priority for the scheduler (lower = higher priority)
    priority:    int                    = 2

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id":    self.agent_id,
            "agent_type":  self.agent_type.value,
            "task_id":     self.task_id,
            "status":      self.status.value,
            "created_at":  self.created_at,
            "started_at":  self.started_at,
            "ended_at":    self.ended_at,
            "priority":    self.priority,
            "metrics":     {
                "tool_calls_total":   self.metrics.tool_calls_total,
                "tool_calls_blocked": self.metrics.tool_calls_blocked,
                "llm_tokens_used":    self.metrics.llm_tokens_used,
                "total_runtime_ms":   self.metrics.total_runtime_ms,
            },
        }
