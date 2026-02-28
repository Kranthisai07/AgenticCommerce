"""
observability/events.py — Structured event schema for all kernel operations.

Every significant action in AgentOS emits a KernelEvent. These are:
1. Logged via structlog (console/file)
2. Written to the SQLite metrics table
3. The source of truth for all benchmark data

If you can't measure it, you can't put it in the paper.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal


class EventType(str, Enum):
    # Kernel lifecycle
    KERNEL_START        = "kernel_start"
    KERNEL_STOP         = "kernel_stop"

    # Agent lifecycle
    AGENT_SPAWN         = "agent_spawn"
    AGENT_START         = "agent_start"
    AGENT_TERMINATE     = "agent_terminate"
    AGENT_FAIL          = "agent_fail"
    AGENT_MESSAGE_SENT  = "agent_message_sent"
    AGENT_MESSAGE_RECV  = "agent_message_recv"
    AGENT_MESSAGE_TIMEOUT = "agent_message_timeout"

    # Tool calls — the most important events for benchmarking
    TOOL_CALL_START     = "tool_call_start"
    TOOL_CALL_COMPLETE  = "tool_call_complete"
    TOOL_CALL_ERROR     = "tool_call_error"

    # Firewall
    FIREWALL_APPROVE    = "firewall_approve"
    FIREWALL_BLOCK      = "firewall_block"
    FIREWALL_PENDING    = "firewall_pending"

    # Memory
    MEMORY_L1_READ      = "memory_l1_read"
    MEMORY_L1_WRITE     = "memory_l1_write"
    MEMORY_L1_MISS      = "memory_l1_miss"
    MEMORY_L1_EVICT     = "memory_l1_evict"
    MEMORY_L2_READ      = "memory_l2_read"
    MEMORY_L2_WRITE     = "memory_l2_write"
    MEMORY_L3_READ      = "memory_l3_read"
    MEMORY_L3_WRITE     = "memory_l3_write"
    MEMORY_PROMOTE      = "memory_promote"   # L1→L2 or L2→L3 promotion

    # LLM
    LLM_CALL_START      = "llm_call_start"
    LLM_CALL_COMPLETE   = "llm_call_complete"
    LLM_CALL_ERROR      = "llm_call_error"

    # Task lifecycle
    TASK_CREATE         = "task_create"
    TASK_COMPLETE       = "task_complete"
    TASK_FAIL           = "task_fail"


@dataclass
class KernelEvent:
    """
    Immutable record of a single kernel operation.
    Created by emitting functions throughout the codebase.
    """
    event_type:  EventType
    task_id:     str                = ""
    agent_id:    str                = ""
    event_id:    str                = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp:   float              = field(default_factory=time.time)
    duration_ms: float              = 0.0
    success:     bool               = True
    error:       str | None         = None
    metadata:    dict[str, Any]     = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id":    self.event_id,
            "event_type":  self.event_type.value,
            "task_id":     self.task_id,
            "agent_id":    self.agent_id,
            "timestamp":   self.timestamp,
            "duration_ms": self.duration_ms,
            "success":     self.success,
            "error":       self.error,
            **self.metadata,
        }
