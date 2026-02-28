"""
models/message.py — Inter-agent message schema.

Agents communicate ONLY via the kernel message bus using these types.
Direct agent-to-agent calls are forbidden — that would bypass the kernel.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class MessageType(str, Enum):
    # Task coordination
    TASK_ASSIGN         = "task_assign"         # Kernel → Agent: here is your sub-task
    TASK_RESULT         = "task_result"         # Agent → Kernel/other: here is my result
    TASK_FAILED         = "task_failed"         # Agent → Kernel: I failed

    # Planning coordination
    PLAN_CREATED        = "plan_created"        # Planning → Kernel: decomposition done
    FETCH_CONTEXT       = "fetch_context"       # Any → Retrieval: get me context for X

    # Safety gate
    APPROVAL_REQUEST    = "approval_request"    # Execution → Safety: approve this action
    APPROVAL_RESPONSE   = "approval_response"   # Safety → Execution: approved/denied

    # System
    SHUTDOWN            = "shutdown"            # Kernel → Agent: terminate cleanly
    HEARTBEAT           = "heartbeat"           # Agent → Kernel: I am alive


@dataclass
class Message:
    """
    The only way agents communicate. The kernel is always the broker.
    No agent holds a reference to another agent — they only know agent_ids.
    """
    msg_type:   MessageType
    from_agent: str                     # agent_id or "kernel"
    to_agent:   str                     # agent_id or "kernel"
    task_id:    str
    payload:    dict[str, Any]          = field(default_factory=dict)
    msg_id:     str                     = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: float                   = field(default_factory=time.time)
    reply_to:   str | None              = None  # msg_id this is a reply to
    ttl_seconds: int                    = 60    # drop if not consumed in time

    def is_expired(self) -> bool:
        return time.time() - self.created_at > self.ttl_seconds

    def reply(self, msg_type: MessageType, payload: dict[str, Any]) -> "Message":
        """Convenience: create a reply to this message."""
        return Message(
            msg_type=msg_type,
            from_agent=self.to_agent,
            to_agent=self.from_agent,
            task_id=self.task_id,
            payload=payload,
            reply_to=self.msg_id,
        )
