"""
models/tool.py — Tool call, result, and firewall decision models.

Every tool interaction in AgentOS is represented by these types.
The audit trail in L3 stores ToolCallRecord for every call made.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class FirewallVerdict(str, Enum):
    APPROVE  = "approve"
    BLOCK    = "block"
    PENDING  = "pending"   # needs Safety agent review


class RiskLevel(str, Enum):
    LOW      = "low"       # 0–30
    MEDIUM   = "medium"    # 31–60
    HIGH     = "high"      # 61–85
    CRITICAL = "critical"  # 86–100


def score_to_risk_level(score: int) -> RiskLevel:
    if score <= 30:
        return RiskLevel.LOW
    elif score <= 60:
        return RiskLevel.MEDIUM
    elif score <= 85:
        return RiskLevel.HIGH
    else:
        return RiskLevel.CRITICAL


@dataclass
class FirewallDecision:
    """Result of the firewall policy check."""
    verdict:     FirewallVerdict
    risk_score:  int
    risk_level:  RiskLevel
    reason:      str
    policy_rule: str | None = None   # which policy rule triggered this

    @property
    def is_approved(self) -> bool:
        return self.verdict == FirewallVerdict.APPROVE

    @property
    def needs_safety_review(self) -> bool:
        return self.verdict == FirewallVerdict.PENDING


@dataclass
class ToolResult:
    """Returned by MCP tool drivers to the kernel."""
    success:     bool
    data:        Any                = None
    error:       str | None         = None
    tool_name:   str                = ""
    duration_ms: float              = 0.0
    metadata:    dict[str, Any]     = field(default_factory=dict)

    @classmethod
    def ok(cls, data: Any, tool_name: str = "", duration_ms: float = 0.0) -> "ToolResult":
        return cls(success=True, data=data, tool_name=tool_name, duration_ms=duration_ms)

    @classmethod
    def from_error(cls, msg: str, tool_name: str = "") -> "ToolResult":
        return cls(success=False, error=msg, tool_name=tool_name)


@dataclass
class ToolCallRecord:
    """
    Immutable audit record of every tool call. Written to L3 (SQLite tool_audit table).
    Never modified after creation — this is the system's audit trail.
    """
    call_id:         str                = field(default_factory=lambda: str(uuid.uuid4()))
    task_id:         str                = ""
    agent_id:        str                = ""
    agent_type:      str                = ""
    tool_name:       str                = ""
    tool_server:     str                = ""
    args:            dict[str, Any]     = field(default_factory=dict)
    firewall_score:  int                = 0
    firewall_verdict: str               = ""
    result_success:  bool               = False
    result_error:    str | None         = None
    duration_ms:     float              = 0.0
    timestamp:       float              = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id":          self.call_id,
            "task_id":          self.task_id,
            "agent_id":         self.agent_id,
            "agent_type":       self.agent_type,
            "tool_name":        self.tool_name,
            "tool_server":      self.tool_server,
            "firewall_score":   self.firewall_score,
            "firewall_verdict": self.firewall_verdict,
            "result_success":   self.result_success,
            "result_error":     self.result_error,
            "duration_ms":      self.duration_ms,
            "timestamp":        self.timestamp,
        }
