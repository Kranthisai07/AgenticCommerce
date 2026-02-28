"""
models/memory.py — Memory tier data models.

Defines the schemas for each memory tier and the MemoryContext
returned to agents when they request context from the kernel.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class MemoryTier(str, Enum):
    L1 = "l1"   # In-process buffer
    L2 = "l2"   # ChromaDB vector store
    L3 = "l3"   # SQLite structured state
    L4 = "l4"   # JSONL cold archive


@dataclass
class L1Entry:
    """A single entry in an agent's L1 buffer."""
    key:        str
    value:      Any
    written_at: float               = field(default_factory=time.time)
    ttl_seconds: int                = 3600          # 1 hour default
    hits:       int                 = 0             # read count

    def is_expired(self) -> bool:
        return time.time() - self.written_at > self.ttl_seconds

    def touch(self) -> None:
        """Mark as accessed (for LRU tracking)."""
        self.hits += 1


@dataclass
class L2Entry:
    """A semantic memory entry stored in ChromaDB."""
    entry_id:   str                 = field(default_factory=lambda: str(uuid.uuid4()))
    text:       str                 = ""
    task_id:    str                 = ""
    agent_id:   str                 = ""
    agent_type: str                 = ""
    event_type: str                 = ""            # what kind of memory: "experience", "finding", etc.
    metadata:   dict[str, Any]      = field(default_factory=dict)
    created_at: float               = field(default_factory=time.time)
    # embedding is stored in ChromaDB, not here


@dataclass
class L3Record:
    """A structured workflow record in SQLite."""
    record_id:  str                 = field(default_factory=lambda: str(uuid.uuid4()))
    task_id:    str                 = ""
    agent_id:   str                 = ""
    record_type: str                = ""            # "task_state", "agent_state", "finding"
    key:        str                 = ""
    value:      Any                 = None          # stored as JSON
    updated_at: float               = field(default_factory=time.time)


@dataclass
class MemoryContext:
    """
    What the ContextRouter returns to an agent when it requests context.
    Combines results from whichever tiers were consulted.
    """
    query:          str
    agent_id:       str
    task_id:        str
    l1_results:     dict[str, Any]          = field(default_factory=dict)
    l2_results:     list[dict[str, Any]]    = field(default_factory=list)   # semantic matches
    l3_results:     list[dict[str, Any]]    = field(default_factory=list)   # structured lookups
    tiers_consulted: list[MemoryTier]       = field(default_factory=list)
    l1_hit:         bool                    = False
    l2_hit:         bool                    = False
    retrieved_at:   float                   = field(default_factory=time.time)

    @property
    def has_results(self) -> bool:
        return bool(self.l1_results or self.l2_results or self.l3_results)

    def to_prompt_context(self) -> str:
        """Serialize memory context into a string for inclusion in LLM prompts."""
        parts = []
        if self.l1_results:
            parts.append("=== Current Working Memory (L1) ===")
            for k, v in self.l1_results.items():
                parts.append(f"{k}: {v}")
        if self.l2_results:
            parts.append("\n=== Relevant Past Experiences (L2) ===")
            for r in self.l2_results[:5]:  # cap at 5 for token budget
                parts.append(f"- {r.get('text', '')}")
        if self.l3_results:
            parts.append("\n=== Structured State (L3) ===")
            for r in self.l3_results[:3]:
                parts.append(f"- [{r.get('record_type','')}] {r.get('key','')}: {r.get('value','')}")
        return "\n".join(parts) if parts else "No prior context available."
