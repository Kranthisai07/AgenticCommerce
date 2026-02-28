"""
memory/l1_buffer.py — In-process LRU buffer (L1 memory tier).

Each agent owns its own L1Buffer. The kernel passes entries in/out via
context_router. This is the fastest memory tier — pure Python dict, no I/O.

Design decisions:
- LRU eviction (not LFU) — recency matters more for agent context
- TTL-based expiry — stale context is worse than no context
- Max 50 entries by default — keeps prompts lean
"""

from __future__ import annotations

import time
from collections import OrderedDict
from typing import Any

from agentos.models.memory import L1Entry


class L1Buffer:
    """
    Thread-safe (GIL is enough for CPython) LRU buffer for a single agent.
    Uses OrderedDict for O(1) LRU operations.
    """

    def __init__(self, max_entries: int = 50, default_ttl_s: int = 3600) -> None:
        self._store: OrderedDict[str, L1Entry] = OrderedDict()
        self._max_entries = max_entries
        self._default_ttl = default_ttl_s
        self._eviction_count = 0

    def write(self, key: str, value: Any, ttl_seconds: int | None = None) -> L1Entry:
        """Write or overwrite a key. Moves to end (most recently used)."""
        ttl = ttl_seconds if ttl_seconds is not None else self._default_ttl
        entry = L1Entry(key=key, value=value, ttl_seconds=ttl)

        if key in self._store:
            del self._store[key]
        self._store[key] = entry

        # Evict oldest if over capacity
        while len(self._store) > self._max_entries:
            oldest_key, _ = self._store.popitem(last=False)
            self._eviction_count += 1

        return entry

    def read(self, key: str) -> L1Entry | None:
        """Read a key. Returns None on miss or expiry. Promotes to MRU on hit."""
        if key not in self._store:
            return None

        entry = self._store[key]

        if entry.is_expired():
            del self._store[key]
            return None

        # Promote to most-recently-used
        self._store.move_to_end(key)
        entry.touch()
        return entry

    def read_all(self) -> dict[str, Any]:
        """Return all non-expired entries as a plain dict (for LLM context injection)."""
        result = {}
        expired_keys = []
        for key, entry in self._store.items():
            if entry.is_expired():
                expired_keys.append(key)
            else:
                result[key] = entry.value
        for k in expired_keys:
            del self._store[k]
        return result

    def delete(self, key: str) -> bool:
        if key in self._store:
            del self._store[key]
            return True
        return False

    def clear(self) -> list[L1Entry]:
        """Clear all entries and return them (for L2 promotion pipeline)."""
        entries = list(self._store.values())
        self._store.clear()
        return entries

    def purge_expired(self) -> int:
        """Remove all expired entries. Returns count removed."""
        expired = [k for k, v in self._store.items() if v.is_expired()]
        for k in expired:
            del self._store[k]
        return len(expired)

    @property
    def size(self) -> int:
        return len(self._store)

    @property
    def eviction_count(self) -> int:
        return self._eviction_count

    def stats(self) -> dict:
        return {
            "size": self.size,
            "max_entries": self._max_entries,
            "evictions": self._eviction_count,
            "expired_on_read": 0,  # tracked separately via events
        }
