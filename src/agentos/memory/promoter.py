"""
memory/promoter.py — Background memory promotion job.

MemoryPromoter runs as an asyncio task and periodically archives aged tool
audit records from L3 (SQLite) to L4 (cold JSONL).

Promotion criteria: records older than archive_after_days.
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING

import structlog

if TYPE_CHECKING:
    from agentos.memory.l3_structured import L3StructuredStore
    from agentos.memory.l4_cold import L4ColdStore

logger = structlog.get_logger(__name__)


class MemoryPromoter:
    """
    Periodic background job: L3 → L4 archival of old tool audit records.

    Usage:
        promoter = MemoryPromoter(l3, l4, interval_s=300, archive_after_days=90)
        await promoter.start()
        # ... kernel running ...
        await promoter.stop()
    """

    def __init__(
        self,
        l3: "L3StructuredStore",
        l4: "L4ColdStore",
        interval_s: int = 300,
        archive_after_days: int = 90,
    ) -> None:
        self._l3 = l3
        self._l4 = l4
        self._interval_s = interval_s
        self._archive_after_days = archive_after_days
        self._task: asyncio.Task | None = None
        self._running = False

    async def start(self) -> None:
        """Start the background promotion loop."""
        self._running = True
        self._task = asyncio.create_task(self._loop())
        logger.info("memory_promoter_started", interval_s=self._interval_s)

    async def stop(self) -> None:
        """Stop the background promotion loop gracefully."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("memory_promoter_stopped")

    async def promote_once(self) -> int:
        """Run one promotion pass immediately. Returns number of records archived."""
        return await self._promote()

    # ── Internal ──────────────────────────────────────────────────────────────

    async def _loop(self) -> None:
        while self._running:
            try:
                await self._promote()
            except Exception as exc:
                logger.error("memory_promoter_error", error=str(exc))
            await asyncio.sleep(self._interval_s)

    async def _promote(self) -> int:
        cutoff = time.time() - self._archive_after_days * 86_400
        rows = await self._l3.query(
            "SELECT * FROM tool_audit WHERE timestamp < ?",
            (cutoff,),
        )
        if rows:
            self._l4.archive(rows)
            logger.info("memory_promoted_to_l4", count=len(rows))
        return len(rows)
