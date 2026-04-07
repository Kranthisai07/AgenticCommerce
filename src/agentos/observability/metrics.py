"""
observability/metrics.py — Metrics collection and storage.

Writes KernelEvents to SQLite for querying in experiments.
Also configures structlog for human-readable console output.
"""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

import aiosqlite
import structlog

from agentos.observability.events import EventType, KernelEvent

logger = structlog.get_logger(__name__)


def configure_logging(log_level: str = "INFO") -> None:
    """Configure structlog for the entire application. Call once at startup."""
    import logging
    import sys

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, log_level, logging.INFO)
        ),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(sys.stdout),
    )


class MetricsCollector:
    """
    Async metrics collector. Buffers events and flushes to SQLite in batches.

    Usage:
        async with MetricsCollector(db_path) as mc:
            await mc.emit(KernelEvent(...))
    """

    CREATE_TABLE_SQL = """
    CREATE TABLE IF NOT EXISTS kernel_events (
        event_id    TEXT PRIMARY KEY,
        event_type  TEXT NOT NULL,
        task_id     TEXT NOT NULL DEFAULT '',
        agent_id    TEXT NOT NULL DEFAULT '',
        timestamp   REAL NOT NULL,
        duration_ms REAL NOT NULL DEFAULT 0,
        success     INTEGER NOT NULL DEFAULT 1,
        error       TEXT,
        metadata    TEXT  -- JSON blob
    );
    CREATE INDEX IF NOT EXISTS idx_events_task ON kernel_events(task_id);
    CREATE INDEX IF NOT EXISTS idx_events_type ON kernel_events(event_type);
    CREATE INDEX IF NOT EXISTS idx_events_ts   ON kernel_events(timestamp);
    """

    def __init__(self, db_path: Path, flush_interval_s: float = 5.0) -> None:
        self._db_path = db_path
        self._flush_interval = flush_interval_s
        self._buffer: list[KernelEvent] = []
        self._db: aiosqlite.Connection | None = None
        self._flush_task: asyncio.Task | None = None

    async def start(self) -> None:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(str(self._db_path))
        await self._db.executescript(self.CREATE_TABLE_SQL)
        await self._db.commit()
        self._flush_task = asyncio.create_task(self._flush_loop())
        logger.info("metrics_collector_started", db=str(self._db_path))

    async def stop(self) -> None:
        if self._flush_task:
            self._flush_task.cancel()
        await self._flush_to_db()  # final flush
        if self._db:
            await self._db.close()
        logger.info("metrics_collector_stopped")

    async def emit(self, event: KernelEvent) -> None:
        """Buffer an event. Non-blocking."""
        self._buffer.append(event)
        # Also emit to structlog for real-time visibility
        log_fn = logger.info if event.success else logger.warning
        log_fn(
            event.event_type.value,
            task_id=event.task_id,
            agent_id=event.agent_id,
            duration_ms=round(event.duration_ms, 2),
            error=event.error,
            **{k: v for k, v in event.metadata.items() if k not in ("args",)},  # skip large args
        )

    async def _flush_loop(self) -> None:
        while True:
            await asyncio.sleep(self._flush_interval)
            await self._flush_to_db()

    async def _flush_to_db(self) -> None:
        if not self._buffer or not self._db:
            return
        events, self._buffer = self._buffer, []
        rows = [
            (
                e.event_id, e.event_type.value, e.task_id, e.agent_id,
                e.timestamp, e.duration_ms, int(e.success), e.error,
                json.dumps(e.metadata),
            )
            for e in events
        ]
        await self._db.executemany(
            "INSERT OR IGNORE INTO kernel_events VALUES (?,?,?,?,?,?,?,?,?)", rows
        )
        await self._db.commit()

    # ── Query helpers for benchmarks ─────────────────────────────────────────

    async def task_summary(self, task_id: str) -> dict:
        """Return benchmark-ready summary for a task."""
        await self._flush_to_db()  # ensure buffered events are written before querying
        assert self._db
        async with self._db.execute(
            """
            SELECT
                COUNT(*) FILTER (WHERE event_type='tool_call_complete') AS tool_calls,
                AVG(duration_ms) FILTER (WHERE event_type='tool_call_complete') AS avg_tool_ms,
                COUNT(*) FILTER (WHERE event_type='firewall_block') AS blocked_calls,
                COUNT(*) FILTER (WHERE event_type='memory_l1_miss') AS l1_misses,
                COUNT(*) FILTER (WHERE event_type='memory_l2_read') AS l2_reads,
                COUNT(*) FILTER (WHERE event_type='llm_call_complete') AS llm_calls,
                SUM(CAST(json_extract(metadata,'$.tokens_used') AS INTEGER))
                    FILTER (WHERE event_type='llm_call_complete') AS total_tokens
            FROM kernel_events WHERE task_id = ?
            """,
            (task_id,),
        ) as cursor:
            row = await cursor.fetchone()
            cols = [d[0] for d in cursor.description]
            return dict(zip(cols, row)) if row else {}

    @asynccontextmanager
    async def measure(
        self,
        event_type: EventType,
        task_id: str = "",
        agent_id: str = "",
        **metadata,
    ) -> AsyncIterator[dict]:
        """Context manager that auto-records duration."""
        start = time.perf_counter()
        ctx: dict = {}
        try:
            yield ctx
            duration = (time.perf_counter() - start) * 1000
            await self.emit(KernelEvent(
                event_type=event_type, task_id=task_id, agent_id=agent_id,
                duration_ms=duration, success=True,
                metadata={**metadata, **ctx},
            ))
        except Exception as exc:
            duration = (time.perf_counter() - start) * 1000
            await self.emit(KernelEvent(
                event_type=event_type, task_id=task_id, agent_id=agent_id,
                duration_ms=duration, success=False, error=str(exc),
                metadata={**metadata, **ctx},
            ))
            raise
