"""
memory/l3_structured.py — SQLite structured state store (L3 memory tier).

Three tables:
  tasks       — task lifecycle records
  agent_state — persistent agent state (survives restarts)
  tool_audit  — immutable audit trail of all tool calls

Accessed via the Database MCP Server (not directly by agents).
Uses aiosqlite for async access from the kernel event loop.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import aiosqlite
import structlog

logger = structlog.get_logger(__name__)

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS tasks (
    task_id       TEXT PRIMARY KEY,
    status        TEXT NOT NULL DEFAULT 'running',
    description   TEXT NOT NULL DEFAULT '',
    created_at    REAL NOT NULL,
    updated_at    REAL NOT NULL,
    completed_at  REAL,
    result        TEXT,   -- JSON
    error         TEXT,
    metadata      TEXT    -- JSON
);

CREATE TABLE IF NOT EXISTS agent_state (
    state_id    TEXT PRIMARY KEY,
    task_id     TEXT NOT NULL,
    agent_id    TEXT NOT NULL,
    agent_type  TEXT NOT NULL,
    key         TEXT NOT NULL,
    value       TEXT NOT NULL,  -- JSON
    updated_at  REAL NOT NULL,
    FOREIGN KEY (task_id) REFERENCES tasks(task_id)
);
CREATE INDEX IF NOT EXISTS idx_agent_state_task ON agent_state(task_id);
CREATE INDEX IF NOT EXISTS idx_agent_state_key  ON agent_state(task_id, agent_id, key);

CREATE TABLE IF NOT EXISTS tool_audit (
    call_id          TEXT PRIMARY KEY,
    task_id          TEXT NOT NULL,
    agent_id         TEXT NOT NULL,
    agent_type       TEXT NOT NULL DEFAULT '',
    tool_name        TEXT NOT NULL,
    tool_server      TEXT NOT NULL DEFAULT '',
    args             TEXT NOT NULL,  -- JSON (sanitized — no secrets)
    firewall_score   INTEGER NOT NULL DEFAULT 0,
    firewall_verdict TEXT NOT NULL DEFAULT '',
    result_success   INTEGER NOT NULL DEFAULT 0,
    result_error     TEXT,
    duration_ms      REAL NOT NULL DEFAULT 0,
    timestamp        REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_audit_task ON tool_audit(task_id);
CREATE INDEX IF NOT EXISTS idx_audit_ts   ON tool_audit(timestamp);
"""


class L3StructuredStore:
    """Async SQLite store for structured workflow state and audit data."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db: aiosqlite.Connection | None = None

    async def start(self) -> None:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(str(self._db_path))
        self._db.row_factory = aiosqlite.Row
        await self._db.executescript(SCHEMA_SQL)
        await self._db.commit()
        logger.info("l3_sqlite_started", db=str(self._db_path))

    async def stop(self) -> None:
        if self._db:
            await self._db.close()
        logger.info("l3_sqlite_stopped")

    # ── Tasks ─────────────────────────────────────────────────────────────────

    async def create_task(self, task_id: str, description: str, metadata: dict | None = None) -> None:
        now = time.time()
        assert self._db
        await self._db.execute(
            "INSERT INTO tasks(task_id,status,description,created_at,updated_at,metadata) VALUES(?,?,?,?,?,?)",
            (task_id, "running", description, now, now, json.dumps(metadata or {})),
        )
        await self._db.commit()

    async def complete_task(self, task_id: str, result: Any) -> None:
        now = time.time()
        assert self._db
        await self._db.execute(
            "UPDATE tasks SET status='completed',completed_at=?,updated_at=?,result=? WHERE task_id=?",
            (now, now, json.dumps(result), task_id),
        )
        await self._db.commit()

    async def fail_task(self, task_id: str, error: str) -> None:
        now = time.time()
        assert self._db
        await self._db.execute(
            "UPDATE tasks SET status='failed',completed_at=?,updated_at=?,error=? WHERE task_id=?",
            (now, now, error, task_id),
        )
        await self._db.commit()

    async def get_task(self, task_id: str) -> dict[str, Any] | None:
        assert self._db
        async with self._db.execute("SELECT * FROM tasks WHERE task_id=?", (task_id,)) as cur:
            row = await cur.fetchone()
            return dict(row) if row else None

    # ── Agent state ──────────────────────────────────────────────────────────

    async def write_agent_state(
        self, state_id: str, task_id: str, agent_id: str, agent_type: str, key: str, value: Any
    ) -> None:
        assert self._db
        await self._db.execute(
            """INSERT INTO agent_state(state_id,task_id,agent_id,agent_type,key,value,updated_at)
               VALUES(?,?,?,?,?,?,?)
               ON CONFLICT(state_id) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at""",
            (state_id, task_id, agent_id, agent_type, key, json.dumps(value), time.time()),
        )
        await self._db.commit()

    async def read_agent_state(self, task_id: str, agent_id: str, key: str) -> Any | None:
        assert self._db
        async with self._db.execute(
            "SELECT value FROM agent_state WHERE task_id=? AND agent_id=? AND key=? ORDER BY updated_at DESC LIMIT 1",
            (task_id, agent_id, key),
        ) as cur:
            row = await cur.fetchone()
            return json.loads(row["value"]) if row else None

    async def read_task_state(self, task_id: str) -> list[dict[str, Any]]:
        assert self._db
        rows = []
        async with self._db.execute(
            "SELECT * FROM agent_state WHERE task_id=? ORDER BY updated_at DESC", (task_id,)
        ) as cur:
            async for row in cur:
                d = dict(row)
                d["value"] = json.loads(d["value"])
                rows.append(d)
        return rows

    # ── Tool audit ────────────────────────────────────────────────────────────

    async def write_tool_audit(self, record: dict[str, Any]) -> None:
        assert self._db
        await self._db.execute(
            """INSERT OR IGNORE INTO tool_audit
               (call_id,task_id,agent_id,agent_type,tool_name,tool_server,
                args,firewall_score,firewall_verdict,result_success,result_error,duration_ms,timestamp)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                record["call_id"], record["task_id"], record["agent_id"],
                record.get("agent_type",""), record["tool_name"], record.get("tool_server",""),
                json.dumps(record.get("args", {})), record.get("firewall_score", 0),
                record.get("firewall_verdict",""), int(record.get("result_success", False)),
                record.get("result_error"), record.get("duration_ms", 0.0),
                record.get("timestamp", time.time()),
            ),
        )
        await self._db.commit()

    async def get_tool_audit(self, task_id: str, limit: int = 100) -> list[dict[str, Any]]:
        assert self._db
        rows = []
        async with self._db.execute(
            "SELECT * FROM tool_audit WHERE task_id=? ORDER BY timestamp DESC LIMIT ?",
            (task_id, limit),
        ) as cur:
            async for row in cur:
                d = dict(row)
                d["args"] = json.loads(d["args"])
                rows.append(d)
        return rows

    async def query(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        """Read-only arbitrary SQL (for the DB MCP Driver — read path only)."""
        # Safety: only SELECT allowed here
        normalized = sql.strip().upper()
        if not normalized.startswith("SELECT"):
            raise ValueError("Only SELECT queries allowed via query(). Use specific write methods.")
        assert self._db
        rows = []
        async with self._db.execute(sql, params) as cur:
            async for row in cur:
                rows.append(dict(row))
        return rows
