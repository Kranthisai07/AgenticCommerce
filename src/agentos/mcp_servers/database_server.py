"""
mcp_servers/database_server.py — Structured state MCP server wrapping L3StructuredStore.

Tools:
  query(sql, params?)           — read-only SELECT (enforced by L3)
  write_audit(record_json)      — insert a tool audit record
  get_task_state(task_id)       — fetch all agent_state rows for a task
"""

from __future__ import annotations

import json

from fastmcp import FastMCP

from agentos.memory.l3_structured import L3StructuredStore


def create_database_server(l3: L3StructuredStore) -> FastMCP:
    """Factory: create a database FastMCP server backed by a shared L3 store."""
    mcp = FastMCP("database")

    @mcp.tool
    async def query(sql: str, params: list | None = None) -> str:
        """Execute a read-only SELECT query. Returns JSON list of row dicts."""
        rows = await l3.query(sql, tuple(params or []))
        return json.dumps(rows)

    @mcp.tool
    async def write_audit(record_json: str) -> str:
        """Insert a tool audit record. record_json must be a JSON object string."""
        record = json.loads(record_json)
        await l3.write_tool_audit(record)
        return "ok"

    @mcp.tool
    async def get_task_state(task_id: str) -> str:
        """Fetch all agent_state rows for the given task. Returns JSON list."""
        rows = await l3.read_task_state(task_id)
        return json.dumps(rows)

    return mcp
