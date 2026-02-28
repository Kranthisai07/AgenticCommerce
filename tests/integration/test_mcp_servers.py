"""
tests/integration/test_mcp_servers.py — Direct MCP server tests (no kernel).

Each test creates a server, wraps it in InProcessMCPClient, and calls tools.
No external services required — L2 uses a temp ChromaDB, L3 uses aiosqlite.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentos.kernel.mcp_client import InProcessMCPClient
from agentos.mcp_servers.filesystem_server import create_filesystem_server
from agentos.mcp_servers.http_server import HTTP_ALLOWED_DOMAINS, create_http_server
from agentos.mcp_servers.logging_server import create_logging_server
from agentos.memory.l3_structured import L3StructuredStore
from agentos.mcp_servers.database_server import create_database_server


# ── Filesystem ────────────────────────────────────────────────────────────────

@pytest.fixture
def sandbox(tmp_path: Path) -> Path:
    sb = tmp_path / "sandbox"
    sb.mkdir()
    return sb


@pytest.fixture
def fs_client(sandbox: Path) -> InProcessMCPClient:
    return InProcessMCPClient(create_filesystem_server(sandbox))


@pytest.mark.asyncio
async def test_filesystem_write_and_read(fs_client: InProcessMCPClient) -> None:
    write_result = await fs_client.call_tool("write_file", {"path": "hello.txt", "content": "hello world"})
    assert write_result.success, write_result.error

    read_result = await fs_client.call_tool("read_file", {"path": "hello.txt"})
    assert read_result.success, read_result.error
    assert read_result.data == "hello world"


@pytest.mark.asyncio
async def test_filesystem_list_directory(fs_client: InProcessMCPClient, sandbox: Path) -> None:
    (sandbox / "a.txt").write_text("a")
    (sandbox / "b.txt").write_text("b")

    result = await fs_client.call_tool("list_directory", {"path": "."})
    assert result.success, result.error
    entries = json.loads(result.data)
    names = {e["name"] for e in entries}
    assert "a.txt" in names
    assert "b.txt" in names


@pytest.mark.asyncio
async def test_filesystem_traversal_rejected(fs_client: InProcessMCPClient) -> None:
    result = await fs_client.call_tool("read_file", {"path": "../../../etc/passwd"})
    assert not result.success
    assert "traversal" in result.error.lower() or "escape" in result.error.lower() or "Error" in result.error


@pytest.mark.asyncio
async def test_filesystem_move_file(fs_client: InProcessMCPClient, sandbox: Path) -> None:
    (sandbox / "src.txt").write_text("content")
    result = await fs_client.call_tool("move_file", {"src": "src.txt", "dst": "dst.txt"})
    assert result.success, result.error
    assert not (sandbox / "src.txt").exists()
    assert (sandbox / "dst.txt").exists()


# ── HTTP ──────────────────────────────────────────────────────────────────────

@pytest.fixture
def http_client() -> InProcessMCPClient:
    return InProcessMCPClient(create_http_server(timeout_s=10, max_response_kb=64))


@pytest.mark.asyncio
async def test_http_disallowed_domain_rejected(http_client: InProcessMCPClient) -> None:
    result = await http_client.call_tool("http_get", {"url": "https://evil.example.com/data"})
    assert not result.success
    assert "allowlist" in result.error.lower() or "Error" in result.error


@pytest.mark.asyncio
async def test_http_allowed_domain_in_list() -> None:
    # Just verify the allowlist contains some expected entries
    assert "httpbin.org" in HTTP_ALLOWED_DOMAINS
    assert "api.github.com" in HTTP_ALLOWED_DOMAINS


# ── Database ──────────────────────────────────────────────────────────────────

@pytest.fixture
async def l3(tmp_path: Path) -> L3StructuredStore:
    store = L3StructuredStore(db_path=tmp_path / "test.db")
    await store.start()
    yield store
    await store.stop()


@pytest.fixture
def db_client(l3: L3StructuredStore) -> InProcessMCPClient:
    return InProcessMCPClient(create_database_server(l3))


@pytest.mark.asyncio
async def test_database_query_returns_rows(db_client: InProcessMCPClient, l3: L3StructuredStore) -> None:
    await l3.create_task("task-1", "test task")
    result = await db_client.call_tool("query", {"sql": "SELECT * FROM tasks WHERE task_id='task-1'"})
    assert result.success, result.error
    rows = json.loads(result.data)
    assert len(rows) == 1
    assert rows[0]["task_id"] == "task-1"


@pytest.mark.asyncio
async def test_database_write_audit(db_client: InProcessMCPClient, l3: L3StructuredStore) -> None:
    import time, uuid
    await l3.create_task("task-2", "audit test")
    record = {
        "call_id": str(uuid.uuid4()),
        "task_id": "task-2",
        "agent_id": "agent-1",
        "agent_type": "execution",
        "tool_name": "read_file",
        "tool_server": "filesystem",
        "args": {"path": "foo.txt"},
        "firewall_score": 10,
        "firewall_verdict": "approve",
        "result_success": True,
        "result_error": None,
        "duration_ms": 5.0,
        "timestamp": time.time(),
    }
    result = await db_client.call_tool("write_audit", {"record_json": json.dumps(record)})
    assert result.success, result.error

    audit = await l3.get_tool_audit("task-2")
    assert len(audit) == 1
    assert audit[0]["tool_name"] == "read_file"


@pytest.mark.asyncio
async def test_database_get_task_state(db_client: InProcessMCPClient, l3: L3StructuredStore) -> None:
    import time, uuid
    await l3.create_task("task-3", "state test")
    await l3.write_agent_state(
        state_id=str(uuid.uuid4()),
        task_id="task-3",
        agent_id="agent-a",
        agent_type="planning",
        key="plan",
        value={"steps": [1, 2, 3]},
    )
    result = await db_client.call_tool("get_task_state", {"task_id": "task-3"})
    assert result.success, result.error
    rows = json.loads(result.data)
    assert len(rows) == 1
    assert rows[0]["key"] == "plan"


# ── Logging ───────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_logging_log_event_does_not_raise(tmp_path: Path) -> None:
    from agentos.observability.metrics import MetricsCollector
    metrics = MetricsCollector(db_path=tmp_path / "metrics.db", flush_interval_s=60)
    await metrics.start()
    client = InProcessMCPClient(create_logging_server(metrics))

    result = await client.call_tool("log_event", {"event": "tool_call_complete"})
    assert result.success, result.error

    # Unknown event type — should not raise
    result2 = await client.call_tool("log_event", {"event": "unknown_event_xyz"})
    assert result2.success, result2.error

    await metrics.stop()
