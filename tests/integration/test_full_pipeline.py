from __future__ import annotations
import asyncio, json
from pathlib import Path
from unittest.mock import AsyncMock, patch
import pytest
from agentos.config import Settings
from agentos.kernel.kernel import AgentKernel
from agentos.models.agent import AgentType

@pytest.fixture
def tmp_settings(tmp_path):
    return Settings(
        data_dir=tmp_path / "data",
        sandbox_dir=tmp_path / "data/sandbox",
        cold_dir=tmp_path / "data/cold",
        db_path=tmp_path / "data/db/test.db",
        vector_dir=tmp_path / "data/vector",
        policies_dir=Path("policies"),
        firewall_enabled=False,  # firewall has its own unit tests; MCP servers validate internally
        llm_provider="anthropic",
        anthropic_api_key="test-key",
    )

@pytest.fixture
async def kernel(tmp_settings):
    k = AgentKernel(tmp_settings)
    k._l2.start = AsyncMock()
    k._l2.stop = AsyncMock()
    k._l2.upsert = AsyncMock()
    k._l2.search = AsyncMock(return_value=[])
    k._l2.collection_size = AsyncMock(return_value=0)
    await k.start()
    yield k
    await k.stop()

@pytest.mark.asyncio
async def test_kernel_starts_with_mcp_clients(kernel):
    assert "filesystem" in kernel._mcp_clients
    assert "http" in kernel._mcp_clients
    assert "vector_memory" in kernel._mcp_clients
    assert "database" in kernel._mcp_clients
    assert "logging" in kernel._mcp_clients
    assert kernel.is_running

@pytest.mark.asyncio
async def test_task_created_in_l3(kernel):
    task_id = "test-task-001"
    await kernel.l3.create_task(task_id, "Write hello world to a file")
    task = await kernel.l3.get_task(task_id)
    assert task is not None
    assert task["task_id"] == task_id
    assert task["status"] == "running"

@pytest.mark.asyncio
async def test_filesystem_read_file_via_kernel(kernel, tmp_settings):
    task_id = "test-task-fs"
    await kernel.l3.create_task(task_id, "Read a file")
    sandbox = tmp_settings.sandbox_dir
    sandbox.mkdir(parents=True, exist_ok=True)
    (sandbox / "hello.txt").write_text("Hello, AgentOS!")
    record, _agent = await kernel.make_agent(AgentType.EXECUTION, task_id)
    result = await kernel.tool_call(
        agent_id=record.agent_id,
        tool_server="filesystem",
        tool_name="read_file",
        args={"path": "hello.txt"},
    )
    assert result.success, f"Expected success, got: {result.error}"
    assert result.data == "Hello, AgentOS!"
    await asyncio.sleep(0.1)
    audit = await kernel.l3.get_tool_audit(task_id)
    assert len(audit) >= 1
    assert audit[0]["tool_name"] == "read_file"
    assert audit[0]["result_success"] == 1

@pytest.mark.asyncio
async def test_filesystem_write_file_via_kernel(kernel, tmp_settings):
    task_id = "test-task-write"
    await kernel.l3.create_task(task_id, "Write a file")
    record, _agent = await kernel.make_agent(AgentType.EXECUTION, task_id)
    result = await kernel.tool_call(
        agent_id=record.agent_id,
        tool_server="filesystem",
        tool_name="write_file",
        args={"path": "output.txt", "content": "written by AgentOS"},
    )
    assert result.success, result.error
    written = (tmp_settings.sandbox_dir / "output.txt").read_text()
    assert written == "written by AgentOS"

@pytest.mark.asyncio
async def test_l1_l2_promotion_on_agent_termination(kernel):
    task_id = "test-task-promote"
    await kernel.l3.create_task(task_id, "Promotion test")
    record = await kernel.create_agent(AgentType.RETRIEVAL, task_id)
    await kernel.write_context(record.agent_id, "important_fact", "The sky is blue")
    await kernel.terminate_agent(record.agent_id)
    assert kernel._l2.upsert.called
    assert task_id in str(kernel._l2.upsert.call_args_list)

@pytest.mark.asyncio
async def test_execution_agent_explicit_actions(kernel, tmp_settings):
    task_id = "test-task-exec"
    await kernel.l3.create_task(task_id, "Execute explicit actions")
    sandbox = tmp_settings.sandbox_dir
    sandbox.mkdir(parents=True, exist_ok=True)
    (sandbox / "input.txt").write_text("agent input data")
    record, exec_agent = await kernel.make_agent(AgentType.EXECUTION, task_id)
    result = await exec_agent.run({
        "actions": [{"server": "filesystem", "tool": "read_file", "args": {"path": "input.txt"}}],
    })
    assert result["results"][0]["success"] is True
    assert result["results"][0]["data"] == "agent input data"
    await kernel.terminate_agent(record.agent_id)

@pytest.mark.asyncio
async def test_safety_gate_blocks_disallowed_domain(kernel):
    task_id = "test-task-http"
    await kernel.l3.create_task(task_id, "HTTP test")
    record, _agent = await kernel.make_agent(AgentType.EXECUTION, task_id)
    result = await kernel.tool_call(
        agent_id=record.agent_id,
        tool_server="http",
        tool_name="http_get",
        args={"url": "https://not-in-allowlist.example.com/"},
    )
    assert not result.success

@pytest.mark.asyncio
async def test_planning_agent_produces_plan(kernel):
    task_id = "test-task-plan"
    await kernel.l3.create_task(task_id, "Plan a file write task")
    record, planning_agent = await kernel.make_agent(AgentType.PLANNING, task_id)
    mock_plan = json.dumps({
        "plan_summary": "Write a file",
        "subtasks": [{"step": 1, "agent_type": "execution", "description": "Write hello.txt", "depends_on": []}],
    })
    with patch.object(planning_agent, "llm", new=AsyncMock(return_value=mock_plan)):
        result = await planning_agent.run({"description": "Write hello.txt"})
    assert "plan" in result
    assert len(result["plan"]["subtasks"]) == 1
    await kernel.terminate_agent(record.agent_id)

@pytest.mark.asyncio
async def test_firewall_blocks_path_traversal(kernel, tmp_settings):
    task_id = "test-task-traversal"
    await kernel.l3.create_task(task_id, "Traversal test")
    record, _agent = await kernel.make_agent(AgentType.EXECUTION, task_id)
    result = await kernel.tool_call(
        agent_id=record.agent_id,
        tool_server="filesystem",
        tool_name="read_file",
        args={"path": "../../../etc/passwd"},
    )
    assert not result.success
