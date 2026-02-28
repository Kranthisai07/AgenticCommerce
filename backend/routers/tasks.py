"""
backend/routers/tasks.py — Task lifecycle API.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import structlog
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from agentos.models.agent import AgentType

logger = structlog.get_logger(__name__)
router = APIRouter()


class CreateTaskRequest(BaseModel):
    description: str
    metadata: dict[str, Any] = {}


class TaskResponse(BaseModel):
    task_id: str
    status: str
    description: str


async def _run_agent(kernel: Any, agent_id: str, agent: Any, payload: dict[str, Any]) -> None:
    """Run an agent and ensure kernel cleanup happens even on failure."""
    try:
        await agent.run(payload)
    except Exception as exc:
        logger.error("agent_run_error", agent_id=agent_id, error=str(exc))
    finally:
        await kernel.terminate_agent(agent_id)


@router.post("/", response_model=TaskResponse, status_code=202)
async def create_task(req: CreateTaskRequest, request: Request) -> TaskResponse:
    kernel = request.app.state.kernel
    task_id = str(uuid.uuid4())

    await kernel.l3.create_task(
        task_id=task_id,
        description=req.description,
        metadata=req.metadata,
    )

    # Spawn Safety agent first (priority 0 — must be alive before any tool calls)
    safety_record, safety_agent = await kernel.make_agent(AgentType.SAFETY, task_id)
    asyncio.create_task(
        _run_agent(kernel, safety_record.agent_id, safety_agent, {"task_id": task_id})
    )

    # Spawn Planning agent to decompose and orchestrate the task
    planning_record, planning_agent = await kernel.make_agent(AgentType.PLANNING, task_id)
    asyncio.create_task(
        _run_agent(
            kernel,
            planning_record.agent_id,
            planning_agent,
            {"description": req.description},
        )
    )

    return TaskResponse(task_id=task_id, status="running", description=req.description)


@router.get("/{task_id}")
async def get_task(task_id: str, request: Request) -> dict:
    kernel = request.app.state.kernel
    task = await kernel.l3.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
    metrics = await kernel.get_task_metrics(task_id)
    return {**task, "metrics": metrics}


@router.get("/{task_id}/agents")
async def get_task_agents(task_id: str, request: Request) -> list[dict]:
    kernel = request.app.state.kernel
    records = kernel._process_table.get_by_task(task_id)
    return [r.to_dict() for r in records]


@router.get("/{task_id}/audit")
async def get_task_audit(task_id: str, request: Request, limit: int = 50) -> list[dict]:
    kernel = request.app.state.kernel
    return await kernel.l3.get_tool_audit(task_id, limit=limit)
