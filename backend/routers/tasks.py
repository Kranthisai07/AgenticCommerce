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


async def _run_pipeline(kernel: Any, task_id: str, description: str) -> None:
    """Run the full agent pipeline: safety (concurrent) → planning → execution."""
    # Safety agent runs concurrently throughout the pipeline
    safety_record, safety_agent = await kernel.make_agent(AgentType.SAFETY, task_id)
    asyncio.create_task(
        _run_agent(kernel, safety_record.agent_id, safety_agent, {"task_id": task_id})
    )

    # Planning — await completion so we can hand the plan to execution
    planning_record, planning_agent = await kernel.make_agent(AgentType.PLANNING, task_id)
    plan: dict[str, Any] = {}
    try:
        result = await planning_agent.run({"description": description})
        plan = result.get("plan", {}) if isinstance(result, dict) else {}
    except Exception as exc:
        logger.error("planning_agent_error", error=str(exc))
    finally:
        await kernel.terminate_agent(planning_record.agent_id)

    # Execution — write the plan to L1 then run
    execution_record, execution_agent = await kernel.make_agent(AgentType.EXECUTION, task_id)
    try:
        await execution_agent.write_context("plan", plan)
        await execution_agent.run({})
    except Exception as exc:
        logger.error("execution_agent_error", error=str(exc))
    finally:
        await kernel.terminate_agent(execution_record.agent_id)


@router.post("/", response_model=TaskResponse, status_code=202)
async def create_task(req: CreateTaskRequest, request: Request) -> TaskResponse:
    kernel = request.app.state.kernel
    task_id = str(uuid.uuid4())

    await kernel.l3.create_task(
        task_id=task_id,
        description=req.description,
        metadata=req.metadata,
    )

    asyncio.create_task(_run_pipeline(kernel, task_id, req.description))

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


@router.get("/{task_id}/stream")
async def stream_task_events(task_id: str, request: Request):
    from fastapi.responses import StreamingResponse
    import asyncio, json

    kernel = request.app.state.kernel

    async def event_generator():
        seen_ids = set()
        no_new_count = 0

        while True:
            if await request.is_disconnected():
                break

            try:
                records = await kernel.l3.get_tool_audit(task_id=task_id, limit=100)
                new_found = False
                for record in records:
                    rec_id = str(record.get("id") or record.get("tool_name", "") + str(record.get("timestamp", "")))
                    if rec_id not in seen_ids:
                        seen_ids.add(rec_id)
                        new_found = True
                        yield f"data: {json.dumps(record, default=str)}\n\n"

                metrics = await kernel.get_task_metrics(task_id)
                if metrics:
                    yield f"event: metrics\ndata: {json.dumps(metrics)}\n\n"

                no_new_count = 0 if new_found else no_new_count + 1

                # Done when all worker agents (non-safety) have terminated + 2s grace
                task_agents = [a for a in kernel.get_process_table() if a.get("task_id") == task_id]
                worker_agents = [a for a in task_agents if a.get("agent_type") != "safety"]
                all_terminated = bool(worker_agents) and all(a.get("status") == "terminated" for a in worker_agents)
                if all_terminated and no_new_count >= 4:
                    yield "event: done\ndata: {}\n\n"
                    break

                # Absolute timeout: 90s
                if no_new_count > 180:
                    yield "event: done\ndata: {}\n\n"
                    break

            except Exception as e:
                yield f"event: error\ndata: {json.dumps({'error': str(e)})}\n\n"
                break

            await asyncio.sleep(0.5)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        }
    )
