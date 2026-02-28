"""backend/routers/metrics.py — Metrics and observability API."""
from fastapi import APIRouter, Request
router = APIRouter()

@router.get("/bus")
async def message_bus_stats(request: Request) -> dict:
    return request.app.state.kernel.get_message_bus_stats()

@router.get("/tasks/{task_id}")
async def task_metrics(task_id: str, request: Request) -> dict:
    return await request.app.state.kernel.get_task_metrics(task_id)
