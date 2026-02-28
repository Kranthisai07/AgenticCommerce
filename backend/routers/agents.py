"""backend/routers/agents.py — Agent introspection API."""
from fastapi import APIRouter, Request
router = APIRouter()

@router.get("/")
async def list_agents(request: Request) -> list[dict]:
    return request.app.state.kernel.get_process_table()

@router.get("/firewall/stats")
async def firewall_stats(request: Request) -> dict:
    return request.app.state.kernel.get_firewall_stats()
