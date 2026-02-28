"""
backend/main.py — FastAPI application entry point.

Mounts all routers and manages kernel lifecycle via lifespan context.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from agentos.config import settings
from agentos.kernel.kernel import AgentKernel
from agentos.observability.metrics import configure_logging

# Global kernel instance — shared across all requests
kernel: AgentKernel | None = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    global kernel
    configure_logging(settings.log_level)
    kernel = AgentKernel(settings)
    await kernel.start()
    app.state.kernel = kernel
    yield
    if kernel:
        await kernel.stop()


app = FastAPI(
    title="AgentOS",
    description="MCP-native operating system for autonomous multi-agent LLM workflows",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ───────────────────────────────────────────────────────────────────
from backend.routers import agents, metrics, tasks  # noqa: E402

app.include_router(tasks.router,   prefix="/api/v1/tasks",   tags=["tasks"])
app.include_router(agents.router,  prefix="/api/v1/agents",  tags=["agents"])
app.include_router(metrics.router, prefix="/api/v1/metrics", tags=["metrics"])


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "kernel_running": kernel.is_running if kernel else False,
    }
