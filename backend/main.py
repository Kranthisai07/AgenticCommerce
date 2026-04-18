"""
backend/main.py — FastAPI application entry point.

Mounts all routers and manages kernel lifecycle via lifespan context.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from agentos.config import settings
from agentos.kernel.kernel import AgentKernel
from agentos.observability.metrics import configure_logging

_SANDBOX = Path("data/sandbox")
_SANDBOX_FILES = {
    "api.py": '''\
def calculate_metrics(data, threshold, multiplier):
    results = []
    for item in data:
        if item > threshold:
            results.append(item * multiplier)
    print(f"Processed {len(results)} items")
    return results
''',
    "database.py": '''\
import sqlite3

def get_connection(path="data/db/app.db"):
    return sqlite3.connect(path)

def run_query(conn, sql, params=()):
    cur = conn.cursor()
    cur.execute(sql, params)
    return cur.fetchall()
''',
    "handlers.py": '''\
import time
import threading
from typing import List

from database import get_connection, run_query


def fetch_user(user_id: int) -> dict:
    conn = get_connection()
    rows = run_query(conn, "SELECT * FROM users WHERE id = ?", (user_id,))
    return rows[0] if rows else {}


def process_batch(items: List[dict]) -> List[dict]:
    results = []
    for item in items:
        time.sleep(0.1)
        results.append({**item, "processed": True})
    return results


def run_background_job(job_fn, *args):
    t = threading.Thread(target=job_fn, args=args)
    t.start()
    return t
''',
}


def _seed_sandbox() -> None:
    _SANDBOX.mkdir(parents=True, exist_ok=True)
    for name, content in _SANDBOX_FILES.items():
        p = _SANDBOX / name
        if not p.exists():
            p.write_text(content)

# Global kernel instance — shared across all requests
kernel: AgentKernel | None = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    global kernel
    from unittest.mock import AsyncMock
    _seed_sandbox()
    configure_logging(settings.log_level)
    kernel = AgentKernel(settings)
    kernel._l2.start = AsyncMock()
    kernel._l2.stop = AsyncMock()
    kernel._l2.upsert = AsyncMock()
    kernel._l2.search = AsyncMock(return_value=[])
    kernel._l2.collection_size = AsyncMock(return_value=0)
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
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ───────────────────────────────────────────────────────────────────
from backend.routers import agents, metrics, tasks  # noqa: E402
from fastapi.responses import FileResponse           # noqa: E402

app.include_router(tasks.router,   prefix="/api/v1/tasks",   tags=["tasks"])
app.include_router(agents.router,  prefix="/api/v1/agents",  tags=["agents"])
app.include_router(metrics.router, prefix="/api/v1/metrics", tags=["metrics"])


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "kernel_running": kernel.is_running if kernel else False,
    }


@app.get("/")
async def serve_demo() -> FileResponse:
    return FileResponse("demo_frontend/index.html")
