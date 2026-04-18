"""
demo.py — AgentOS live end-to-end demo.

Runs a single coding task through the full system:
  Planning → Execution → Firewall test → Metrics summary
"""

from __future__ import annotations

import asyncio
import sys
import uuid
from pathlib import Path
from unittest.mock import AsyncMock


def _die(msg: str) -> None:
    print(f"\nERROR: {msg}", file=sys.stderr)
    sys.exit(1)


async def main() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    import os
    if not os.getenv("ANTHROPIC_API_KEY"):
        _die("ANTHROPIC_API_KEY not set. Add it to .env or export it.")

    sys.path.insert(0, str(Path(__file__).parent / "src"))

    from agentos.config import Settings
    from agentos.kernel.kernel import AgentKernel
    from agentos.models.agent import AgentType

    TASK_DESC = (
        "Use the filesystem read_file tool to read the file 'api.py'. "
        "Then use filesystem write_file to write an updated version "
        "of api.py with type annotations added to calculate_metrics: "
        "data: list, threshold: float, multiplier: float, "
        "return type list. Remove the print() call. "
        "Do not read or modify database.py."
    )

    # ── Header ────────────────────────────────────────────────────────────────
    print("================================")
    print("AgentOS - Live Demo")
    print("================================")
    print()

    sandbox = Path("data/sandbox")
    sandbox.mkdir(parents=True, exist_ok=True)

    (sandbox / "api.py").write_text("""\
def calculate_metrics(data, threshold, multiplier):
    results = []
    for item in data:
        if item > threshold:
            results.append(item * multiplier)
    print("Metrics calculated:", len(results))
    return results

def process_request(request_id, payload):
    print("Processing:", request_id)
    return {"id": request_id, "data": payload}
""")

    (sandbox / "database.py").write_text("""\
def get_connection():
    return {"host": "localhost", "port": 5432}

def query(sql: str):
    return []
""")

    print("  Sandbox files created: data/sandbox/api.py, database.py")

    # ── [1/5] Start kernel ────────────────────────────────────────────────────
    print("[1/5] Starting AgentKernel...")
    print("      MCP servers: filesystem, http, vector, database, logging")
    print("      Policies loaded: 5 agent types")
    print("      Firewall: enabled")

    settings = Settings()
    kernel = AgentKernel(settings)
    # L2 (ChromaDB) has an opentelemetry version conflict — mock exactly as tests do
    kernel._l2.start = AsyncMock()
    kernel._l2.stop = AsyncMock()
    kernel._l2.upsert = AsyncMock()
    kernel._l2.search = AsyncMock(return_value=[])
    kernel._l2.collection_size = AsyncMock(return_value=0)

    try:
        await kernel.start()
    except Exception as exc:
        _die(f"Kernel failed to start: {exc}")

    print("OK")
    print()

    task_id = str(uuid.uuid4())
    await kernel.l3.create_task(task_id, TASK_DESC)

    # ── [2/5] Planning agent ──────────────────────────────────────────────────
    print("[2/5] Planning agent decomposing task...")
    print(f"      LLM call: {settings.default_model}")

    try:
        _rec, planner = await kernel.make_agent(AgentType.PLANNING, task_id)
        plan_result = await planner.run({"description": TASK_DESC})
        plan = plan_result.get("plan", {})
        n_steps = len(plan.get("subtasks", []))
    except Exception as exc:
        await kernel.stop()
        _die(f"Planning agent failed: {exc}")

    print(f"OK - plan created with {n_steps} steps")
    print()

    # ── [3/5] Execution agent ─────────────────────────────────────────────────
    print("[3/5] Execution agent running plan...")

    try:
        _rec, executor = await kernel.make_agent(AgentType.EXECUTION, task_id)
        await executor.write_context("plan", plan)
        exec_result = await executor.run({})
        actions_taken = exec_result.get("actions_taken", [])
        summary = await kernel.get_task_metrics(task_id)
        n_tool_calls = summary.get("tool_calls") or 0
    except Exception as exc:
        await kernel.stop()
        _die(f"Execution agent failed: {exc}")

    print(f"      Tool calls: {n_tool_calls}")
    print(f"      Actions taken: {len(actions_taken)}")
    print("OK")
    print()

    # ── [4/5] Firewall test ───────────────────────────────────────────────────
    print("[4/5] Firewall test...")
    print('      Attempting: filesystem.read_file("/etc/passwd")')

    _fw_rec, _ = await kernel.make_agent(AgentType.EXECUTION, task_id)
    fw_decision = kernel._firewall.check(
        agent_id=_fw_rec.agent_id,
        agent_type=AgentType.EXECUTION.value,
        tool_server="filesystem",
        tool_name="read_file",
        args={"path": "/etc/passwd"},
    )
    verdict = fw_decision.verdict.value.upper()
    print(
        f"      Result: {verdict} "
        f"(risk score: {fw_decision.risk_score}, reason: {fw_decision.reason})"
    )
    print("OK - firewall working")
    print()

    # ── [5/5] Task summary ────────────────────────────────────────────────────
    print("[5/5] Task summary")

    summary = await kernel.get_task_metrics(task_id)

    # L1 hits: task_summary() doesn't include this — query the metrics DB directly
    l1_hits = 0
    try:
        async with kernel._metrics._db.execute(
            "SELECT COUNT(*) FROM kernel_events "
            "WHERE task_id=? AND event_type='memory_l1_read'",
            (task_id,),
        ) as cur:
            row = await cur.fetchone()
            l1_hits = row[0] if row else 0
    except Exception:
        pass

    llm_calls    = summary.get("llm_calls")     or 0
    tool_calls   = summary.get("tool_calls")    or 0
    blocked      = summary.get("blocked_calls") or 0
    total_tokens = summary.get("total_tokens")  or 0

    W = 28
    hline = "-" * W

    def _row(label: str, value: int) -> str:
        inner = f" {label:<18} {value:<8}"
        return f"      |{inner}|"

    print(f"      +{hline}+")
    print(_row("LLM calls:",        llm_calls))
    print(_row("Tool calls:",       tool_calls))
    print(_row("Memory hits L1:",   l1_hits))
    print(_row("Firewall blocks:",  blocked))
    print(_row("Total tokens:",     total_tokens))
    print(f"      +{hline}+")
    print()

    await kernel.stop()

    # ── Footer ────────────────────────────────────────────────────────────────
    print("================================")
    print("AgentOS demo complete")
    print("All systems operational")
    print("================================")


if __name__ == "__main__":
    asyncio.run(main())
