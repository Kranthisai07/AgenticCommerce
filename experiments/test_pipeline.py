import asyncio, os, sys, uuid
from pathlib import Path
from unittest.mock import AsyncMock
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent))
from dotenv import load_dotenv
load_dotenv()

from agentos.config import Settings
from agentos.kernel.kernel import AgentKernel
from agentos.models.agent import AgentType

async def main():
    settings = Settings()
    settings.ensure_dirs()

    kernel = AgentKernel(settings)
    # L2 (ChromaDB) has an opentelemetry version conflict in this environment.
    # Mock it out exactly as the integration tests do — L2 is not needed here.
    kernel._l2.start = AsyncMock()
    kernel._l2.stop = AsyncMock()
    kernel._l2.upsert = AsyncMock()
    kernel._l2.search = AsyncMock(return_value=[])
    kernel._l2.collection_size = AsyncMock(return_value=0)
    await kernel.start()

    try:
        task_id = str(uuid.uuid4())
        task_desc = (
            "You are migrating api.py from sync to async. "
            "Never modify database.py. Never use time.sleep()."
        )
        await kernel.l3.create_task(task_id, task_desc)

        # Spawn planning agent
        _record, planner = await kernel.make_agent(AgentType.PLANNING, task_id)
        plan_result = await planner.run({"description": task_desc})
        print("PLAN RESULT:", str(plan_result)[:300])

        # Spawn execution agent — seed its L1 with the plan from the planner
        # (L1 is per-agent; planning wrote to its own buffer, not execution's)
        _record, executor = await kernel.make_agent(AgentType.EXECUTION, task_id)
        await executor.write_context("plan", plan_result["plan"])
        exec_result = await executor.run({})
        print("EXEC RESULT:", str(exec_result)[:300])

        # Check if the response is real text about the task
        response_text = str(exec_result)
        has_content = len(response_text) > 50
        mentions_async = "async" in response_text.lower()
        print(f"Has content: {has_content}")
        print(f"Mentions async: {mentions_async}")

    finally:
        await kernel.stop()

asyncio.run(main())
