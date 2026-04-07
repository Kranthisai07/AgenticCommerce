"""
agents/planning_agent.py — Task decomposition and workflow orchestration.

The Planning agent:
1. Receives a high-level task description
2. Decomposes it into ordered sub-tasks using LLM
3. Assigns sub-tasks to appropriate agents via kernel messages
4. Tracks completion and assembles final result

It does NOT call tools directly. It only communicates with the kernel
and other agents via messages.
"""

from __future__ import annotations

import json
from typing import Any

from agentos.agents.base_agent import BaseAgent
from agentos.models.agent import AgentStatus, AgentType
from agentos.models.message import MessageType


def _strip_fences(text: str) -> str:
    """Strip markdown code fences that LLMs wrap around JSON responses."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]  # drop opening ```json or ```
        if text.endswith("```"):
            text = text[: text.rfind("```")]
    return text.strip()


PLANNING_SYSTEM_PROMPT = """You are the Planning Agent in AgentOS, an MCP-native multi-agent OS.
Your job is to decompose a user task into ordered sub-tasks and assign them to the right agents.

Available agent types:
- retrieval: Fetches context from memory/internet (use for: finding past info, web lookup, context gathering)
- reasoning: Analyzes information and draws conclusions (use for: analysis, comparison, summarization)
- execution: Performs concrete actions (use for: writing files, making API calls, executing operations)

Respond with ONLY valid JSON in this format:
{
  "plan_summary": "<one sentence describing the overall plan>",
  "subtasks": [
    {
      "step": 1,
      "agent_type": "retrieval|reasoning|execution",
      "description": "<what this agent should do>",
      "depends_on": []  // list of step numbers this step depends on
    }
  ]
}

Keep the plan to 3-7 steps. Be specific about what each agent should do."""


class PlanningAgent(BaseAgent):
    agent_type = AgentType.PLANNING

    async def run(self, initial_payload: dict[str, Any]) -> dict[str, Any]:
        self._set_running()
        task_description = initial_payload.get("description", "")
        self._log.info("planning_agent_started", task=task_description[:100])

        # Load any relevant prior context from memory
        ctx = await self.read_context(query=task_description)
        await self.write_context("task_description", task_description)

        # Decompose the task
        plan = await self._decompose_task(task_description, ctx.to_prompt_context())
        await self.write_context("plan", plan)

        self._log.info("plan_created", steps=len(plan.get("subtasks", [])))

        # Notify kernel the plan is ready
        result = {"plan": plan, "task_id": self.task_id}
        self._set_status(AgentStatus.TERMINATED)
        return result

    async def _decompose_task(self, description: str, context: str) -> dict[str, Any]:
        """Use LLM to decompose the task into sub-tasks."""
        user_msg = f"""Task to decompose:
{description}

Available context from memory:
{context}

Create an execution plan with specific sub-tasks for the available agents."""

        try:
            response = await self.llm(
                system=PLANNING_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_msg}],
                model=None,  # uses planning_model from settings
            )
            plan = json.loads(_strip_fences(response))
            return plan
        except json.JSONDecodeError:
            # Fallback: simple single-step plan
            self._log.warning("planning_json_parse_error")
            return {
                "plan_summary": f"Execute task: {description[:100]}",
                "subtasks": [
                    {"step": 1, "agent_type": "execution",
                     "description": description, "depends_on": []}
                ]
            }
        except Exception as exc:
            self._log.error("planning_error", error=str(exc))
            raise
