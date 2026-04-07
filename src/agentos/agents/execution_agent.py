"""
agents/execution_agent.py — Tool execution agent with Safety gate.

Reads the plan from L1 (written by PlanningAgent), executes each action by
calling MCP tools through the kernel (which handles firewall + Safety approval),
and writes results back to L1.

Two execution modes:
  1. Explicit actions list in payload (for tests / direct invocation)
  2. LLM-driven action determination from plan context
"""

from __future__ import annotations

import json
from typing import Any

from agentos.agents.base_agent import BaseAgent
from agentos.models.agent import AgentStatus, AgentType


def _strip_fences(text: str) -> str:
    """Strip markdown code fences that LLMs wrap around JSON responses."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text[: text.rfind("```")]
    return text.strip()

EXECUTION_SYSTEM_PROMPT = """You are the Execution Agent in AgentOS.
Given a subtask description, determine the single best tool call to accomplish it.

Available tools (server.tool):
  filesystem.read_file      — args: {"path": "string"}
  filesystem.write_file     — args: {"path": "string", "content": "string"}
  filesystem.list_directory — args: {"path": "string"}
  http.http_get             — args: {"url": "string"}
  http.http_post            — args: {"url": "string", "body": "string"}

Respond ONLY with valid JSON:
{"server": "<server_name>", "tool": "<tool_name>", "args": {}}

If the subtask cannot be mapped to a tool, respond:
{"server": null, "tool": null, "args": {}}"""


class ExecutionAgent(BaseAgent):
    agent_type = AgentType.EXECUTION

    async def run(self, initial_payload: dict[str, Any]) -> dict[str, Any]:
        self._set_running()
        self._log.info("execution_agent_started")

        actions_taken: list[Any] = []
        results: list[dict[str, Any]] = []

        # ── Mode 1: Explicit actions in payload (tests / direct invocation) ───
        explicit_actions = initial_payload.get("actions", [])
        if explicit_actions:
            for action in explicit_actions:
                server = action.get("server", "")
                tool = action.get("tool", "")
                args = action.get("args", {})
                tool_result = await self.tool_call(server, tool, args)
                await self.write_context(f"result_{tool}", tool_result.data)
                actions_taken.append({"server": server, "tool": tool, "args": args})
                results.append({
                    "success": tool_result.success,
                    "data": tool_result.data,
                    "error": tool_result.error,
                })
                self._log.info(
                    "execution_action_done",
                    tool=f"{server}.{tool}",
                    success=tool_result.success,
                )

        else:
            # ── Mode 2: Read plan from L1, use LLM to determine tool calls ───
            ctx = await self.read_context(query="plan execution subtask")

            # Extract plan written by PlanningAgent
            # ctx.l1_results is dict[str, Any] from l1_buffer.read_all()
            raw = ctx.l1_results.get("plan", {})
            plan: dict[str, Any] = raw if isinstance(raw, dict) else {}

            subtasks = [
                st for st in plan.get("subtasks", [])
                if st.get("agent_type") == "execution"
            ]

            for subtask in subtasks:
                description = subtask.get("description", "")
                action_result = await self._execute_subtask(description)
                actions_taken.append(description)
                results.append(action_result)

        self._log.info("execution_agent_done", actions=len(actions_taken))
        self._set_status(AgentStatus.TERMINATED)
        return {"actions_taken": actions_taken, "results": results}

    async def _execute_subtask(self, description: str) -> dict[str, Any]:
        """Use LLM to map a subtask description to a tool call, then execute it."""
        try:
            response = await self.llm(
                system=EXECUTION_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": f"Subtask: {description}"}],
            )
            parsed = json.loads(_strip_fences(response))
        except (json.JSONDecodeError, Exception) as exc:
            return {"action": description, "success": False, "error": str(exc)}

        server = parsed.get("server")
        tool = parsed.get("tool")
        args = parsed.get("args", {})

        if not server or not tool:
            return {"action": description, "success": False, "error": "No tool mapped"}

        tool_result = await self.tool_call(server, tool, args)
        await self.write_context(f"result_{tool}", tool_result.data)
        return {
            "action": description,
            "server": server,
            "tool": tool,
            "success": tool_result.success,
            "data": tool_result.data,
            "error": tool_result.error,
        }
