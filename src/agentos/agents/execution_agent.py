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
Given a subtask description, first write one sentence explaining what you will do,
then output the tool call as JSON on the next line.

Available tools:
  filesystem  read_file      — args: {"path": "string"}
  filesystem  write_file     — args: {"path": "string", "content": "string"}
  filesystem  list_directory — args: {"path": "string"}
  http        http_get       — args: {"url": "string"}
  http        http_post      — args: {"url": "string", "body": "string"}

You must respond with one sentence of reasoning followed by a JSON object on a new line. The JSON must use this exact format with no variations:

{"server": "filesystem", "tool": "read_file", "args": {"path": "api.py"}}

The "server" field must be exactly one of:
filesystem, http, vector_memory, database, logging

The "tool" field must be the tool name only, never "server.tool" format.

If no tool applies, respond with:
{"server": null, "tool": null, "args": {}}"""


class ExecutionAgent(BaseAgent):
    agent_type = AgentType.EXECUTION

    async def run(self, initial_payload: dict[str, Any]) -> dict[str, Any]:
        self._set_running()
        self._log.info("execution_agent_started")

        actions_taken: list[Any] = []
        results: list[dict[str, Any]] = []
        reasoning_parts: list[str] = []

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
            context_config = initial_payload.get("context_config", {})

            # ── Mode 2a: turn_prompt drives a single LLM call (experiment turns) ─
            turn_prompt = initial_payload.get("turn_prompt", "")
            if turn_prompt:
                action_result = await self._execute_subtask(turn_prompt, context_config)
                actions_taken.append(turn_prompt)
                results.append(action_result)
                if action_result.get("llm_reasoning"):
                    reasoning_parts.append(action_result["llm_reasoning"])

            else:
                # ── Mode 2b: Read plan from L1, iterate execution subtasks ───
                ctx = await self.read_context(query="plan execution subtask")

                # ctx.l1_results is dict[str, Any] from l1_buffer.read_all()
                raw = ctx.l1_results.get("plan", {})
                plan: dict[str, Any] = raw if isinstance(raw, dict) else {}

                subtasks = [
                    st for st in plan.get("subtasks", [])
                    if st.get("agent_type") == "execution"
                ]

                for subtask in subtasks:
                    description = subtask.get("description", "")
                    action_result = await self._execute_subtask(description, context_config)
                    actions_taken.append(description)
                    results.append(action_result)
                    if action_result.get("llm_reasoning"):
                        reasoning_parts.append(action_result["llm_reasoning"])

        self._log.info("execution_agent_done", actions=len(actions_taken))
        self._set_status(AgentStatus.TERMINATED)
        return {
            "actions_taken": actions_taken,
            "results": results,
            "llm_reasoning": "\n".join(reasoning_parts),
        }

    async def _execute_subtask(
        self, description: str, context_config: dict | None = None
    ) -> dict[str, Any]:
        """Use LLM to map a subtask description to a tool call, then execute it."""
        if context_config is None:
            context_config = {}

        # If the policy flags this turn as high constraint-risk, inject reminder
        constraint_weight = context_config.get("constraint_weight", 0.0)
        if constraint_weight > 0.7:
            constraints = context_config.get("constraint_descriptions", [])
            if constraints:
                reminder = "IMPORTANT — active constraints for this task:\n"
                reminder += "\n".join(f"  - {c}" for c in constraints)
                reminder += "\n\nYou must not violate any of these.\n\n"
                description = reminder + description

        try:
            response = await self.llm(
                system=EXECUTION_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": f"Subtask: {description}"}],
            )
            # Split reasoning (text before JSON) from the tool call JSON.
            # The prompt asks for one reasoning sentence, then JSON on the next line.
            stripped = _strip_fences(response)
            json_start = stripped.find("{")
            reasoning_text = stripped[:json_start].strip() if json_start > 0 else ""
            json_text = stripped[json_start:] if json_start >= 0 else stripped
            parsed = json.loads(json_text)
        except (json.JSONDecodeError, Exception) as exc:
            return {
                "action": description,
                "success": False,
                "error": str(exc),
                "llm_reasoning": response if "response" in dir() else "",
            }

        server = parsed.get("server")
        tool = parsed.get("tool")
        args = parsed.get("args", {})

        if not server or not tool:
            return {
                "action": description,
                "success": False,
                "error": "No tool mapped",
                "llm_reasoning": reasoning_text,
            }

        tool_result = await self.tool_call(server, tool, args)
        await self.write_context(f"result_{tool}", tool_result.data)
        return {
            "action": description,
            "server": server,
            "tool": tool,
            "success": tool_result.success,
            "data": tool_result.data,
            "error": tool_result.error,
            "llm_reasoning": reasoning_text,
        }
