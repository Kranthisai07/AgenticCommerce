"""
agents/reasoning_agent.py — LLM-powered reasoning agent.

Reads retrieved context from L1/L2, calls the LLM to synthesise a conclusion,
and writes the structured result back to L1.
"""

from __future__ import annotations

import json
from typing import Any

from agentos.agents.base_agent import BaseAgent
from agentos.models.agent import AgentStatus, AgentType

REASONING_SYSTEM_PROMPT = """You are the Reasoning Agent in AgentOS, an MCP-native multi-agent OS.
Your job is to analyse the provided context and produce a structured conclusion.

Respond ONLY with valid JSON in this format:
{
  "conclusion": "<your synthesised conclusion>",
  "confidence": <float 0.0-1.0>,
  "key_points": ["<point1>", "<point2>"],
  "recommendations": ["<action1>", "<action2>"]
}

Be concise. Base your conclusion strictly on the provided context."""


class ReasoningAgent(BaseAgent):
    agent_type = AgentType.REASONING

    async def run(self, initial_payload: dict[str, Any]) -> dict[str, Any]:
        self._set_running()
        task_description = initial_payload.get("description", "")
        self._log.info("reasoning_agent_started", task=task_description[:80])

        # ── Step 1: Read context from L1/L2 ──────────────────────────────────
        ctx = await self.read_context(query=task_description)
        context_text = ctx.to_prompt_context()

        # ── Step 2: LLM reasoning over retrieved context ──────────────────────
        user_msg = (
            f"Task: {task_description}\n\n"
            f"Available context:\n{context_text}\n\n"
            "Produce a structured conclusion."
        )
        try:
            response = await self.llm(
                system=REASONING_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_msg}],
            )
            result_data: dict[str, Any] = json.loads(response.strip())
        except json.JSONDecodeError:
            # LLM returned non-JSON — wrap the raw text
            result_data = {
                "conclusion": response.strip(),
                "confidence": 0.5,
                "key_points": [],
                "recommendations": [],
            }

        # ── Step 3: Write conclusion to L1 ────────────────────────────────────
        await self.write_context("conclusion", result_data)

        self._log.info(
            "reasoning_agent_done",
            confidence=result_data.get("confidence", 0),
        )
        self._set_status(AgentStatus.TERMINATED)
        return result_data
