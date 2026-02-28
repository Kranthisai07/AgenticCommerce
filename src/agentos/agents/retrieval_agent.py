"""
agents/retrieval_agent.py — Context retrieval agent.

Fetches relevant context for a task by:
1. Searching L2 vector memory via the vector_memory MCP server
2. Optionally fetching web content via the http MCP server
3. Writing results to L1 for downstream agents
"""

from __future__ import annotations

import json
from typing import Any

from agentos.agents.base_agent import BaseAgent
from agentos.models.agent import AgentStatus, AgentType


class RetrievalAgent(BaseAgent):
    agent_type = AgentType.RETRIEVAL

    async def run(self, initial_payload: dict[str, Any]) -> dict[str, Any]:
        self._set_running()
        query = initial_payload.get("query", initial_payload.get("description", ""))
        self._log.info("retrieval_agent_started", query=query[:80])

        context_items: list[dict[str, Any]] = []

        # ── Step 1: Search L2 via vector_memory MCP ──────────────────────────
        if query:
            result = await self.tool_call("vector_memory", "search_similar", {
                "task_id": self.task_id,
                "query": query,
                "top_k": 5,
            })
            if result.success and result.data:
                try:
                    hits = (
                        json.loads(result.data)
                        if isinstance(result.data, str)
                        else result.data
                    )
                    if isinstance(hits, list):
                        context_items.extend(hits)
                except (json.JSONDecodeError, TypeError):
                    self._log.warning("retrieval_vector_parse_error", data=str(result.data)[:200])

        # ── Step 2: Optional web fetch via http MCP ───────────────────────────
        web_url = initial_payload.get("web_url")
        if web_url:
            http_result = await self.tool_call("http", "http_get", {"url": web_url})
            if http_result.success and http_result.data:
                context_items.append({
                    "source": "web",
                    "url": web_url,
                    "text": str(http_result.data)[:2000],
                    "similarity": 1.0,
                })

        # ── Step 3: Write results to L1 ───────────────────────────────────────
        await self.write_context("retrieved_context", context_items)
        await self.write_context("retrieval_query", query)

        self._log.info("retrieval_agent_done", context_items=len(context_items))
        self._set_status(AgentStatus.TERMINATED)
        return {
            "status": "ok",
            "query": query,
            "context_items": len(context_items),
        }
