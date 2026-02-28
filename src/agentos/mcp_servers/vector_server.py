"""
mcp_servers/vector_server.py — Vector memory MCP server wrapping L2VectorStore.

Tools:
  upsert_embedding(task_id, entry_id, text, metadata?) — embed and store
  search_similar(task_id, query, top_k?, min_similarity?) — semantic search
  collection_size(task_id)                              — count entries
"""

from __future__ import annotations

import json

from fastmcp import FastMCP

from agentos.memory.l2_vector import L2VectorStore


def create_vector_server(l2: L2VectorStore) -> FastMCP:
    """Factory: create a vector memory FastMCP server backed by a shared L2 store."""
    mcp = FastMCP("vector_memory")

    @mcp.tool
    async def upsert_embedding(
        task_id: str,
        entry_id: str,
        text: str,
        metadata: dict | None = None,
    ) -> str:
        """Embed text and store it under (task_id, entry_id). Upserts on conflict."""
        await l2.upsert(task_id, entry_id, text, metadata)
        return f"Upserted entry {entry_id!r} in task {task_id!r}"

    @mcp.tool
    async def search_similar(
        task_id: str,
        query: str,
        top_k: int | None = None,
        min_similarity: float | None = None,
    ) -> str:
        """Semantic search within a task's vector collection. Returns JSON list."""
        results = await l2.search(task_id, query, top_k, min_similarity)
        return json.dumps(results)

    @mcp.tool
    async def collection_size(task_id: str) -> int:
        """Return the number of embeddings stored for this task."""
        return await l2.collection_size(task_id)

    return mcp
