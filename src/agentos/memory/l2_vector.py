"""
memory/l2_vector.py — Episodic vector store backed by ChromaDB (L2 memory tier).

Accessed via the Vector MCP Server (not directly by agents).
Each task gets its own ChromaDB collection for full isolation.

Key design:
- task_id namespacing prevents cross-task contamination
- Uses sentence-transformers locally — no embedding API cost
- Async wrapper around the synchronous ChromaDB client
"""

from __future__ import annotations

import asyncio
from functools import partial
from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


class L2VectorStore:
    """
    Async wrapper around ChromaDB for episodic semantic memory.

    Collections are namespaced: f"{collection_prefix}_{task_id}"
    This ensures one task cannot accidentally retrieve another task's memories.
    """

    def __init__(
        self,
        persist_dir: Path,
        collection_prefix: str = "agentos",
        embedding_model: str = "all-MiniLM-L6-v2",
        top_k: int = 5,
        min_similarity: float = 0.65,
    ) -> None:
        self._persist_dir = persist_dir
        self._prefix = collection_prefix
        self._embedding_model_name = embedding_model
        self._top_k = top_k
        self._min_similarity = min_similarity
        self._client: Any = None
        self._embedding_fn: Any = None
        self._loop: asyncio.AbstractEventLoop | None = None

    async def start(self) -> None:
        """Initialize ChromaDB and embedding model. Call once at startup."""
        import chromadb
        from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

        self._persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self._persist_dir))
        self._embedding_fn = SentenceTransformerEmbeddingFunction(
            model_name=self._embedding_model_name
        )
        self._loop = asyncio.get_event_loop()
        logger.info("l2_vector_started", model=self._embedding_model_name)

    async def stop(self) -> None:
        logger.info("l2_vector_stopped")

    def _collection_name(self, task_id: str) -> str:
        # ChromaDB collection names must be 3-63 chars, alphanumeric + underscore/hyphen
        safe = task_id.replace("-", "_")[:40]
        return f"{self._prefix}_{safe}"

    def _get_or_create_collection(self, task_id: str):
        assert self._client and self._embedding_fn
        return self._client.get_or_create_collection(
            name=self._collection_name(task_id),
            embedding_function=self._embedding_fn,
            metadata={"task_id": task_id},
        )

    async def _run_sync(self, fn, *args, **kwargs):
        """Run a synchronous ChromaDB call in a thread pool."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, partial(fn, *args, **kwargs))

    async def upsert(
        self,
        task_id: str,
        entry_id: str,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Embed and store a text entry. Upsert = insert or update."""
        collection = await self._run_sync(self._get_or_create_collection, task_id)
        await self._run_sync(
            collection.upsert,
            ids=[entry_id],
            documents=[text],
            metadatas=[metadata or {}],
        )
        logger.debug("l2_upsert", task_id=task_id, entry_id=entry_id)

    async def search(
        self,
        task_id: str,
        query: str,
        top_k: int | None = None,
        min_similarity: float | None = None,
    ) -> list[dict[str, Any]]:
        """Semantic search within a task's collection."""
        k = top_k or self._top_k
        min_sim = min_similarity or self._min_similarity

        try:
            collection = await self._run_sync(self._get_or_create_collection, task_id)
            results = await self._run_sync(
                collection.query,
                query_texts=[query],
                n_results=k,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as e:
            logger.warning("l2_search_error", task_id=task_id, error=str(e))
            return []

        hits = []
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        for doc, meta, dist in zip(docs, metas, dists):
            # ChromaDB returns L2 distance; convert to similarity (1 - normalized)
            # For cosine distance (default): similarity = 1 - distance
            similarity = 1.0 - dist
            if similarity >= min_sim:
                hits.append({
                    "text": doc,
                    "metadata": meta,
                    "similarity": round(similarity, 4),
                })

        logger.debug("l2_search", task_id=task_id, query=query[:50], hits=len(hits))
        return hits

    async def delete(self, task_id: str, entry_id: str) -> None:
        collection = await self._run_sync(self._get_or_create_collection, task_id)
        await self._run_sync(collection.delete, ids=[entry_id])

    async def collection_size(self, task_id: str) -> int:
        try:
            collection = await self._run_sync(self._get_or_create_collection, task_id)
            return await self._run_sync(collection.count)
        except Exception:
            return 0

    async def delete_collection(self, task_id: str) -> None:
        """Delete an entire task's collection (used by L4 archival)."""
        try:
            await self._run_sync(
                self._client.delete_collection,
                self._collection_name(task_id),
            )
        except Exception as e:
            logger.warning("l2_delete_collection_error", task_id=task_id, error=str(e))
