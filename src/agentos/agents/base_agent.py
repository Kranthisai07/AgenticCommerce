"""
agents/base_agent.py — Abstract base class for all agents.

Every agent in AgentOS inherits from BaseAgent.
Agents are NOT aware of each other — they only know the kernel interface.

Key design constraints:
- All tool access via self.tool_call() (routes through kernel + firewall)
- All memory access via self.read_context() / self.write_context()
- All inter-agent comms via self.send_message() / self.receive_message()
- LLM calls via self.llm() — wrapped for token tracking and error handling
"""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import structlog

from agentos.models.agent import AgentStatus, AgentType
from agentos.models.memory import MemoryContext
from agentos.models.message import Message, MessageType
from agentos.models.tool import ToolResult

if TYPE_CHECKING:
    from agentos.kernel.kernel import AgentKernel

logger = structlog.get_logger(__name__)


class BaseAgent(ABC):
    """
    Abstract base for all AgentOS agents.

    Subclasses implement run() with their specific logic.
    All interaction with the kernel happens through the provided methods.
    """

    agent_type: AgentType  # must be set by each subclass

    def __init__(self, agent_id: str, task_id: str, kernel: "AgentKernel") -> None:
        self.agent_id = agent_id
        self.task_id = task_id
        self._kernel = kernel
        self._log = logger.bind(agent_id=agent_id, agent_type=self.agent_type.value, task_id=task_id)

    @abstractmethod
    async def run(self, initial_payload: dict[str, Any]) -> dict[str, Any]:
        """
        Main execution loop. Called by the kernel scheduler.
        Must return a result dict when done, or raise on unrecoverable error.
        """
        ...

    # ── Tool access (always goes through kernel + firewall) ───────────────────

    async def tool_call(
        self, tool_server: str, tool_name: str, args: dict[str, Any]
    ) -> ToolResult:
        return await self._kernel.tool_call(
            agent_id=self.agent_id,
            tool_server=tool_server,
            tool_name=tool_name,
            args=args,
        )

    # ── Memory access ─────────────────────────────────────────────────────────

    async def read_context(self, query: str = "", include_l2: bool = True) -> MemoryContext:
        return await self._kernel.read_context(self.agent_id, query, include_l2)

    async def write_context(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        await self._kernel.write_context(self.agent_id, key, value, ttl_seconds)

    # ── Messaging ─────────────────────────────────────────────────────────────

    async def send_message(self, to_agent: str, msg_type: MessageType, payload: dict[str, Any]) -> bool:
        msg = Message(
            msg_type=msg_type,
            from_agent=self.agent_id,
            to_agent=to_agent,
            task_id=self.task_id,
            payload=payload,
        )
        return await self._kernel.send_message(msg)

    async def receive_message(self, timeout_s: float = 10.0) -> Message | None:
        return await self._kernel.receive_message(self.agent_id, timeout_s)

    # ── LLM wrapper — token tracking + structured error handling ─────────────

    async def llm(
        self,
        system: str,
        messages: list[dict[str, str]],
        model: str | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """
        Call the configured LLM. Tracks token usage in kernel metrics.
        Returns the assistant message text.
        """
        from agentos.config import settings

        start = time.perf_counter()
        record = self._kernel._process_table.get(self.agent_id)

        try:
            if settings.llm_provider == "anthropic":
                import anthropic
                client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)
                resp = await client.messages.create(
                    model=model or settings.default_model,
                    max_tokens=max_tokens or settings.max_tokens_per_call,
                    system=system,
                    messages=messages,
                )
                text = resp.content[0].text
                tokens = resp.usage.input_tokens + resp.usage.output_tokens
            else:
                import openai
                client = openai.AsyncOpenAI(api_key=settings.openai_api_key)
                resp = await client.chat.completions.create(
                    model=model or settings.default_model,
                    max_tokens=max_tokens or settings.max_tokens_per_call,
                    messages=[{"role": "system", "content": system}] + messages,
                )
                text = resp.choices[0].message.content or ""
                tokens = resp.usage.total_tokens if resp.usage else 0

            duration_ms = (time.perf_counter() - start) * 1000
            if record:
                record.metrics.llm_calls += 1
                record.metrics.llm_tokens_used += tokens

            from agentos.observability.events import EventType, KernelEvent
            await self._kernel._metrics.emit(KernelEvent(
                event_type=EventType.LLM_CALL_COMPLETE,
                task_id=self.task_id, agent_id=self.agent_id,
                duration_ms=duration_ms,
                metadata={"tokens_used": tokens, "model": model or settings.default_model},
            ))
            return text

        except Exception as exc:
            duration_ms = (time.perf_counter() - start) * 1000
            from agentos.observability.events import EventType, KernelEvent
            await self._kernel._metrics.emit(KernelEvent(
                event_type=EventType.LLM_CALL_ERROR,
                task_id=self.task_id, agent_id=self.agent_id,
                duration_ms=duration_ms, success=False, error=str(exc),
            ))
            raise

    # ── Status management ─────────────────────────────────────────────────────

    def _set_status(self, status: AgentStatus) -> None:
        self._kernel._process_table.update_status(self.agent_id, status)

    def _set_running(self) -> None:
        import time as _time
        self._set_status(AgentStatus.RUNNING)
        record = self._kernel._process_table.get(self.agent_id)
        if record and record.started_at is None:
            record.started_at = _time.time()
