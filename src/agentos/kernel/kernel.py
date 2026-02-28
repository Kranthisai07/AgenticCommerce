"""
kernel/kernel.py — The AgentKernel: central coordinator of the entire system.

THE most important file in the codebase. Read this before anything else.

The kernel is the OS. Everything else is a resource or a consumer.

Responsibilities:
  - Agent lifecycle (create, start, terminate)
  - All tool calls (the ONLY path to tools goes through here)
  - Inter-agent messaging (routed through message_bus)
  - Memory context routing (L1→L2→L3 read path)
  - Firewall enforcement (every tool call is checked)
  - Metrics emission (every operation is logged)

What the kernel does NOT do:
  - Run LLM inference (agents do that)
  - Know about business logic (agents do that)
  - Store data directly (memory tiers do that)
"""

from __future__ import annotations

import asyncio
import time
import uuid
from pathlib import Path
from typing import Any

import structlog

from agentos.config import Settings
from agentos.firewall.firewall import ToolFirewall
from agentos.kernel.message_bus import MessageBus
from agentos.kernel.process_table import ProcessTable
from agentos.memory.l1_buffer import L1Buffer
from agentos.memory.l2_vector import L2VectorStore
from agentos.memory.l3_structured import L3StructuredStore
from agentos.models.agent import AgentRecord, AgentStatus, AgentType
from agentos.models.memory import MemoryContext, MemoryTier
from agentos.models.message import Message, MessageType
from agentos.models.tool import FirewallVerdict, ToolCallRecord, ToolResult
from agentos.observability.events import EventType, KernelEvent
from agentos.observability.metrics import MetricsCollector

logger = structlog.get_logger(__name__)


class AgentKernel:
    """
    The AgentOS kernel.

    Usage:
        kernel = AgentKernel(settings)
        await kernel.start()
        agent_id = await kernel.create_agent(AgentType.PLANNING, task_id="t1")
        result = await kernel.tool_call(agent_id, "filesystem", "read_file", {"path": "/sandbox/f.txt"})
        await kernel.stop()
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._process_table = ProcessTable()
        self._message_bus = MessageBus(message_timeout_s=settings.agent_message_timeout_s)
        self._firewall = ToolFirewall(
            policies_dir=settings.policies_dir,
            enabled=settings.firewall_enabled,
        )
        self._l2 = L2VectorStore(
            persist_dir=settings.vector_dir,
            collection_prefix=settings.l2_collection_prefix,
            embedding_model=settings.embedding_model,
            top_k=settings.l2_top_k,
            min_similarity=settings.l2_min_similarity,
        )
        self._l3 = L3StructuredStore(db_path=settings.db_path)
        self._metrics = MetricsCollector(
            db_path=settings.db_path.parent / "metrics.db",
            flush_interval_s=settings.metrics_flush_interval_s,
        )

        # MCP clients — populated during start() when MCP servers are launched
        self._mcp_clients: dict[str, Any] = {}

        # L1 buffers — one per agent_id, created alongside each agent
        self._l1_buffers: dict[str, L1Buffer] = {}

        # Pending Safety approvals — execution_agent waits on these
        self._pending_approvals: dict[str, asyncio.Future[bool]] = {}

        self._running = False

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    async def start(self) -> None:
        """Start all kernel subsystems. Call before using the kernel."""
        self._settings.ensure_dirs()
        await self._metrics.start()
        await self._l2.start()
        await self._l3.start()
        self._firewall.start()
        self._register_mcp_servers()
        self._running = True
        await self._metrics.emit(KernelEvent(event_type=EventType.KERNEL_START))
        logger.info("kernel_started")

    def _register_mcp_servers(self) -> None:
        """Instantiate all FastMCP servers and register InProcessMCPClient wrappers."""
        from agentos.kernel.mcp_client import InProcessMCPClient
        from agentos.mcp_servers.database_server import create_database_server
        from agentos.mcp_servers.filesystem_server import create_filesystem_server
        from agentos.mcp_servers.http_server import create_http_server
        from agentos.mcp_servers.logging_server import create_logging_server
        from agentos.mcp_servers.vector_server import create_vector_server

        servers = {
            "filesystem":    create_filesystem_server(self._settings.sandbox_dir),
            "http":          create_http_server(
                                 self._settings.http_request_timeout_s,
                                 self._settings.http_max_response_kb,
                             ),
            "vector_memory": create_vector_server(self._l2),
            "database":      create_database_server(self._l3),
            "logging":       create_logging_server(self._metrics),
        }
        for name, server in servers.items():
            self.register_mcp_client(name, InProcessMCPClient(server))

    async def stop(self) -> None:
        """Graceful shutdown. Terminate all agents, flush metrics."""
        self._running = False
        for agent_id in list(self._process_table._table.keys()):
            await self.terminate_agent(agent_id)
        await self._l2.stop()
        await self._l3.stop()
        await self._metrics.stop()
        await self._metrics.emit(KernelEvent(event_type=EventType.KERNEL_STOP))
        logger.info("kernel_stopped")

    # ── Agent lifecycle ───────────────────────────────────────────────────────

    async def create_agent(
        self,
        agent_type: AgentType,
        task_id: str,
        agent_id: str | None = None,
    ) -> AgentRecord:
        """
        Register a new agent in the process table.
        Creates its L1 buffer and message inbox.
        Does NOT start execution — call start_agent() for that.
        """
        record = self._process_table.create(agent_type, task_id, agent_id)

        # Create L1 buffer for this agent
        self._l1_buffers[record.agent_id] = L1Buffer(
            max_entries=self._settings.l1_max_entries,
            default_ttl_s=self._settings.l1_default_ttl_seconds,
        )

        # Register message inbox
        self._message_bus.register(record.agent_id)

        await self._metrics.emit(KernelEvent(
            event_type=EventType.AGENT_SPAWN,
            task_id=task_id,
            agent_id=record.agent_id,
            metadata={"agent_type": agent_type.value},
        ))
        return record

    async def terminate_agent(self, agent_id: str) -> None:
        record = self._process_table.get(agent_id)
        if record is None:
            return
        self._process_table.terminate(agent_id)
        self._message_bus.deregister(agent_id)

        # Promote L1 to L2 before clearing
        await self._promote_l1_to_l2(agent_id, record.task_id)

        if agent_id in self._l1_buffers:
            del self._l1_buffers[agent_id]

        await self._metrics.emit(KernelEvent(
            event_type=EventType.AGENT_TERMINATE,
            task_id=record.task_id,
            agent_id=agent_id,
        ))

    async def make_agent(
        self,
        agent_type: AgentType,
        task_id: str,
    ) -> tuple[AgentRecord, Any]:
        """
        Create an agent record in the process table AND return an instantiated
        agent object ready to run.  Callers should then launch agent.run() via
        asyncio.create_task().

        Returns (record, agent_instance).
        """
        from agentos.agents.execution_agent import ExecutionAgent
        from agentos.agents.planning_agent import PlanningAgent
        from agentos.agents.reasoning_agent import ReasoningAgent
        from agentos.agents.retrieval_agent import RetrievalAgent
        from agentos.agents.safety_agent import SafetyAgent

        _AGENT_CLASSES = {
            AgentType.PLANNING:   PlanningAgent,
            AgentType.SAFETY:     SafetyAgent,
            AgentType.RETRIEVAL:  RetrievalAgent,
            AgentType.REASONING:  ReasoningAgent,
            AgentType.EXECUTION:  ExecutionAgent,
        }
        record = await self.create_agent(agent_type, task_id)
        AgentClass = _AGENT_CLASSES[agent_type]
        agent = AgentClass(agent_id=record.agent_id, task_id=task_id, kernel=self)
        return record, agent

    # ── Tool calls — THE CRITICAL PATH ──────────────────────────────────────

    async def tool_call(
        self,
        agent_id: str,
        tool_server: str,
        tool_name: str,
        args: dict[str, Any],
    ) -> ToolResult:
        """
        THE ONLY way agents access tools.
        Flow: firewall check → MCP call → audit log → metrics → return result
        """
        record = self._process_table.get_or_raise(agent_id)
        start_ts = time.perf_counter()
        call_id = str(uuid.uuid4())

        await self._metrics.emit(KernelEvent(
            event_type=EventType.TOOL_CALL_START,
            task_id=record.task_id,
            agent_id=agent_id,
            metadata={"tool_server": tool_server, "tool_name": tool_name, "call_id": call_id},
        ))

        # ── Firewall check ────────────────────────────────────────────────────
        decision = self._firewall.check(
            agent_id=agent_id,
            agent_type=record.agent_type.value,
            tool_server=tool_server,
            tool_name=tool_name,
            args=args,
        )

        firewall_event = {
            FirewallVerdict.APPROVE:  EventType.FIREWALL_APPROVE,
            FirewallVerdict.BLOCK:    EventType.FIREWALL_BLOCK,
            FirewallVerdict.PENDING:  EventType.FIREWALL_PENDING,
        }[decision.verdict]

        await self._metrics.emit(KernelEvent(
            event_type=firewall_event,
            task_id=record.task_id,
            agent_id=agent_id,
            metadata={
                "tool_server": tool_server, "tool_name": tool_name,
                "risk_score": decision.risk_score, "reason": decision.reason,
            },
        ))

        record.metrics.tool_calls_total += 1

        if decision.verdict == FirewallVerdict.BLOCK:
            record.metrics.tool_calls_blocked += 1
            result = ToolResult.from_error(
                f"Blocked by firewall: {decision.reason}",
                tool_name=tool_name,
            )
        elif decision.verdict == FirewallVerdict.PENDING:
            # Route to Safety agent for review
            approved = await self._request_safety_approval(
                agent_id=agent_id,
                task_id=record.task_id,
                tool_server=tool_server,
                tool_name=tool_name,
                args=args,
                risk_score=decision.risk_score,
            )
            if approved:
                result = await self._execute_mcp_call(tool_server, tool_name, args)
            else:
                record.metrics.tool_calls_blocked += 1
                result = ToolResult.from_error("Denied by Safety agent review", tool_name=tool_name)
        else:
            # Approved — execute the MCP call
            result = await self._execute_mcp_call(tool_server, tool_name, args)

        # ── Audit trail (L3) ──────────────────────────────────────────────────
        duration_ms = (time.perf_counter() - start_ts) * 1000
        result.duration_ms = duration_ms

        audit_record = ToolCallRecord(
            call_id=call_id,
            task_id=record.task_id,
            agent_id=agent_id,
            agent_type=record.agent_type.value,
            tool_name=tool_name,
            tool_server=tool_server,
            args={k: v for k, v in args.items() if k != "content"},  # don't log large content
            firewall_score=decision.risk_score,
            firewall_verdict=decision.verdict.value,
            result_success=result.success,
            result_error=result.error,
            duration_ms=duration_ms,
        )
        record.tool_calls.append(audit_record)

        # Async write to L3 (don't await — non-blocking)
        asyncio.create_task(self._l3.write_tool_audit(audit_record.to_dict()))

        event_type = EventType.TOOL_CALL_COMPLETE if result.success else EventType.TOOL_CALL_ERROR
        await self._metrics.emit(KernelEvent(
            event_type=event_type,
            task_id=record.task_id,
            agent_id=agent_id,
            duration_ms=duration_ms,
            success=result.success,
            error=result.error,
            metadata={"tool_server": tool_server, "tool_name": tool_name,
                      "risk_score": decision.risk_score},
        ))
        return result

    # ── Memory access ─────────────────────────────────────────────────────────

    async def read_context(
        self,
        agent_id: str,
        query: str,
        include_l2: bool = True,
    ) -> MemoryContext:
        """
        Read memory context for an agent. Checks L1 first, then L2 on miss.
        This is the ContextRouter logic inline — simple for MVP.
        """
        record = self._process_table.get_or_raise(agent_id)
        ctx = MemoryContext(query=query, agent_id=agent_id, task_id=record.task_id)
        l1 = self._l1_buffers.get(agent_id)

        # L1 check
        if l1:
            all_l1 = l1.read_all()
            if all_l1:
                ctx.l1_results = all_l1
                ctx.l1_hit = True
                ctx.tiers_consulted.append(MemoryTier.L1)
                record.metrics.l1_reads += 1
                await self._metrics.emit(KernelEvent(
                    event_type=EventType.MEMORY_L1_READ,
                    task_id=record.task_id, agent_id=agent_id,
                ))

        # L2 semantic search on cache miss or explicit include
        if include_l2 and query:
            l2_results = await self._l2.search(record.task_id, query)
            if l2_results:
                ctx.l2_results = l2_results
                ctx.l2_hit = True
                ctx.tiers_consulted.append(MemoryTier.L2)
                record.metrics.l2_reads += 1
                await self._metrics.emit(KernelEvent(
                    event_type=EventType.MEMORY_L2_READ,
                    task_id=record.task_id, agent_id=agent_id,
                    metadata={"hits": len(l2_results), "query": query[:80]},
                ))
            else:
                await self._metrics.emit(KernelEvent(
                    event_type=EventType.MEMORY_L1_MISS,
                    task_id=record.task_id, agent_id=agent_id,
                ))
        return ctx

    async def write_context(
        self,
        agent_id: str,
        key: str,
        value: Any,
        ttl_seconds: int | None = None,
    ) -> None:
        """Write a value to the agent's L1 buffer."""
        record = self._process_table.get_or_raise(agent_id)
        l1 = self._l1_buffers.get(agent_id)
        if l1:
            l1.write(key, value, ttl_seconds)
            record.metrics.l1_writes += 1
            await self._metrics.emit(KernelEvent(
                event_type=EventType.MEMORY_L1_WRITE,
                task_id=record.task_id, agent_id=agent_id,
                metadata={"key": key},
            ))

    # ── Inter-agent messaging ─────────────────────────────────────────────────

    async def send_message(self, msg: Message) -> bool:
        record = self._process_table.get(msg.from_agent)
        if record:
            record.metrics.messages_sent += 1
        success = await self._message_bus.route(msg)
        if success:
            dest = self._process_table.get(msg.to_agent)
            if dest:
                dest.metrics.messages_received += 1
        await self._metrics.emit(KernelEvent(
            event_type=EventType.AGENT_MESSAGE_SENT,
            task_id=msg.task_id,
            agent_id=msg.from_agent,
            success=success,
            metadata={"to": msg.to_agent, "msg_type": msg.msg_type.value},
        ))
        return success

    async def receive_message(self, agent_id: str, timeout_s: float | None = None) -> Message | None:
        return await self._message_bus.receive(agent_id, timeout_s)

    # ── Internal helpers ──────────────────────────────────────────────────────

    async def _execute_mcp_call(
        self, tool_server: str, tool_name: str, args: dict[str, Any]
    ) -> ToolResult:
        """
        Execute the actual MCP tool call.
        In production: uses self._mcp_clients[tool_server].call_tool(tool_name, args)
        In MVP bootstrap: falls back to direct Python call if MCP client not registered.
        """
        client = self._mcp_clients.get(tool_server)
        if client is None:
            # Direct Python fallback — only for tools that haven't been MCP-wrapped yet
            return ToolResult.from_error(
                f"No MCP client registered for tool server '{tool_server}'. "
                "Register via kernel.register_mcp_client().",
                tool_name=tool_name,
            )
        try:
            result = await asyncio.wait_for(
                client.call_tool(tool_name, args),
                timeout=self._settings.agent_tool_timeout_s,
            )
            return result
        except asyncio.TimeoutError:
            return ToolResult.from_error(f"Tool call timed out after {self._settings.agent_tool_timeout_s}s")
        except Exception as exc:
            return ToolResult.from_error(str(exc), tool_name=tool_name)

    def register_mcp_client(self, server_name: str, client: Any) -> None:
        """Register an MCP client. Called during startup for each tool server."""
        self._mcp_clients[server_name] = client
        logger.info("mcp_client_registered", server=server_name)

    async def _request_safety_approval(
        self,
        agent_id: str,
        task_id: str,
        tool_server: str,
        tool_name: str,
        args: dict[str, Any],
        risk_score: int,
    ) -> bool:
        """
        Send an APPROVAL_REQUEST to the Safety agent and wait for response.
        Returns True if approved, False if denied or timeout.
        """
        # Find the Safety agent for this task
        safety_agents = [
            r for r in self._process_table.get_by_task(task_id)
            if r.agent_type == AgentType.SAFETY and r.status != AgentStatus.TERMINATED
        ]
        if not safety_agents:
            logger.warning("no_safety_agent_for_approval", task_id=task_id)
            return False   # Deny if no safety agent available

        safety_id = safety_agents[0].agent_id
        approval_id = str(uuid.uuid4())
        future: asyncio.Future[bool] = asyncio.get_event_loop().create_future()
        self._pending_approvals[approval_id] = future

        await self.send_message(Message(
            msg_type=MessageType.APPROVAL_REQUEST,
            from_agent=agent_id,
            to_agent=safety_id,
            task_id=task_id,
            payload={
                "approval_id": approval_id,
                "tool_server": tool_server,
                "tool_name": tool_name,
                "args": args,
                "risk_score": risk_score,
            },
        ))

        try:
            approved = await asyncio.wait_for(future, timeout=self._settings.agent_message_timeout_s)
            return approved
        except asyncio.TimeoutError:
            logger.warning("safety_approval_timeout", approval_id=approval_id)
            self._pending_approvals.pop(approval_id, None)
            return False

    async def resolve_approval(self, approval_id: str, approved: bool) -> None:
        """Called by the Safety agent to resolve a pending approval."""
        future = self._pending_approvals.pop(approval_id, None)
        if future and not future.done():
            future.set_result(approved)

    async def _promote_l1_to_l2(self, agent_id: str, task_id: str) -> None:
        """Promote all L1 entries to L2 vector store on agent termination."""
        l1 = self._l1_buffers.get(agent_id)
        if not l1:
            return
        entries = l1.clear()
        if not entries:
            return
        for entry in entries:
            text = str(entry.value)[:2000]  # cap length for embedding
            if len(text) < 10:
                continue  # skip trivially short entries
            await self._l2.upsert(
                task_id=task_id,
                entry_id=f"{agent_id}_{entry.key}",
                text=text,
                metadata={"agent_id": agent_id, "key": entry.key, "written_at": entry.written_at},
            )
        await self._metrics.emit(KernelEvent(
            event_type=EventType.MEMORY_PROMOTE,
            task_id=task_id, agent_id=agent_id,
            metadata={"entries_promoted": len(entries), "from": "l1", "to": "l2"},
        ))

    # ── Introspection ─────────────────────────────────────────────────────────

    @property
    def is_running(self) -> bool:
        return self._running

    def get_process_table(self) -> list[dict[str, Any]]:
        return self._process_table.list_all()

    def get_firewall_stats(self) -> dict:
        return self._firewall.stats

    def get_message_bus_stats(self) -> dict:
        return self._message_bus.stats

    async def get_task_metrics(self, task_id: str) -> dict:
        await self._metrics._flush_to_db()  # ensure buffered events are written before querying
        return await self._metrics.task_summary(task_id)

    @property
    def l3(self) -> L3StructuredStore:
        """Expose L3 for direct access by the kernel (task creation, etc.)."""
        return self._l3
