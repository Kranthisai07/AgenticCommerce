"""
mcp_servers/logging_server.py — Observability MCP server wrapping MetricsCollector.

Tools:
  log_event(event, metadata?) — emit a KernelEvent through the metrics collector
"""

from __future__ import annotations

from fastmcp import FastMCP

from agentos.observability.events import EventType, KernelEvent
from agentos.observability.metrics import MetricsCollector


def create_logging_server(metrics: MetricsCollector) -> FastMCP:
    """Factory: create a logging FastMCP server backed by a shared MetricsCollector."""
    mcp = FastMCP("logging")

    @mcp.tool
    async def log_event(event: str, metadata: dict | None = None) -> str:
        """Emit a KernelEvent. event must be a valid EventType value string."""
        try:
            event_type = EventType(event)
        except ValueError:
            # Unknown event string — fall back to a generic type
            event_type = EventType.TOOL_CALL_COMPLETE
        await metrics.emit(KernelEvent(
            event_type=event_type,
            metadata=metadata or {},
        ))
        return f"Logged event {event!r}"

    return mcp
