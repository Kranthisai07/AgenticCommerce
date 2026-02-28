"""
kernel/mcp_client.py — In-process MCP client bridge.

InProcessMCPClient wraps a FastMCP server instance and exposes the
call_tool(name, args) interface expected by AgentKernel._execute_mcp_call().

This keeps full MCP protocol semantics (JSON-serializable args/results) without
requiring a network socket, which is valid for an in-process MVP.
"""

from __future__ import annotations

from typing import Any

import structlog
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from agentos.models.tool import ToolResult

logger = structlog.get_logger(__name__)


class InProcessMCPClient:
    """
    Adapts a FastMCP server instance to the AgentKernel tool-call interface.

    Usage:
        server = create_filesystem_server(sandbox_root)
        client = InProcessMCPClient(server)
        result = await client.call_tool("read_file", {"path": "hello.txt"})
    """

    def __init__(self, server: FastMCP) -> None:
        self._server = server

    async def call_tool(self, name: str, args: dict[str, Any]) -> ToolResult:
        """
        Call a tool on the wrapped FastMCP server.

        Converts FastMCP ToolResult → AgentOS ToolResult.
        FastMCP ToolError is converted to a ToolResult.error (no exception raised).
        """
        try:
            mcp_result = await self._server.call_tool(name, arguments=args)

            # Prefer structured_content; fall back to joining text blocks.
            # FastMCP wraps simple return types as {"result": value}.
            if mcp_result.structured_content is not None:
                sc = mcp_result.structured_content
                # Unwrap {"result": value} produced for primitive return types
                if isinstance(sc, dict) and list(sc.keys()) == ["result"]:
                    data: Any = sc["result"]
                else:
                    data = sc
            else:
                data = " ".join(
                    block.text
                    for block in mcp_result.content
                    if hasattr(block, "text")
                )

            logger.debug("mcp_tool_ok", server=self._server.name, tool=name)
            return ToolResult.ok(data, tool_name=name)

        except ToolError as exc:
            logger.warning("mcp_tool_error", server=self._server.name, tool=name, error=str(exc))
            return ToolResult.from_error(str(exc), tool_name=name)
        except Exception as exc:
            logger.error("mcp_tool_unexpected", server=self._server.name, tool=name, error=str(exc))
            return ToolResult.from_error(f"Unexpected error in {name}: {exc}", tool_name=name)
