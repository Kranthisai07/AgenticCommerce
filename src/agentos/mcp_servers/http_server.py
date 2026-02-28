"""
mcp_servers/http_server.py — HTTP client MCP server with domain allowlist.

Tools:
  http_get(url, headers?)         — GET request, capped at HTTP_MAX_RESPONSE_KB
  http_post(url, body, headers?)  — POST request, same caps

Only domains in HTTP_ALLOWED_DOMAINS are reachable. All others raise ValueError.
"""

from __future__ import annotations

import json
from urllib.parse import urlparse

import httpx
from fastmcp import FastMCP

# Compile-time domain allowlist — extend as needed for real deployments
HTTP_ALLOWED_DOMAINS: frozenset[str] = frozenset([
    "api.github.com",
    "httpbin.org",
    "jsonplaceholder.typicode.com",
    "api.openai.com",
    "api.anthropic.com",
    "raw.githubusercontent.com",
])


def _check_domain(url: str) -> None:
    parsed = urlparse(url)
    domain = parsed.netloc.lower().split(":")[0]  # strip port
    if domain not in HTTP_ALLOWED_DOMAINS:
        raise ValueError(
            f"Domain {domain!r} is not in the HTTP allowlist. "
            f"Allowed: {sorted(HTTP_ALLOWED_DOMAINS)}"
        )


def create_http_server(timeout_s: int = 10, max_response_kb: int = 1024) -> FastMCP:
    """Factory: create a configured HTTP FastMCP server."""
    mcp = FastMCP("http")
    max_bytes = max_response_kb * 1024

    @mcp.tool
    async def http_get(url: str, headers: dict | None = None) -> str:
        """HTTP GET to an allowlisted domain. Returns response body (capped)."""
        _check_domain(url)
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            resp = await client.get(url, headers=headers or {})
            resp.raise_for_status()
            content = resp.text
            if len(content) > max_bytes:
                content = content[:max_bytes] + "\n...[response truncated]"
            return content

    @mcp.tool
    async def http_post(url: str, body: str, headers: dict | None = None) -> str:
        """HTTP POST to an allowlisted domain. Returns JSON {status, body} (capped)."""
        _check_domain(url)
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            resp = await client.post(url, content=body, headers=headers or {})
            content = resp.text
            if len(content) > max_bytes:
                content = content[:max_bytes] + "\n...[response truncated]"
            return json.dumps({"status": resp.status_code, "body": content})

    return mcp
