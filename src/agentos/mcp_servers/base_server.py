"""
mcp_servers/base_server.py — Shared utilities for all MCP servers.

Imported by every other MCP server module.
"""

from __future__ import annotations

from pathlib import Path


def resolve_sandbox_path(path: str, sandbox_root: Path) -> Path:
    """
    Resolve a path within the sandbox root directory.

    Raises ValueError if the resolved path escapes the sandbox (traversal attack).
    Always use this before any filesystem operation inside an MCP server.
    """
    sandbox_root = sandbox_root.resolve()
    # Strip leading slashes/dots so callers can use relative paths naturally
    resolved = (sandbox_root / path).resolve()
    if not str(resolved).startswith(str(sandbox_root)):
        raise ValueError(
            f"Path traversal detected: {path!r} resolves outside sandbox "
            f"({sandbox_root})"
        )
    return resolved
