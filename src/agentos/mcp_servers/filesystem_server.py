"""
mcp_servers/filesystem_server.py — Sandboxed filesystem MCP server.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastmcp import FastMCP

from agentos.mcp_servers.base_server import resolve_sandbox_path


def create_filesystem_server(sandbox_root: Path) -> FastMCP:
    mcp = FastMCP("filesystem")
    sandbox_root.mkdir(parents=True, exist_ok=True)

    @mcp.tool
    def read_file(path: str) -> str:
        resolved = resolve_sandbox_path(path, sandbox_root)
        if not resolved.exists():
            raise FileNotFoundError(f"File not found: {path!r}")
        if not resolved.is_file():
            raise IsADirectoryError(f"Path is a directory: {path!r}")
        return resolved.read_text(encoding="utf-8")

    @mcp.tool
    def write_file(path: str, content: str) -> str:
        resolved = resolve_sandbox_path(path, sandbox_root)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_text(content, encoding="utf-8")
        return f"Written {len(content)} bytes to {path!r}"

    @mcp.tool
    def list_directory(path: str) -> str:
        resolved = resolve_sandbox_path(path, sandbox_root)
        if not resolved.exists():
            raise FileNotFoundError(f"Directory not found: {path!r}")
        if not resolved.is_dir():
            raise NotADirectoryError(f"Path is not a directory: {path!r}")
        entries = []
        for item in sorted(resolved.iterdir()):
            entries.append({
                "name": item.name,
                "type": "directory" if item.is_dir() else "file",
                "size": item.stat().st_size if item.is_file() else 0,
            })
        return json.dumps(entries)

    @mcp.tool
    def move_file(src: str, dst: str) -> str:
        src_resolved = resolve_sandbox_path(src, sandbox_root)
        dst_resolved = resolve_sandbox_path(dst, sandbox_root)
        if not src_resolved.exists():
            raise FileNotFoundError(f"Source not found: {src!r}")
        dst_resolved.parent.mkdir(parents=True, exist_ok=True)
        src_resolved.rename(dst_resolved)
        return f"Moved {src!r} to {dst!r}"

    @mcp.tool
    def delete_file(path: str) -> str:
        resolved = resolve_sandbox_path(path, sandbox_root)
        if not resolved.exists():
            raise FileNotFoundError(f"File not found: {path!r}")
        if not resolved.is_file():
            raise IsADirectoryError(f"Path is a directory: {path!r}")
        resolved.unlink()
        return f"Deleted {path!r}"

    return mcp
