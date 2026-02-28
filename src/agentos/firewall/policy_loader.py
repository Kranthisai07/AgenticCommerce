"""
firewall/policy_loader.py — Loads and caches per-agent YAML policies.

Each agent type has a corresponding YAML file in /policies/.
Policies are loaded at kernel startup and cached in memory.
Hot-reload is supported (call reload() to pick up changes without restart).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import structlog
import yaml

logger = structlog.get_logger(__name__)

# Default policy applied when no YAML file exists for an agent type.
# DENY-by-default: safer than allow-by-default.
DEFAULT_POLICY: dict[str, Any] = {
    "agent_type": "unknown",
    "allowed_tools": {},
    "blocked_tools": ["*"],       # block everything
    "rate_limits": {},
}


class AgentPolicy:
    """Parsed and validated policy for a single agent type."""

    def __init__(self, raw: dict[str, Any]) -> None:
        self._raw = raw
        self.agent_type: str = raw.get("agent_type", "unknown")
        self.allowed_tools: dict[str, Any] = raw.get("allowed_tools", {})
        self.blocked_tools: list[str] = raw.get("blocked_tools", [])
        self.rate_limits: dict[str, int] = raw.get("rate_limits", {})
        self._loaded_at: float = time.time()

    def is_tool_allowed(self, tool_server: str, tool_name: str) -> bool:
        """Check if tool_name on tool_server is in the allowlist."""
        # Explicit block list wins
        if tool_name in self.blocked_tools or "*" in self.blocked_tools:
            return False
        # Must be in allowed_tools dict
        server_config = self.allowed_tools.get(tool_server)
        if server_config is None:
            return False
        if isinstance(server_config, list):
            return tool_name in server_config
        if isinstance(server_config, dict):
            allowed = server_config.get("tools", [])
            return tool_name in allowed
        return False

    def get_tool_config(self, tool_server: str) -> dict[str, Any]:
        """Return server-specific config (e.g., allowed_paths, allowed_domains)."""
        cfg = self.allowed_tools.get(tool_server, {})
        return cfg if isinstance(cfg, dict) else {}

    def get_rate_limit(self, limit_key: str) -> int | None:
        return self.rate_limits.get(limit_key)

    def age_seconds(self) -> float:
        return time.time() - self._loaded_at


class PolicyLoader:
    """Loads policies from YAML files and caches them."""

    def __init__(self, policies_dir: Path) -> None:
        self._dir = policies_dir
        self._cache: dict[str, AgentPolicy] = {}

    def load_all(self) -> None:
        """Load all YAML policies from the policies directory."""
        if not self._dir.exists():
            logger.warning("policies_dir_not_found", path=str(self._dir))
            return
        for path in self._dir.glob("*.yaml"):
            agent_type = path.stem.replace("_agent", "")  # "planning_agent.yaml" → "planning"
            self._load_file(agent_type, path)
        logger.info("policies_loaded", count=len(self._cache), types=list(self._cache.keys()))

    def _load_file(self, agent_type: str, path: Path) -> AgentPolicy:
        with open(path) as f:
            raw = yaml.safe_load(f)
        policy = AgentPolicy(raw)
        self._cache[agent_type] = policy
        logger.debug("policy_loaded", agent_type=agent_type, path=str(path))
        return policy

    def get(self, agent_type: str) -> AgentPolicy:
        """Return policy for agent_type, falling back to default deny."""
        if agent_type in self._cache:
            return self._cache[agent_type]
        logger.warning("no_policy_found", agent_type=agent_type, action="default_deny")
        return AgentPolicy(DEFAULT_POLICY)

    def reload(self) -> None:
        """Hot-reload all policies from disk."""
        self._cache.clear()
        self.load_all()
