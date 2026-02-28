"""tests/conftest.py — Shared pytest fixtures."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from agentos.config import Settings
from agentos.firewall.firewall import ToolFirewall
from agentos.kernel.kernel import AgentKernel
from agentos.memory.l1_buffer import L1Buffer


@pytest.fixture
def tmp_settings(tmp_path: Path) -> Settings:
    """Settings pointed at a temp directory — no side effects."""
    return Settings(
        data_dir=tmp_path / "data",
        sandbox_dir=tmp_path / "data/sandbox",
        cold_dir=tmp_path / "data/cold",
        db_path=tmp_path / "data/db/test.db",
        vector_dir=tmp_path / "data/vector",
        policies_dir=Path("policies"),
        firewall_enabled=True,
        llm_provider="anthropic",
        anthropic_api_key="test-key",
    )


@pytest.fixture
def l1_buffer() -> L1Buffer:
    return L1Buffer(max_entries=10, default_ttl_s=3600)


@pytest.fixture
def firewall(tmp_settings: Settings) -> ToolFirewall:
    fw = ToolFirewall(policies_dir=tmp_settings.policies_dir)
    fw.start()
    return fw
