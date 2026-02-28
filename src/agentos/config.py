"""
config.py — All configuration via environment variables.

Single source of truth for every setting in AgentOS.
Load once at startup; pass the settings object everywhere via dependency injection.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── LLM ─────────────────────────────────────────────────────────────────
    llm_provider:           Literal["anthropic", "openai"] = "anthropic"
    anthropic_api_key:      str  = Field(default="", alias="ANTHROPIC_API_KEY")
    openai_api_key:         str  = Field(default="", alias="OPENAI_API_KEY")
    default_model:          str  = "claude-3-5-haiku-20241022"   # cheap for dev
    planning_model:         str  = "claude-3-5-sonnet-20241022"  # stronger for planning
    max_tokens_per_call:    int  = 2048
    max_tokens_per_task:    int  = 50_000    # kill-switch: total tokens per task

    # ── Paths ────────────────────────────────────────────────────────────────
    data_dir:               Path = Path("data")
    sandbox_dir:            Path = Path("data/sandbox")
    cold_dir:               Path = Path("data/cold")
    db_path:                Path = Path("data/db/agentos.db")
    vector_dir:             Path = Path("data/vector")
    policies_dir:           Path = Path("policies")

    # ── Memory tiers ─────────────────────────────────────────────────────────
    l1_max_entries:         int  = 50
    l1_default_ttl_seconds: int  = 3600
    l2_collection_prefix:   str  = "agentos"
    l2_top_k:               int  = 5
    l2_min_similarity:      float = 0.65
    l3_archive_after_days:  int  = 90
    embedding_model:        str  = "all-MiniLM-L6-v2"   # local, no API cost

    # ── Kernel ───────────────────────────────────────────────────────────────
    kernel_scheduler_interval_ms: int = 100
    agent_message_timeout_s:      int = 30
    agent_tool_timeout_s:         int = 30
    max_agents_per_task:          int = 10

    # ── Firewall ─────────────────────────────────────────────────────────────
    firewall_enabled:       bool = True
    http_request_timeout_s: int  = 10
    http_max_response_kb:   int  = 1024

    # ── API ──────────────────────────────────────────────────────────────────
    api_host:               str  = "0.0.0.0"
    api_port:               int  = 8000
    api_reload:             bool = False
    cors_origins:           list[str] = ["http://localhost:3000", "http://localhost:5173"]

    # ── Observability ─────────────────────────────────────────────────────────
    log_level:              Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    metrics_flush_interval_s: int = 5

    def ensure_dirs(self) -> None:
        """Create all data directories on startup."""
        for d in [self.data_dir, self.sandbox_dir, self.cold_dir,
                  self.db_path.parent, self.vector_dir]:
            d.mkdir(parents=True, exist_ok=True)


# Module-level singleton — import this everywhere
settings = Settings()
