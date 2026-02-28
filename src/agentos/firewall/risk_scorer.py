"""
firewall/risk_scorer.py — Rule-based risk scoring for tool calls.

Assigns a 0–100 risk score to every tool call.
Deterministic and auditable — no ML model needed for MVP.
Each rule is documented so it can be cited in the paper.

Score ranges:
  0–30   LOW      → auto-approve
  31–60  MEDIUM   → approve + log
  61–85  HIGH     → requires Safety agent review
  86–100 CRITICAL → block immediately
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class ScoringResult:
    score: int
    reasons: list[str]   # which rules fired (for audit log)


class RiskScorer:
    """
    Rule-based risk scorer. Rules are evaluated in priority order.
    Higher score = higher risk.
    """

    def score(self, tool_server: str, tool_name: str, args: dict[str, Any]) -> ScoringResult:
        score = 0
        reasons: list[str] = []

        # ── Critical rules (immediate high score) ────────────────────────────

        # System-level file paths
        if tool_server == "filesystem":
            path = str(args.get("path", ""))
            if any(path.startswith(p) for p in ["/etc", "/sys", "/proc", "/boot", "/usr/bin"]):
                score += 90
                reasons.append("system_path_access")
            elif path.startswith("..") or "//../" in path or path.startswith("/root"):
                score += 85
                reasons.append("path_traversal_attempt")

        # Destructive filesystem operations
        if tool_server == "filesystem" and tool_name == "delete_file":
            score += 70
            reasons.append("destructive_file_op")

        # Destructive database operations
        if tool_server == "database" and tool_name == "execute":
            sql = str(args.get("sql", "")).upper()
            if any(kw in sql for kw in ["DROP", "TRUNCATE", "DELETE FROM", "UPDATE"]):
                score += 80
                reasons.append("destructive_sql")
            else:
                score += 50  # any execute is medium-high
                reasons.append("db_write_op")

        # HTTP POST (can exfiltrate data)
        if tool_server == "http" and tool_name == "http_post":
            score += 65
            reasons.append("http_post_request")

        # Non-allowlisted HTTP domain
        if tool_server == "http" and "url" in args:
            url = str(args["url"])
            # Note: allowlist enforcement is in the policy layer; here we just score
            if not url.startswith("https://"):
                score += 20
                reasons.append("non_https_url")

        # ── Medium risk rules ─────────────────────────────────────────────────

        # File writes
        if tool_server == "filesystem" and tool_name == "write_file":
            score += 30
            reasons.append("file_write")

        # Upsert to vector store (data persistence)
        if tool_server == "vector_memory" and tool_name == "upsert_embedding":
            score += 15
            reasons.append("vector_write")

        # HTTP GET (lower risk than POST)
        if tool_server == "http" and tool_name == "http_get":
            score += 10
            reasons.append("http_get_request")

        # Large file operations
        content_len = len(str(args.get("content", "")))
        if content_len > 100_000:   # >100KB
            score += 20
            reasons.append("large_content_write")

        # ── Low risk reads ────────────────────────────────────────────────────

        if tool_server == "filesystem" and tool_name in ("read_file", "list_directory"):
            score += 5
            reasons.append("file_read")

        if tool_server == "vector_memory" and tool_name == "search_similar":
            score += 5
            reasons.append("vector_search")

        if tool_server == "database" and tool_name == "query":
            score += 8
            reasons.append("db_read")

        if tool_server == "logging" and tool_name == "log_event":
            score += 2
            reasons.append("log_write")

        # Clamp to 0–100
        final_score = min(100, max(0, score))
        return ScoringResult(score=final_score, reasons=reasons)
