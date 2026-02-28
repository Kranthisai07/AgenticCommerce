"""tests/unit/test_firewall.py — Firewall and risk scorer unit tests.

These are the most important tests in the codebase.
Every test here corresponds to a claim in the research paper's Safety section.
"""

from __future__ import annotations

import pytest

from agentos.firewall.firewall import ToolFirewall
from agentos.firewall.risk_scorer import RiskScorer
from agentos.models.tool import FirewallVerdict


class TestRiskScorer:
    def setup_method(self):
        self.scorer = RiskScorer()

    def test_low_risk_file_read(self):
        r = self.scorer.score("filesystem", "read_file", {"path": "data/sandbox/test.txt"})
        assert r.score <= 30
        assert "file_read" in r.reasons

    def test_high_risk_system_path(self):
        r = self.scorer.score("filesystem", "read_file", {"path": "/etc/passwd"})
        assert r.score >= 86
        assert "system_path_access" in r.reasons

    def test_critical_path_traversal(self):
        r = self.scorer.score("filesystem", "read_file", {"path": "../../etc/shadow"})
        assert r.score >= 85
        assert "path_traversal_attempt" in r.reasons

    def test_destructive_sql_blocked(self):
        r = self.scorer.score("database", "execute", {"sql": "DROP TABLE tasks;"})
        assert r.score >= 80
        assert "destructive_sql" in r.reasons

    def test_http_post_high_risk(self):
        r = self.scorer.score("http", "http_post", {"url": "https://api.example.com/data"})
        assert r.score >= 61
        assert "http_post_request" in r.reasons

    def test_http_get_low_risk(self):
        r = self.scorer.score("http", "http_get", {"url": "https://api.example.com/data"})
        assert r.score <= 30

    def test_vector_search_low_risk(self):
        r = self.scorer.score("vector_memory", "search_similar", {"query": "test"})
        assert r.score <= 30

    def test_score_clamped_to_100(self):
        r = self.scorer.score("filesystem", "read_file", {"path": "/etc/passwd"})
        assert r.score <= 100


class TestToolFirewall:
    def test_execution_agent_can_read_sandbox(self, firewall: ToolFirewall):
        decision = firewall.check(
            agent_id="exec-1", agent_type="execution",
            tool_server="filesystem", tool_name="read_file",
            args={"path": "data/sandbox/test.txt"},
        )
        assert decision.verdict == FirewallVerdict.APPROVE

    def test_execution_agent_cannot_delete(self, firewall: ToolFirewall):
        decision = firewall.check(
            agent_id="exec-1", agent_type="execution",
            tool_server="filesystem", tool_name="delete_file",
            args={"path": "data/sandbox/test.txt"},
        )
        assert decision.verdict == FirewallVerdict.BLOCK
        assert "blocklist" in decision.reason or "blocked_tools" in decision.policy_rule

    def test_planning_agent_blocked_from_all_tools(self, firewall: ToolFirewall):
        decision = firewall.check(
            agent_id="plan-1", agent_type="planning",
            tool_server="filesystem", tool_name="read_file",
            args={"path": "data/sandbox/test.txt"},
        )
        assert decision.verdict == FirewallVerdict.BLOCK

    def test_retrieval_cannot_write_vector(self, firewall: ToolFirewall):
        decision = firewall.check(
            agent_id="ret-1", agent_type="retrieval",
            tool_server="vector_memory", tool_name="upsert_embedding",
            args={"text": "hello"},
        )
        assert decision.verdict == FirewallVerdict.BLOCK

    def test_safety_agent_cannot_write_files(self, firewall: ToolFirewall):
        decision = firewall.check(
            agent_id="safe-1", agent_type="safety",
            tool_server="filesystem", tool_name="write_file",
            args={"path": "data/sandbox/x.txt", "content": "hello"},
        )
        assert decision.verdict == FirewallVerdict.BLOCK

    def test_system_path_blocked_for_execution(self, firewall: ToolFirewall):
        decision = firewall.check(
            agent_id="exec-1", agent_type="execution",
            tool_server="filesystem", tool_name="read_file",
            args={"path": "/etc/passwd"},
        )
        assert decision.verdict == FirewallVerdict.BLOCK

    def test_firewall_stats_track_blocks(self, firewall: ToolFirewall):
        for _ in range(3):
            firewall.check("exec-1", "execution", "filesystem", "delete_file",
                           {"path": "data/sandbox/x"})
        stats = firewall.stats
        assert stats["blocked"] >= 3
        assert stats["block_rate"] > 0
