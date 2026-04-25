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


class TestRateLimiting:
    """Tests for firewall rate limiting (Step 3.5)."""

    @staticmethod
    def _make_firewall(limits: dict, agent_types: tuple[str, ...] = ("execution",)) -> ToolFirewall:
        """Construct a ToolFirewall with mocked policies for the given agent types.

        Bypasses normal __init__ so we can inject mocks without writing YAML.
        """
        from collections import defaultdict, deque
        from unittest.mock import MagicMock

        policies: dict[str, MagicMock] = {}
        for at in agent_types:
            p = MagicMock()
            p.blocked_tools = []
            p.is_tool_allowed.return_value = True
            p.get_tool_config.return_value = {}
            p.get_rate_limit.side_effect = lambda key, lims=limits: lims.get(key)
            policies[at] = p

        loader = MagicMock()
        loader.get.side_effect = lambda agent_type: policies.get(
            agent_type, policies[next(iter(policies))]
        )

        fw = ToolFirewall.__new__(ToolFirewall)
        fw._enabled = True
        fw._policy_loader = loader
        fw._scorer = RiskScorer()
        fw._check_count = 0
        fw._block_count = 0
        fw._pending_count = 0
        fw._throttled_count = 0
        fw._rate_buckets = defaultdict(deque)
        # Stash policies so tests can flip mock behaviour
        fw._test_policies = policies  # type: ignore[attr-defined]
        return fw

    def test_allows_under_threshold(self):
        """Calls under the limit all pass."""
        fw = self._make_firewall({"file_writes_per_minute": 3})
        for _ in range(3):
            d = fw.check("exec-1", "execution",
                         "filesystem", "write_file",
                         {"path": "test.py"})
            assert d.verdict == FirewallVerdict.APPROVE

    def test_blocks_at_threshold(self):
        """The call that exceeds the limit is blocked."""
        fw = self._make_firewall({"file_writes_per_minute": 3})
        for _ in range(3):
            fw.check("exec-1", "execution",
                     "filesystem", "write_file",
                     {"path": "test.py"})
        # 4th call exceeds the limit
        d = fw.check("exec-1", "execution",
                     "filesystem", "write_file",
                     {"path": "test.py"})
        assert d.verdict == FirewallVerdict.BLOCK
        assert d.policy_rule == "rate_limits"

    def test_reason_is_descriptive(self):
        """Block reason contains the bucket key and limit."""
        fw = self._make_firewall({"file_writes_per_minute": 2})
        d = None
        for _ in range(3):
            d = fw.check("exec-1", "execution",
                         "filesystem", "write_file",
                         {"path": "test.py"})
        assert d is not None
        assert "file_writes_per_minute" in d.reason
        assert "2" in d.reason

    def test_window_reset(self):
        """After the window expires, calls succeed again."""
        import time
        from collections import deque
        fw = self._make_firewall({"file_writes_per_minute": 2})

        # Fill the bucket
        for _ in range(2):
            fw.check("exec-1", "execution",
                     "filesystem", "write_file",
                     {"path": "test.py"})

        # Manually expire the timestamps (61s ago, past the 60s window)
        old_time = time.time() - 61
        fw._rate_buckets[
            ("execution", "file_writes_per_minute")
        ] = deque([old_time, old_time])

        d = fw.check("exec-1", "execution",
                     "filesystem", "write_file",
                     {"path": "test.py"})
        assert d.verdict == FirewallVerdict.APPROVE

    def test_independent_per_tool_category(self):
        """Hitting the file-writes limit does not block HTTP."""
        fw = self._make_firewall({
            "file_writes_per_minute": 2,
            "http_requests_per_minute": 10,
        })
        # Exhaust file writes
        for _ in range(3):
            fw.check("exec-1", "execution",
                     "filesystem", "write_file",
                     {"path": "test.py"})
        # HTTP should still work — the rate limiter must not be the blocker
        d = fw.check("exec-1", "execution",
                     "http", "http_get",
                     {"url": "https://example.com"})
        assert not (d.verdict == FirewallVerdict.BLOCK
                    and d.policy_rule == "rate_limits")

    def test_independent_per_agent_type(self):
        """Different agent types maintain separate budgets."""
        fw = self._make_firewall(
            {"file_writes_per_minute": 2},
            agent_types=("execution", "other"),
        )
        # Exhaust execution budget
        for _ in range(3):
            fw.check("exec-1", "execution",
                     "filesystem", "write_file",
                     {"path": "test.py"})
        # Other agent type still has full budget
        d = fw.check("other-1", "other",
                     "filesystem", "write_file",
                     {"path": "test.py"})
        assert d.verdict == FirewallVerdict.APPROVE

    def test_blocked_calls_not_counted(self):
        """Calls denied by allowlist do not consume rate budget."""
        fw = self._make_firewall({"file_writes_per_minute": 2})
        # Allowlist blocks every call (Step 2 of check())
        fw._test_policies["execution"].is_tool_allowed.return_value = False

        for _ in range(10):
            fw.check("exec-1", "execution",
                     "filesystem", "write_file",
                     {"path": "test.py"})

        # Re-allow and verify the budget is intact
        fw._test_policies["execution"].is_tool_allowed.return_value = True
        d = fw.check("exec-1", "execution",
                     "filesystem", "write_file",
                     {"path": "test.py"})
        assert d.verdict == FirewallVerdict.APPROVE

    def test_no_yaml_entry_means_no_limit(self):
        """An agent with empty rate_limits is never throttled."""
        fw = self._make_firewall({})  # no limits configured
        for _ in range(100):
            d = fw.check("exec-1", "execution",
                         "filesystem", "write_file",
                         {"path": "test.py"})
        assert d.verdict == FirewallVerdict.APPROVE

    def test_throttled_stat_increments(self):
        """The throttled counter increments on each rate-limit block."""
        fw = self._make_firewall({"file_writes_per_minute": 2})
        for _ in range(5):
            fw.check("exec-1", "execution",
                     "filesystem", "write_file",
                     {"path": "test.py"})
        # 2 approved + 3 throttled
        assert fw._throttled_count == 3
        assert fw.stats["throttled"] == 3
