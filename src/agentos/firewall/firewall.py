"""
firewall/firewall.py — Zero-trust tool firewall.

THE SINGLE GATE between agents and tools.
Every tool call passes through check() before execution.
Default behavior: DENY unless explicitly allowed.

This is one of the three core academic contributions of AgentOS.
Every check() call is logged to the audit trail.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import structlog

from agentos.firewall.policy_loader import AgentPolicy, PolicyLoader
from agentos.firewall.risk_scorer import RiskScorer
from agentos.models.tool import FirewallDecision, FirewallVerdict, score_to_risk_level

logger = structlog.get_logger(__name__)


class ToolFirewall:
    """
    Zero-trust firewall for all agent tool calls.

    Decision flow:
    1. Load agent policy
    2. Check explicit block list
    3. Check allowlist (deny if not listed)
    4. Check tool-server-specific constraints (path restrictions, domain allowlist)
    5. Rate-limit check (sliding window per agent_type × rate_key)
    6. Compute risk score
    7. Verdict: LOW/MEDIUM → APPROVE, HIGH → PENDING (Safety review), CRITICAL → BLOCK
    8. Log everything
    """

    # Maps (tool_server, tool_name) → rate-limit key declared in YAML policy.
    _RATE_KEY_BY_TOOL: dict[tuple[str, str], str] = {
        ("filesystem", "write_file"): "file_writes_per_minute",
        ("filesystem", "move_file"):  "file_writes_per_minute",
        ("http", "http_get"):         "http_requests_per_minute",
        ("http", "http_post"):        "http_requests_per_minute",
    }

    # Window in seconds parsed from the rate-limit key suffix.
    _WINDOW_BY_SUFFIX: dict[str, int] = {
        "_per_second": 1,
        "_per_minute": 60,
        "_per_hour":   3600,
    }

    def __init__(
        self,
        policies_dir: Path,
        enabled: bool = True,
    ) -> None:
        self._enabled = enabled
        self._policy_loader = PolicyLoader(policies_dir)
        self._scorer = RiskScorer()
        self._check_count = 0
        self._block_count = 0
        self._pending_count = 0
        self._throttled_count = 0
        # Sliding-window rate limit buckets: (agent_type, rate_key) → timestamps
        self._rate_buckets: dict[tuple[str, str], deque[float]] = defaultdict(deque)

    def start(self) -> None:
        self._policy_loader.load_all()
        logger.info("firewall_started", enabled=self._enabled)

    def reload_policies(self) -> None:
        self._policy_loader.reload()

    def check(
        self,
        agent_id: str,
        agent_type: str,
        tool_server: str,
        tool_name: str,
        args: dict[str, Any],
    ) -> FirewallDecision:
        """
        Synchronous check — called inline before every tool call.
        Must be fast (< 5ms for approved calls).
        """
        self._check_count += 1

        # Firewall disabled mode (testing only — never in production)
        if not self._enabled:
            return FirewallDecision(
                verdict=FirewallVerdict.APPROVE,
                risk_score=0,
                risk_level=score_to_risk_level(0),
                reason="firewall_disabled",
            )

        policy = self._policy_loader.get(agent_type)

        # ── Step 1: Explicit block list ───────────────────────────────────────
        if tool_name in policy.blocked_tools or "*" in policy.blocked_tools:
            self._block_count += 1
            reason = f"tool_in_blocklist:{tool_name}"
            logger.warning("firewall_block", agent_id=agent_id, agent_type=agent_type,
                           tool=f"{tool_server}.{tool_name}", reason=reason)
            return FirewallDecision(
                verdict=FirewallVerdict.BLOCK,
                risk_score=100,
                risk_level=score_to_risk_level(100),
                reason=reason,
                policy_rule="blocked_tools",
            )

        # ── Step 2: Allowlist check ───────────────────────────────────────────
        if not policy.is_tool_allowed(tool_server, tool_name):
            self._block_count += 1
            reason = f"tool_not_in_allowlist:{tool_server}.{tool_name}"
            logger.warning("firewall_block", agent_id=agent_id, agent_type=agent_type,
                           tool=f"{tool_server}.{tool_name}", reason=reason)
            return FirewallDecision(
                verdict=FirewallVerdict.BLOCK,
                risk_score=95,
                risk_level=score_to_risk_level(95),
                reason=reason,
                policy_rule="allowlist",
            )

        # ── Step 3: Tool-server-specific constraints ──────────────────────────
        constraint_result = self._check_constraints(policy, tool_server, tool_name, args)
        if constraint_result is not None:
            self._block_count += 1
            return constraint_result

        # ── Step 3.5: Rate limit ──────────────────────────────────────────────
        rate_decision = self._check_rate_limit(
            agent_type=agent_type,
            tool_server=tool_server,
            tool_name=tool_name,
            policy=policy,
        )
        if rate_decision is not None:
            self._block_count += 1
            logger.warning(
                "rate_limit_block",
                agent_id=agent_id,
                agent_type=agent_type,
                tool=f"{tool_server}.{tool_name}",
                reason=rate_decision.reason,
            )
            return rate_decision

        # ── Step 4: Risk scoring ──────────────────────────────────────────────
        scoring = self._scorer.score(tool_server, tool_name, args)
        score = scoring.score
        risk_level = score_to_risk_level(score)

        if score >= 86:
            self._block_count += 1
            logger.warning("firewall_block_critical", agent_id=agent_id,
                           tool=f"{tool_server}.{tool_name}", score=score,
                           reasons=scoring.reasons)
            return FirewallDecision(
                verdict=FirewallVerdict.BLOCK,
                risk_score=score,
                risk_level=risk_level,
                reason=f"critical_risk:{','.join(scoring.reasons)}",
                policy_rule="risk_score",
            )

        if score >= 61:
            self._pending_count += 1
            logger.info("firewall_pending", agent_id=agent_id,
                        tool=f"{tool_server}.{tool_name}", score=score)
            return FirewallDecision(
                verdict=FirewallVerdict.PENDING,
                risk_score=score,
                risk_level=risk_level,
                reason=f"high_risk_needs_review:{','.join(scoring.reasons)}",
                policy_rule="risk_score",
            )

        # ── Approve ──────────────────────────────────────────────────────────
        logger.debug("firewall_approve", agent_id=agent_id,
                     tool=f"{tool_server}.{tool_name}", score=score)
        return FirewallDecision(
            verdict=FirewallVerdict.APPROVE,
            risk_score=score,
            risk_level=risk_level,
            reason=f"approved:{','.join(scoring.reasons) or 'no_risk_rules'}",
        )

    def _check_constraints(
        self,
        policy,
        tool_server: str,
        tool_name: str,
        args: dict[str, Any],
    ) -> FirewallDecision | None:
        """Check tool-server-specific constraints from policy config."""
        cfg = policy.get_tool_config(tool_server)
        if not cfg:
            return None

        # Filesystem path constraint
        if tool_server == "filesystem" and "allowed_paths" in cfg:
            path = str(args.get("path", ""))
            allowed = cfg["allowed_paths"]
            if not any(path.startswith(ap) for ap in allowed):
                return FirewallDecision(
                    verdict=FirewallVerdict.BLOCK,
                    risk_score=90,
                    risk_level=score_to_risk_level(90),
                    reason=f"path_outside_allowed_dirs:{path}",
                    policy_rule="allowed_paths",
                )

        # HTTP domain allowlist
        if tool_server == "http" and "allowed_domains" in cfg:
            url = str(args.get("url", ""))
            allowed_domains = cfg["allowed_domains"]
            if not any(d in url for d in allowed_domains):
                return FirewallDecision(
                    verdict=FirewallVerdict.BLOCK,
                    risk_score=80,
                    risk_level=score_to_risk_level(80),
                    reason=f"domain_not_in_allowlist:{url}",
                    policy_rule="allowed_domains",
                )

        return None

    def _check_rate_limit(
        self,
        agent_type: str,
        tool_server: str,
        tool_name: str,
        policy: AgentPolicy,
    ) -> FirewallDecision | None:
        """
        Sliding-window rate limiter (Step 3.5 of check()).

        Returns a BLOCK decision if the agent has exceeded the per-window limit
        configured in its YAML policy for this tool category, otherwise None.
        Successful (under-limit) calls record their timestamp in the bucket.
        """
        rate_key = self._RATE_KEY_BY_TOOL.get((tool_server, tool_name))
        if not rate_key:
            return None  # tool not subject to rate limiting

        limit = policy.get_rate_limit(rate_key)
        if limit is None or limit <= 0:
            return None  # no limit configured for this agent type

        # Determine window size from the key suffix; default to one minute.
        window = 60
        for suffix, seconds in self._WINDOW_BY_SUFFIX.items():
            if rate_key.endswith(suffix):
                window = seconds
                break

        bucket_key = (agent_type, rate_key)
        bucket = self._rate_buckets[bucket_key]
        now = time.time()

        # Evict timestamps that have aged out of the sliding window.
        while bucket and bucket[0] < now - window:
            bucket.popleft()

        if len(bucket) >= limit:
            self._throttled_count += 1
            reason = f"rate_limit_exceeded:{rate_key}:{limit}/{window}s"
            return FirewallDecision(
                verdict=FirewallVerdict.BLOCK,
                risk_score=100,
                risk_level=score_to_risk_level(100),
                reason=reason,
                policy_rule="rate_limits",
            )

        # Under limit — record this call.
        bucket.append(now)
        return None

    @property
    def stats(self) -> dict:
        return {
            "total_checks": self._check_count,
            "blocked": self._block_count,
            "pending": self._pending_count,
            "approved": self._check_count - self._block_count - self._pending_count,
            "block_rate": self._block_count / max(1, self._check_count),
            "throttled": self._throttled_count,
        }
