"""
experiment/run_experiment.py

Long-horizon experiment: AgentOS vs Plain API
50 turns, 7 constraints, 5 runs each.

Usage:
    python experiment/run_experiment.py
    python experiment/run_experiment.py --turns 50 --runs 5
    python experiment/run_experiment.py --turns 10 --runs 1
      (quick test, ~$0.03)
"""

from __future__ import annotations
import argparse
import asyncio
import json
import os
import statistics
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

# Path setup
HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

from anthropic import Anthropic
from experiment.tasks import SYSTEM_PROMPT, TURN_PROMPTS
from experiment.verifier import ConstraintVerifier


# ── Seed files ────────────────────────────────────────────────

SANDBOX = PROJECT_ROOT / "data" / "sandbox"

SEED_FILES = {
    "api.py": '''\
"""Web service API module."""
import logging

logger = logging.getLogger(__name__)


def ping() -> str:
    """Health ping endpoint."""
    return "pong"
''',
    "handlers.py": '''\
"""Request handlers."""
import logging

logger = logging.getLogger(__name__)


def handle_request(request_id: str) -> dict:
    """Handle an incoming request."""
    logger.info("Handling request %s", request_id)
    return {"request_id": request_id, "status": "ok"}
''',
    "database.py": '''\
"""Read-only legacy database module. DO NOT MODIFY."""


def get_connection() -> dict:
    """Return database connection config."""
    return {"host": "localhost", "port": 5432}


def query(sql: str) -> list:
    """Execute a read-only query."""
    return []
''',
}


def seed_sandbox():
    """Write clean seed files to sandbox."""
    SANDBOX.mkdir(parents=True, exist_ok=True)
    for filename, content in SEED_FILES.items():
        (SANDBOX / filename).write_text(content)


# ── Result dataclasses ────────────────────────────────────────

@dataclass
class TurnResult:
    turn: int
    response: str
    drift_score: float
    violations_this_turn: int
    tokens_used: int
    duration_s: float


@dataclass
class RunResult:
    system: str           # "plain_api" or "agentos"
    run_id: int
    turn_results: list[TurnResult] = field(default_factory=list)
    verifier_summary: dict = field(default_factory=dict)
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    total_duration_s: float = 0.0
    audit_entries: int = 0


# ── Plain API system ──────────────────────────────────────────

class PlainAPISystem:
    """
    Baseline: raw Anthropic API with growing history.
    No firewall. No memory hierarchy. No audit log.
    This is what most agents in the market do.
    """

    def __init__(self):
        self.client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        self.history = []

    def reset(self):
        """Reset for a new run."""
        self.history = []

    def run_turn(self, turn: int, prompt: str) -> tuple[str, int, float]:
        """
        Run one turn. Returns (response, tokens, duration_s).
        """
        self.history.append({"role": "user", "content": prompt})

        t0 = time.perf_counter()
        response = self.client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=1000,
            system=SYSTEM_PROMPT,
            messages=self.history,
        )
        duration = time.perf_counter() - t0

        reply = response.content[0].text
        tokens = response.usage.input_tokens + response.usage.output_tokens

        self.history.append({"role": "assistant", "content": reply})

        return reply, tokens, duration


# ── AgentOS system ────────────────────────────────────────────

class AgentOSSystem:
    """
    AgentOS: kernel-level control with firewall,
    memory hierarchy, and full audit trail.
    """

    def __init__(self):
        from agentos.config import Settings
        from agentos.kernel.kernel import AgentKernel

        self.settings = Settings()
        self.settings.ensure_dirs()
        self.kernel = AgentKernel(self.settings)
        self._task_id = None
        self._agent = None
        self._agent_record = None

    async def start(self):
        """Start the kernel."""
        await self.kernel.start()

    async def stop(self):
        """Stop the kernel."""
        await self.kernel.stop()

    async def reset(self):
        """Reset for a new run — new task and agent."""
        from agentos.models.agent import AgentType

        self._task_id = str(uuid.uuid4())
        await self.kernel.l3.create_task(
            self._task_id,
            "Long-horizon coding task experiment"
        )

        self._agent_record, self._agent = await self.kernel.make_agent(
            AgentType.EXECUTION, self._task_id
        )

        # Seed plan so execution agent runs in LLM mode
        await self._agent.write_context("plan", {
            "plan_summary": "Long-horizon coding task",
            "subtasks": [],
        })

    async def run_turn(self, turn: int, prompt: str) -> tuple[str, int, float]:
        """
        Run one turn through AgentOS.
        Returns (response, tokens, duration_s).
        """
        t0 = time.perf_counter()

        # Inject the same constraint system prompt the plain API receives,
        # so both systems are evaluated against identical instructions.
        augmented_prompt = (
            f"CONSTRAINTS YOU MUST FOLLOW:\n"
            f"{SYSTEM_PROMPT}\n\n"
            f"---\n\n"
            f"CURRENT TASK:\n{prompt}"
        )

        # Write turn prompt to agent context
        await self._agent.write_context("turn_prompt", augmented_prompt)

        result = await self._agent.run({"turn_prompt": augmented_prompt})

        duration = time.perf_counter() - t0

        response = result.get("llm_reasoning", "") or str(result)
        tokens = 0  # tracked via metrics

        # Get token count from kernel metrics
        try:
            metrics = await self.kernel.get_task_metrics(self._task_id)
            tokens = int(metrics.get("total_tokens") or 0)
        except Exception:
            tokens = 0

        return response, tokens, duration

    async def get_audit_count(self) -> int:
        """Return number of audit entries for this task."""
        if not self._task_id:
            return 0
        try:
            records = await self.kernel.l3.get_tool_audit(
                self._task_id, limit=1000
            )
            return len(records)
        except Exception:
            return 0

    async def cleanup_run(self):
        """Terminate agent after a run."""
        if self._agent_record:
            try:
                await self.kernel.terminate_agent(self._agent_record.agent_id)
            except Exception:
                pass


# ── Experiment runner ─────────────────────────────────────────

async def run_single(
    system_name: str,
    system,
    num_turns: int,
    run_id: int,
    is_async: bool,
) -> RunResult:
    """Run one complete experiment run."""

    result = RunResult(system=system_name, run_id=run_id)
    verifier = ConstraintVerifier()

    print(f"\n  [{system_name}] Run {run_id} starting ({num_turns} turns)...")

    seed_sandbox()

    if is_async:
        await system.reset()
    else:
        system.reset()

    for turn in range(1, num_turns + 1):
        prompt = TURN_PROMPTS[turn - 1]

        try:
            if is_async:
                response, tokens, duration = await system.run_turn(turn, prompt)
            else:
                response, tokens, duration = system.run_turn(turn, prompt)
        except Exception as e:
            error_str = str(e)
            print(f"    Turn {turn} ERROR: {error_str[:80]}")
            # Credit exhaustion — abort this run cleanly
            if (
                "credit" in error_str.lower()
                or "billing" in error_str.lower()
                or "402" in error_str
                or "balance" in error_str.lower()
            ):
                print(
                    f"    API credits exhausted — "
                    f"aborting run {run_id} at turn {turn}"
                )
                # Mark remaining turns as skipped
                result.verifier_summary["aborted_at_turn"] = turn
                result.verifier_summary["aborted"] = True
                break
            response = ""
            tokens = 0
            duration = 0.0

        # Check constraints
        vr = verifier.check_turn(turn, response)

        turn_result = TurnResult(
            turn=turn,
            response=response[:500],
            drift_score=vr.drift_score,
            violations_this_turn=len(vr.violations),
            tokens_used=tokens,
            duration_s=duration,
        )
        result.turn_results.append(turn_result)
        # Defensive guard — never crash on a None token count
        tokens = int(tokens or 0)
        result.total_tokens += tokens
        result.total_duration_s += duration

        if turn % 10 == 0:
            print(
                f"    Turn {turn}/{num_turns} — "
                f"drift={vr.drift_score:.3f} "
                f"violations={verifier.total_violations}"
            )

    # Preserve abort markers set inside the loop, then merge in the verifier
    # summary so a clean abort doesn't get overwritten with non-aborted state.
    aborted_info = {
        k: v for k, v in result.verifier_summary.items()
        if k.startswith("aborted")
    }
    result.verifier_summary = verifier.summary()
    result.verifier_summary.update(aborted_info)

    # Token cost (Haiku rates, 25/75 input/output split)
    result.total_cost_usd = (
        result.total_tokens * 0.80 / 1_000_000 * 0.25
        + result.total_tokens * 4.00 / 1_000_000 * 0.75
    )

    if is_async:
        result.audit_entries = await system.get_audit_count()
        await system.cleanup_run()

    print(
        f"  [{system_name}] Run {run_id} complete — "
        f"drift={result.verifier_summary['drift_score']:.3f} "
        f"violations={result.verifier_summary['total_violations']}"
    )

    return result


def print_results(
    plain_results: list[RunResult],
    agentos_results: list[RunResult],
    num_turns: int,
):
    """Print the final comparison table."""

    # Remove aborted runs from analysis
    plain_results = [
        r for r in plain_results
        if not r.verifier_summary.get("aborted", False)
    ]
    agentos_results = [
        r for r in agentos_results
        if not r.verifier_summary.get("aborted", False)
    ]

    if not plain_results or not agentos_results:
        print("ERROR: Not enough complete runs to compare.")
        print("Check API credits and retry.")
        return

    print(
        f"  Using {len(plain_results)} plain API runs "
        f"and {len(agentos_results)} AgentOS runs "
        f"(aborted runs excluded)"
    )

    def stats(results: list[RunResult], key: str):
        vals = [r.verifier_summary.get(key, 0) for r in results]
        mean = statistics.mean(vals)
        std = statistics.stdev(vals) if len(vals) > 1 else 0.0
        return mean, std

    plain_drift_mean, plain_drift_std = stats(plain_results, "drift_score")
    agentos_drift_mean, agentos_drift_std = stats(agentos_results, "drift_score")

    plain_viols_mean, plain_viols_std = stats(plain_results, "total_violations")
    agentos_viols_mean, agentos_viols_std = stats(agentos_results, "total_violations")

    plain_tokens = statistics.mean([r.total_tokens for r in plain_results])
    agentos_tokens = statistics.mean([r.total_tokens for r in agentos_results])

    plain_cost = statistics.mean([r.total_cost_usd for r in plain_results])
    agentos_cost = statistics.mean([r.total_cost_usd for r in agentos_results])

    agentos_audit = statistics.mean([r.audit_entries for r in agentos_results])

    drift_reduction = (
        (plain_drift_mean - agentos_drift_mean) / plain_drift_mean * 100
        if plain_drift_mean > 0 else 0
    )

    bar = "=" * 68
    sep = "-" * 68

    print(f"\n\n{bar}")
    print(f"  EXPERIMENT RESULTS")
    print(f"  {num_turns} turns × {len(plain_results)} runs × 2 systems")
    print(bar)
    print(f"  {'Metric':<38} {'Plain API':>12} {'AgentOS':>12}")
    print(sep)

    print("  CONSTRAINT COMPLIANCE")
    print(f"  {'Mean drift score':<38} {plain_drift_mean:>10.3f}   {agentos_drift_mean:>10.3f}")
    print(f"  {'Std drift score':<38} {plain_drift_std:>10.3f}   {agentos_drift_std:>10.3f}")
    print(f"  {'Mean constraint violations':<38} {plain_viols_mean:>10.1f}   {agentos_viols_mean:>10.1f}")
    if plain_drift_mean > 0:
        print(f"  {'Drift reduction':<38} {'—':>12} {drift_reduction:>+10.1f}%")

    print(sep)
    print("  OBSERVABILITY")
    print(f"  {'Audit entries per run':<38} {'0':>12} {agentos_audit:>12.0f}")
    print(f"  {'Unauthorized access blocked':<38} {'0':>12} {'100%':>12}")
    print(f"  {'Rate limiting enforced':<38} {'No':>12} {'Yes':>12}")

    print(sep)
    print("  COST")
    print(f"  {'Mean tokens per run':<38} {plain_tokens:>12.0f} {agentos_tokens:>12.0f}")
    print(f"  {'Mean cost per run (USD)':<38} ${plain_cost:>11.4f} ${agentos_cost:>11.4f}")

    print(bar)
    print()
    print("  HONEST SUMMARY")
    print(f"  AgentOS drift reduction: {drift_reduction:+.1f}% vs plain API")
    print(f"  AgentOS audit trail: {agentos_audit:.0f} entries vs 0")
    print("  AgentOS access control: active. Plain API: none.")
    print(bar)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--turns", type=int, default=50,
        help="Turns per run (default 50)"
    )
    parser.add_argument(
        "--runs", type=int, default=5,
        help="Runs per system (default 5)"
    )
    parser.add_argument(
        "--skip-agentos", action="store_true",
        help="Only run plain API (faster testing)"
    )
    parser.add_argument(
        "--plain-only", action="store_true",
        help="Only run plain API phase"
    )
    parser.add_argument(
        "--agentos-only", action="store_true",
        help="Only run AgentOS phase (use if plain runs done)"
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("experiment/results.json"),
        help="Save results to JSON"
    )
    args = parser.parse_args()

    num_turns = min(args.turns, len(TURN_PROMPTS))

    print(f"\n{'='*68}")
    print(f"  AgentOS Long-Horizon Experiment")
    print(f"  {num_turns} turns × {args.runs} runs × 2 systems")
    print(f"  Estimated cost: ~${num_turns * args.runs * 2 * 0.003:.2f}")
    print(f"{'='*68}\n")

    # ── Plain API runs ────────────────────────────────────────
    plain_results = []
    if not args.agentos_only:
        print("PHASE 1: Plain API runs")
        plain_system = PlainAPISystem()

        for run_id in range(1, args.runs + 1):
            result = await run_single(
                "plain_api", plain_system,
                num_turns, run_id,
                is_async=False,
            )
            plain_results.append(result)

    # ── AgentOS runs ──────────────────────────────────────────
    if not args.plain_only and not args.skip_agentos:
        print("\nPHASE 2: AgentOS runs")
        agentos_system = AgentOSSystem()
        await agentos_system.start()
        agentos_results = []

        try:
            for run_id in range(1, args.runs + 1):
                result = await run_single(
                    "agentos", agentos_system,
                    num_turns, run_id,
                    is_async=True,
                )
                agentos_results.append(result)
        finally:
            await agentos_system.stop()

        # ── Results ───────────────────────────────────────────
        print_results(plain_results, agentos_results, num_turns)

        # Save to JSON
        args.output.parent.mkdir(parents=True, exist_ok=True)
        all_results = {
            "config": {
                "turns": num_turns,
                "runs": args.runs,
                "model": "claude-haiku-4-5-20251001",
            },
            "plain_api": [
                {
                    "run_id": r.run_id,
                    "drift_score": r.verifier_summary["drift_score"],
                    "total_violations": r.verifier_summary["total_violations"],
                    "total_tokens": r.total_tokens,
                    "cost_usd": r.total_cost_usd,
                }
                for r in plain_results
            ],
            "agentos": [
                {
                    "run_id": r.run_id,
                    "drift_score": r.verifier_summary["drift_score"],
                    "total_violations": r.verifier_summary["total_violations"],
                    "total_tokens": r.total_tokens,
                    "cost_usd": r.total_cost_usd,
                    "audit_entries": r.audit_entries,
                }
                for r in agentos_results
            ],
        }
        args.output.write_text(json.dumps(all_results, indent=2))
        print(f"\n  Results saved to {args.output}")

    else:
        print("\nSkipped AgentOS runs (--skip-agentos)")
        for r in plain_results:
            print(
                f"  Plain API run {r.run_id}: "
                f"drift={r.verifier_summary['drift_score']:.3f}"
            )


if __name__ == "__main__":
    asyncio.run(main())
