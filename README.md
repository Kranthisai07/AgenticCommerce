# AgentOS — A Kernel-Level Multi-Agent Execution Environment

## What It Is

AgentOS is a Python framework that provides kernel-level control over LLM agents — intercepting
every tool call, enforcing access policies, and persisting state across a hierarchical memory
system. Every agent action passes through a zero-trust firewall before execution, and all
events are recorded in a structured observability layer. Built to study how agent infrastructure
affects long-horizon task performance, with real Anthropic API calls and end-to-end pipeline
tests that validate behavior across planning, execution, and safety agents.

## Architecture

```
Task → AgentKernel → Firewall → MCP Tools
                   → Memory  (L1 LRU cache → L2 ChromaDB → L3 SQLite → L4 JSONL archive)
                   → Agents  (Planning → Execution → Safety → Retrieval)
```

## What Was Built

- AgentKernel with full tool call interception and in-process MCP client
- Zero-trust firewall with per-agent-type YAML policy files and risk scoring
- 5 MCP tool servers (filesystem, HTTP, vector, database, logging)
- 4 agent types (Planning, Execution, Safety, Retrieval)
- 4-tier memory hierarchy (L1 LRU buffer → L2 ChromaDB → L3 SQLite → L4 JSONL)
- Observability layer with SQLite metrics collection across the full event lifecycle
- FastAPI backend with REST endpoints for task creation and agent management
- 45 passing unit and integration tests
- Benchmark framework with automated constraint verification

## What Was Proven

- Planning agent decomposes tasks via LLM (real API calls, 742 tokens avg)
- Execution agent runs plans with tool calls end-to-end
- Firewall correctly blocks out-of-sandbox paths (risk score 90)
- Memory promotes entries L1→L2 on agent termination
- Metrics collect real event data across the full pipeline

## How To Run The Demo

```bash
pip install -e .
cp .env.example .env  # add your ANTHROPIC_API_KEY
python demo.py
```

## Research That Came Out Of It

The AgentOS infrastructure revealed a concrete research problem — AI agents performing long
coding tasks gradually lose alignment with their original objective as conversation history
dilutes the original constraints. This led to a benchmark dataset with automatically verifiable
constraints (see `experiments/`) and a small trained MLP policy that selects which history
items enter LLM context each turn, forming the basis of follow-on research into agent
behavioral trajectories and drift mitigation.

## Test Suite

```bash
pytest tests/ -v
# 45 tests: 15 firewall, 16 memory, 11 MCP, 9 pipeline
```
