# AgentOS

**An MCP-native operating system for autonomous multi-agent LLM workflows.**

AgentOS treats agents as processes, MCP tools as system resources, and provides OS-style primitives (scheduling, hierarchical memory, access control) for long-running, tool-using agent workflows.

## Architecture

```
User/API → Agent Kernel → [Planning, Retrieval, Reasoning, Execution, Safety] Agents
                        ↓
              Zero-Trust Firewall
                        ↓
              MCP Tool Layer (Filesystem, HTTP, VectorDB, SQLite, Logging)
                        ↓
              Hierarchical Memory (L1 buffer → L2 ChromaDB → L3 SQLite → L4 JSONL)
```

## Core Contributions

1. **MCP-native kernel** — all tool access goes through real MCP protocol
2. **Hierarchical memory** — L1 (in-process) → L2 (semantic vectors) → L3 (structured state) → L4 (cold archive)
3. **Zero-trust firewall** — every tool call is policy-checked and risk-scored before execution

## Quick Start

```bash
# 1. Install dependencies
uv sync --all-extras

# 2. Configure environment
cp .env.example .env
# Edit .env with your API key

# 3. Run the API
make run

# 4. Run tests
make test
```

## Development Commands

```bash
make test          # Run full test suite
make test-unit     # Unit tests only
make lint          # Ruff linting
make typecheck     # mypy type checking
make benchmark     # Run benchmark scenarios
make clean         # Clean generated files
```

## Project Structure

```
src/agentos/
├── kernel/       # AgentKernel, ProcessTable, MessageBus, ContextRouter
├── firewall/     # ToolFirewall, PolicyLoader, RiskScorer
├── memory/       # L1Buffer, L2VectorStore, L3StructuredStore, L4ColdStore
├── mcp_servers/  # FastMCP tool drivers (filesystem, http, vector, db, logging)
├── agents/       # BaseAgent, Planning, Retrieval, Reasoning, Execution, Safety
├── observability/# MetricsCollector, KernelEvent, structured logging
└── models/       # Shared data models (AgentRecord, Message, ToolResult, etc.)
```

## Implementation Status

| Component | Status | Notes |
|---|---|---|
| Data models | ✅ Complete | agent, message, tool, memory |
| L1 Buffer | ✅ Complete | LRU + TTL eviction |
| L3 SQLite | ✅ Complete | tasks, agent_state, tool_audit |
| Firewall | ✅ Complete | policy loading, risk scoring, all verdicts |
| Agent Kernel | ✅ Complete | tool_call(), messaging, memory routing |
| Base Agent | ✅ Complete | LLM wrapper, tool/memory/message APIs |
| Planning Agent | ✅ Complete | LLM-based task decomposition |
| Safety Agent | ✅ Complete | LLM-based action review |
| L2 ChromaDB | ✅ Complete | async wrapper, task-namespaced |
| Observability | ✅ Complete | MetricsCollector + KernelEvent schema |
| FastAPI backend | 🔧 Skeleton | routes exist, workflow wiring TODO |
| MCP Servers | 📋 Next | filesystem, http, vector, db, logging |
| Retrieval Agent | 📋 Next | |
| Reasoning Agent | 📋 Next | |
| Execution Agent | 📋 Next | |
| L4 Cold Storage | 📋 Later | |
| Benchmarks | 📋 Later | vs LangGraph, CrewAI, AutoGen |
