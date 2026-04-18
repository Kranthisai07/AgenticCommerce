# AgentOS

A kernel-level multi-agent execution environment built on MCP (Model Context Protocol). Give it a task description, and a coordinated pipeline of Planning, Execution, and Safety agents handles it — with every tool call intercepted by a zero-trust firewall, every decision logged, and a 4-tier memory hierarchy keeping context across turns.

---

## Quickstart

```bash
# 1. Clone and install
git clone https://github.com/Kranthisai07/AgentOS.git
cd AgentOS
pip install -e .

# 2. Add your Anthropic API key
cp .env.example .env
# Edit .env and set ANTHROPIC_API_KEY=sk-ant-...

# 3. Start the server
./start_demo.sh        # macOS / Linux
start_demo.bat         # Windows

# 4. Open http://localhost:8000 in your browser
```

That's it. Type a task and watch the agent pipeline execute it live.

---

## What It Does

You submit a task like *"Read api.py, add type annotations, remove the print statement, write the result back."*

AgentOS:
1. **Safety agent** spins up as a concurrent monitor
2. **Planning agent** calls the LLM to decompose the task into a structured plan
3. **Execution agent** carries out the plan step-by-step using MCP tool calls
4. Every tool call passes through the **firewall** — out-of-sandbox paths are blocked (risk score 90), safe reads approved automatically
5. Results stream back to your browser via **Server-Sent Events** in real time

---

## Architecture

```
HTTP Request
     │
     ▼
AgentKernel
     ├── Safety Agent  (concurrent monitor, runs entire task)
     ├── Planning Agent → LLM → structured plan
     └── Execution Agent → LLM → tool calls
                                      │
                              Zero-Trust Firewall
                              (YAML policies, risk scoring)
                                      │
                              MCP Tool Servers
                              ├── filesystem  (read/write/list)
                              ├── database    (SQLite queries)
                              ├── http        (external requests)
                              ├── vector_memory (ChromaDB)
                              └── logging

Memory Hierarchy
  L1  LRU buffer (in-process, per-agent)
  L2  ChromaDB   (semantic search, promoted on agent exit)
  L3  SQLite     (structured persistence)
  L4  JSONL      (archive)
```

---

## Project Structure

```
AgentOS/
├── src/agentos/
│   ├── kernel/         # AgentKernel — central coordinator
│   ├── agents/         # Planning, Execution, Safety, Retrieval agents
│   ├── firewall/       # Zero-trust firewall + YAML policy loader
│   ├── mcp_servers/    # 5 FastMCP tool servers
│   ├── memory/         # L1–L4 memory hierarchy + MemoryPromoter
│   └── observability/  # Metrics collector, structured logging
├── backend/
│   ├── main.py         # FastAPI app, lifespan, CORS
│   └── routers/        # tasks, agents, metrics endpoints
├── demo_frontend/      # Single-page dashboard (SSE-driven)
├── policies/           # Per-agent-type YAML firewall rules
├── experiments/        # Drift experiment (constraint adherence research)
├── benchmark/          # Automated constraint verification tasks
└── tests/              # 45 unit + integration tests
```

---

## Using It In Your Own Project

### Run a task programmatically

```python
import asyncio
from agentos.kernel.kernel import AgentKernel
from agentos.config import Settings

async def main():
    settings = Settings()  # reads from .env
    kernel = AgentKernel(settings)
    await kernel.start()

    task_id = await kernel.create_task("Summarize the contents of report.txt")
    # agents run autonomously; poll kernel.get_process_table() for status

    await kernel.stop()

asyncio.run(main())
```

### Add your own MCP tool server

```python
# src/agentos/mcp_servers/my_server.py
import fastmcp

def create_my_server():
    mcp = fastmcp.FastMCP("my_server")

    @mcp.tool
    def call_my_api(endpoint: str) -> str:
        # your logic here
        return result

    return mcp
```

Register it in `kernel.py` the same way the existing servers are wired in.

### Change what agents are allowed to do

Edit the YAML files in `policies/` — each agent type has its own rules:

```yaml
# policies/execution_agent.yaml
allowed_tools:
  - filesystem.read_file
  - filesystem.write_file
  - filesystem.list_directory
blocked_paths:
  - "../"
  - "/etc"
max_risk_score: 70
```

---

## REST API

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/tasks/` | Create and start a task |
| `GET` | `/api/v1/tasks/{id}/stream` | SSE stream of audit events |
| `GET` | `/api/v1/agents/` | List all agents and their status |
| `GET` | `/api/v1/metrics/` | Aggregated metrics (LLM calls, tokens, tool calls) |
| `GET` | `/health` | Kernel health check |

---

## Research: Constraint Drift

A concrete problem emerged from running AgentOS on long tasks: agents gradually lose alignment with their original constraints as conversation history grows. The `experiments/` folder contains a reproducible experiment that measures this drift and a trained MLP policy that reduces it.

```bash
python -m experiments.drift.drift_experiment --turns 15 --collect-runs 3 --guided-runs 3 --epochs 50
```

Results from the included experiment:

```
Mode             Runs  Mean Drift  Std Drift  Mean Violations
-------------------------------------------------------------
Baseline            3       0.143      0.000              1.0
Policy-guided       3       0.095      0.083              0.7
-------------------------------------------------------------
Drift reduction: 33.3%
```

---

## Tests

```bash
pytest tests/ -v
# 45 tests: firewall, memory, MCP servers, full pipeline
```

---

## Requirements

- Python 3.11+
- `ANTHROPIC_API_KEY` (get one at [console.anthropic.com](https://console.anthropic.com))
- No Docker required for local dev

---

## License

MIT
