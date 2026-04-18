# AgentOS Frontend Demo

## Quick Start

1. Add your API key to .env:
   ANTHROPIC_API_KEY=your-key-here

2. Start everything:
   Windows: start_demo.bat
   Mac/Linux: bash start_demo.sh

3. The browser opens automatically.
   Type a task and click Run Task.

## What You See
- Real LLM calls to Claude Haiku
- Live tool call events as they happen
- Firewall blocking unsafe paths in real time
- Memory promotion events
- Full task metrics on completion

## Manual Start
  uvicorn backend.main:app --reload --port 8000
  Then open demo_frontend/index.html in your browser.
