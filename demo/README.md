# AgentOS Demo

## Quick Start

  Windows:   demo\start_demo.bat
  Mac/Linux: bash demo/start_demo.sh

Or manually:
  1. Start backend (for frontend demo):
     uvicorn backend.main:app --reload --port 8001

  2. Run interactive terminal demo:
     python demo/agentOS_demo.py

  3. Open browser dashboard:
     demo/frontend/index.html

## What Each Demo Shows

Terminal demo (agentOS_demo.py):
  Choose from 5 tasks. Each task shows:
  - Real-time access control decisions
  - Risk scores for every file operation
  - LLM processing the file content
  - Before and after diff of the file
  - Complete audit log at data/agentos.log

Browser dashboard (frontend/index.html):
  Connect to the running backend.
  Watch live events stream as agents execute.
  See counters for LLM calls, tool calls, blocks.

## Files
  agentOS_demo.py   — interactive terminal demo
  frontend/         — browser dashboard
  start_demo.sh     — Mac/Linux launcher
  start_demo.bat    — Windows launcher
