#!/bin/bash
# Launches the AgentOS backend and opens the browser dashboard.
# Works regardless of where it's run from — resolves paths via script location.

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$( cd "$SCRIPT_DIR/.." && pwd )"
cd "$PROJECT_ROOT"

echo "Starting AgentOS backend..."
uvicorn backend.main:app --reload --port 8000 &
BACKEND_PID=$!
echo "Backend running at http://localhost:8000"
echo ""
echo "Opening frontend..."
open demo/frontend/index.html 2>/dev/null || \
  xdg-open demo/frontend/index.html 2>/dev/null || \
  echo "Open demo/frontend/index.html in your browser"
echo ""
echo "Press Ctrl+C to stop the backend"
wait $BACKEND_PID
