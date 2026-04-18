#!/bin/bash
echo "Starting AgentOS backend..."
uvicorn backend.main:app --reload --port 8000 &
BACKEND_PID=$!
echo "Backend running at http://localhost:8000"
echo ""
echo "Opening frontend..."
open demo_frontend/index.html 2>/dev/null || \
  xdg-open demo_frontend/index.html 2>/dev/null || \
  echo "Open demo_frontend/index.html in your browser"
echo ""
echo "Press Ctrl+C to stop the backend"
wait $BACKEND_PID
