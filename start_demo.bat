@echo off
echo Starting AgentOS backend...
start /B uvicorn backend.main:app --reload --port 8000
echo Backend running at http://localhost:8000
echo.
echo Opening frontend...
start demo_frontend/index.html
echo.
echo Press Ctrl+C to stop the backend
pause
