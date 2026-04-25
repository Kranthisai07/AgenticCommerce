@echo off
REM Launches the AgentOS backend and opens the browser dashboard.
REM Resolves paths via script location so it works from anywhere.

cd /d "%~dp0\.."

echo Starting AgentOS backend...
start /B uvicorn backend.main:app --reload --port 8000
echo Backend running at http://localhost:8000
echo.
echo Opening frontend...
start demo\frontend\index.html
echo.
echo Press Ctrl+C to stop the backend
pause
