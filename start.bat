@echo off
rem One-click start: activates the virtual environment, then starts the API, traffic replay, monitor and dashboard.
cd /d "%~dp0"
call .venv\Scripts\activate
python scripts\start_app.py %*
pause
