@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo 请先按 README.md 创建开发环境。
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m uvicorn --app-dir app main:app --host 127.0.0.1 --port 18860
if errorlevel 1 pause
