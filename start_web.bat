@echo off
chcp 65001 >nul
echo.
echo   DeerFlow Communication Skills - Web UI
echo   ========================================
echo.
echo   Starting server at http://localhost:5000
echo   Press Ctrl+C to stop
echo.

cd /d "%~dp0src"

set PYTHON=C:\Users\lenovo\AppData\Local\Programs\Python\Python314\python.exe
"%PYTHON%" -m deerflow_skills.web.app

pause
