@echo off
setlocal
cd /d "%~dp0"
set PYTHONPATH=%CD%\src;%PYTHONPATH%

python -m deerflow_skills.qt_app
pause
