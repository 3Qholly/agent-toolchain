@echo off
setlocal
cd /d "%~dp0"
set PYTHONPATH=%CD%\src;%PYTHONPATH%

python --version >nul 2>nul
if errorlevel 1 (
    echo Python was not found on PATH.
    pause
    exit /b 1
)

python -c "import importlib.util as u; raise SystemExit(0 if (u.find_spec('PySide6') or u.find_spec('PyQt6') or u.find_spec('PyQt5')) else 1)"
if errorlevel 1 (
    echo Qt Python binding was not found.
    echo Install one binding first, for example:
    echo   pip install PySide6
    pause
    exit /b 1
)

for /f "delims=" %%P in ('python -c "import sys; from pathlib import Path; print(Path(sys.executable).with_name('pythonw.exe'))"') do set PYTHONW=%%P

if exist "%PYTHONW%" (
    start "" "%PYTHONW%" -m deerflow_skills.qt_app
) else (
    start "" python -m deerflow_skills.qt_app
)
