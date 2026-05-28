@echo off
setlocal
cd /d "%~dp0"

set APP_NAME=DeerFlowQt
set ENTRY=src\deerflow_skills\qt_app.py

python --version >nul 2>nul
if errorlevel 1 (
    echo Python was not found on PATH.
    pause
    exit /b 1
)

python -c "import importlib.util as u; raise SystemExit(0 if u.find_spec('PyInstaller') else 1)"
if errorlevel 1 (
    echo PyInstaller was not found.
    echo Install it first:
    echo   python -m pip install pyinstaller
    pause
    exit /b 1
)

python -c "import importlib.util as u; raise SystemExit(0 if (u.find_spec('PySide6') or u.find_spec('PyQt6') or u.find_spec('PyQt5')) else 1)"
if errorlevel 1 (
    echo Qt Python binding was not found.
    echo Install one binding first, for example:
    echo   python -m pip install PySide6
    pause
    exit /b 1
)

python -m PyInstaller ^
  --noconfirm ^
  --clean ^
  --windowed ^
  --name "%APP_NAME%" ^
  --paths "src" ^
  --collect-submodules deerflow_skills ^
  --exclude-module deerflow_skills.algorithm_extraction.test ^
  --add-data "src\deerflow_skills\web\templates;deerflow_skills\web\templates" ^
  --add-data "src\deerflow_skills\web\static;deerflow_skills\web\static" ^
  --hidden-import PyPDF2 ^
  --collect-submodules PyPDF2 ^
  --hidden-import scipy.io ^
  --hidden-import scipy.optimize ^
  --hidden-import matplotlib.backends.backend_qtagg ^
  "%ENTRY%"

if errorlevel 1 (
    echo.
    echo Build failed. Run this script from a Python 3.10-3.12 environment if Python 3.14 causes PyInstaller compatibility issues.
    pause
    exit /b 1
)

echo.
echo Build finished:
echo   dist\%APP_NAME%\%APP_NAME%.exe
echo.
echo Copy the whole folder below to another Windows computer:
echo   dist\%APP_NAME%
pause
