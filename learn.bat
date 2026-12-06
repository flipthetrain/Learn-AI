@echo off
REM Start the Learn-AI interactive curriculum (Windows Command Prompt).
REM   learn.bat            continue where you left off
REM   learn.bat --list     any learn.py option works (see --help)
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
chcp 65001 >nul

set "PY="
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>&1 && set "PY=.venv\Scripts\python.exe"
)
if not defined PY (
    py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>&1 && set "PY=py -3"
)
if not defined PY (
    python -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>&1 && set "PY=python"
)
if not defined PY (
    echo Learn-AI needs Python 3.11 or newer.
    echo Install it from https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^) and run learn.bat again.
    pause
    exit /b 1
)

%PY% learn.py %*
endlocal
