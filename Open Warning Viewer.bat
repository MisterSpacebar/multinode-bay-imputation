@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
    ".venv\Scripts\pythonw.exe" -m trustworthy.warning_viewer
) else if exist "venv\Scripts\pythonw.exe" (
    "venv\Scripts\pythonw.exe" -m trustworthy.warning_viewer
) else (
    py -3 -m trustworthy.warning_viewer
    if errorlevel 1 pause
)
