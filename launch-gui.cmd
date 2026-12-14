@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
    echo Project Python was not found: .venv\Scripts\pythonw.exe
    echo Set up the virtual environment using the README.
    pause
    exit /b 1
)
start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0launch_gui.pyw"
if errorlevel 1 (
    echo Unable to start the COIN RUSH console.
    pause
)
