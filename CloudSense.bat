@echo off
REM Double-click to open the CloudSense dashboard. The first run sets everything up (a few minutes).
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo First run: creating the Python environment and installing packages. This takes a few minutes...
    python -m venv .venv
    if errorlevel 1 (
        echo.
        echo Python was not found. Install Python 3.10 or newer from python.org
        echo and tick "Add python.exe to PATH" during installation, then run this file again.
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo Installing packages failed - check your internet connection and run this file again.
        pause
        exit /b 1
    )
)

echo Starting the CloudSense dashboard - it opens in your browser. Close this window to stop it.
".venv\Scripts\python.exe" -m streamlit run dashboard.py
pause
