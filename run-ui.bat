@echo off
REM ─────────────────────────────────────────────────────────────────────────
REM run-ui.bat — double-click this to start the local image generator web UI.
REM It uses the project's own venv Python (which has all the packages), so you
REM never have to activate anything or worry about the system Python 3.14.
REM ─────────────────────────────────────────────────────────────────────────

REM Move to this file's own folder no matter where it's launched from.
cd /d "%~dp0"

REM Make sure the venv exists before trying to use it.
if not exist ".\venv\Scripts\python.exe" (
    echo.
    echo ERROR: venv not found at .\venv\Scripts\python.exe
    echo The project setup may be incomplete.
    echo.
    pause
    exit /b 1
)

echo Starting the Text-to-Image web UI...
echo It will open in your browser at http://127.0.0.1:7860
echo Close this window (or press Ctrl+C) to stop the server.
echo.

REM Launch the Gradio app with the venv's Python.
".\venv\Scripts\python.exe" app.py

REM Keep the window open if the app exits or errors, so you can read the message.
echo.
pause
