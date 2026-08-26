@echo off
setlocal
cd /d "%~dp0\.."
if not exist ".venv\Scripts\pythonw.exe" (
  echo The virtual environment is missing. Run scripts\setup_and_run.bat first.
  pause
  exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" -m telegram_media_transcriber

