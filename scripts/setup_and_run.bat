@echo off
setlocal
cd /d "%~dp0\.."

where py >nul 2>nul
if errorlevel 1 (
  echo Python launcher was not found. Install Python 3.11-3.13 from python.org.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  py -3.13 -m venv .venv 2>nul || py -3 -m venv .venv
  if errorlevel 1 exit /b 1
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
)

".venv\Scripts\python.exe" -c "import telegram_media_transcriber, PySide6, faster_whisper" >nul 2>nul
if errorlevel 1 (
  echo Installing application dependencies. This is required only for a new or incomplete environment.
  ".venv\Scripts\python.exe" -m pip install -e .
  if errorlevel 1 (
    echo Dependency installation failed. Check the network and the troubleshooting guide.
    pause
    exit /b 1
  )
)

where ffmpeg >nul 2>nul
if errorlevel 1 echo Note: FFmpeg CLI is not on PATH. Most files use faster-whisper's bundled decoder.

start "" ".venv\Scripts\pythonw.exe" -m telegram_media_transcriber
