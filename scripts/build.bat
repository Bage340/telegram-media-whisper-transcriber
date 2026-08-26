@echo off
setlocal
cd /d "%~dp0\.."
if not exist ".venv\Scripts\python.exe" (
  echo Run scripts\setup_and_run.bat first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m pip install -e ".[build]"
if errorlevel 1 exit /b 1
set "GPU_ARGS="
if exist ".venv\Lib\site-packages\nvidia\cublas" set "GPU_ARGS=--collect-all nvidia.cublas --collect-all nvidia.cudnn"
".venv\Scripts\pyinstaller.exe" --noconfirm --clean --windowed --onedir --name "TelegramMediaTranscriber" --collect-all faster_whisper --collect-all ctranslate2 %GPU_ARGS% --paths src src\telegram_media_transcriber\__main__.py
if errorlevel 1 exit /b 1
echo Build created in dist\TelegramMediaTranscriber. Models are not bundled.
