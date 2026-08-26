@echo off
setlocal
cd /d "%~dp0\.."
if not exist ".venv\Scripts\python.exe" (
  echo Run scripts\setup_and_run.bat first, then close the application.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m pip install -e ".[gpu]"
if errorlevel 1 (
  echo GPU runtime installation failed. Review docs\CUDA.md.
  pause
  exit /b 1
)
echo NVIDIA CUDA runtime libraries were installed into the virtual environment.
echo Restart the application to run the CUDA preflight again.
pause

