@echo off
setlocal

cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" run_ml_agents_pipeline.py
  exit /b %ERRORLEVEL%
)

where py >nul 2>nul
if %ERRORLEVEL%==0 (
  py run_ml_agents_pipeline.py
  exit /b %ERRORLEVEL%
)

where python >nul 2>nul
if %ERRORLEVEL%==0 (
  python run_ml_agents_pipeline.py
  exit /b %ERRORLEVEL%
)

echo No Python interpreter found. Configure .venv or add Python to PATH.
exit /b 1

