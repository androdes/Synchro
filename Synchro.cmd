@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
if exist "venv\Scripts\python.exe" (
  "venv\Scripts\python.exe" windows_studio.py %*
  goto end
)
for %%V in (3.12 3.11) do (
  py -%%V -c "import sys" >nul 2>&1 && (
    py -%%V windows_studio.py %*
    goto end
  )
)
python windows_studio.py %*
:end
if errorlevel 1 (
  echo Synchro could not start. Install Python 3.12 x64 or check the error above.
  if not defined CI pause
  exit /b 1
)
