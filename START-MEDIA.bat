@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe python -m venv .venv
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pip install -r requirements-media.txt
if errorlevel 1 goto fail
set DOUBT_AI=0
.venv\Scripts\python.exe run.py --open
goto end
:fail
echo Installation failed. Check Python and internet access.
:end
pause
