@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" demo.py --controller relay-imitation
) else (
  python demo.py --controller relay-imitation
)
if errorlevel 1 pause

