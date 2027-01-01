@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run run.bat once, close the app, then try again.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" training_transfer.py %*
set "code=%errorlevel%"
pause
exit /b %code%
