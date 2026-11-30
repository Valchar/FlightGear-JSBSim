@echo off
REM Optional browser demo, no FlightGear needed: two controllers side by side at http://localhost:8765
title Beyond the Disconnect - browser demo
cd /d "%~dp0"
call scripts\setup_env.bat || goto :fail
start "" http://localhost:8765
.venv\Scripts\python.exe demo\server.py
pause
exit /b 0

:fail
echo.
echo Something went wrong. Send a screenshot of this window.
pause
exit /b 1
