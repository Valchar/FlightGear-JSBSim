@echo off
REM Beyond the Disconnect live demo: double-click this. It sets everything up on the first run, then flies the demo in FlightGear.
REM   START_DEMO.bat                          the 3 demos back to back: upset recovery, mass/CG change, heavy turbulence
REM   START_DEMO.bat --showcase --repeat      same, looping until the window is closed
REM   START_DEMO.bat --controller ppo_res --family turbulence --severity 5      (any flightgear_bridge.py options; see README)
title Beyond the Disconnect - live demo
cd /d "%~dp0"
if not exist demo\flightgear_bridge.py (
    echo This file has to run from the extracted folder.
    echo Right-click the downloaded zip, choose "Extract All", then run START_DEMO.bat inside the extracted folder.
    goto :fail
)

echo [1/3] Python environment ^(first run only: a few minutes^)
call scripts\setup_env.bat || goto :fail

echo [2/3] FlightGear
call :find_fg
if not defined FGEXE (
    where winget >nul 2>&1 || goto :no_winget
    echo     FlightGear is not installed. Installing it now: about 1.8 GB.
    echo     Click YES if Windows asks for permission.
    winget install --id FlightGear.FlightGear --exact --silent --accept-package-agreements --accept-source-agreements
    call :find_fg
)
if not defined FGEXE goto :no_fg
echo     using %FGEXE%

echo [3/3] Starting the demo. FlightGear opens; the flight starts once its scenery has loaded.
echo     Tip: press V in FlightGear to change the camera view. Close this window to stop.
set "ARGS=%*"
if "%~1"=="" set "ARGS=--showcase"
.venv\Scripts\python.exe demo\flightgear_bridge.py --launch --fgfs "%FGEXE%" %ARGS% || goto :fail
pause
exit /b 0

:find_fg
set "FGEXE="
if defined FGFS if exist "%FGFS%" set "FGEXE=%FGFS%"
if not defined FGEXE for /d %%D in ("%ProgramFiles%\FlightGear*") do if exist "%%D\bin\fgfs.exe" set "FGEXE=%%D\bin\fgfs.exe"
exit /b 0

:no_winget
echo     FlightGear is not installed and this PC has no winget to install it automatically.
echo     Opening the FlightGear download page: install it with the default options, then run START_DEMO.bat again.
start "" https://www.flightgear.org/download/
goto :fail

:no_fg
echo     FlightGear could not be found after installing.
echo     If it is installed somewhere unusual, run:  set FGFS=D:\path\to\fgfs.exe   then START_DEMO.bat again.
goto :fail

:fail
echo.
echo Something went wrong. Send a screenshot of this window.
pause
exit /b 1
