@echo off
REM Internal helper, called by START_DEMO.bat and run_web_demo.bat. Nothing to install by hand:
REM downloads uv into .tools, which fetches a private Python 3.13 and the packages into this folder.
REM No admin rights needed, and it does not touch any Python already on the PC.
cd /d "%~dp0.."
if exist .venv\ready.txt exit /b 0

set "UV=%CD%\.tools\uv.exe"
set "UV_PYTHON_INSTALL_DIR=%CD%\.tools\python"
set "UV_CACHE_DIR=%CD%\.tools\cache"

if not exist "%UV%" (
    echo     downloading uv...
    if not exist .tools mkdir .tools
    curl.exe -L --fail --silent --show-error -o .tools\uv.zip https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip || exit /b 1
    tar -xf .tools\uv.zip -C .tools || exit /b 1
    del .tools\uv.zip
)

if exist .venv rmdir /s /q .venv
echo     getting Python 3.13...
"%UV%" venv .venv --python 3.13 --python-preference only-managed --quiet || exit /b 1
echo     installing packages, about 300 MB, a few minutes...
"%UV%" pip install --quiet --python .venv\Scripts\python.exe torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu || exit /b 1
"%UV%" pip install --quiet --python .venv\Scripts\python.exe -r requirements.txt || exit /b 1

echo     checking the install with one test flight, no graphics...
.venv\Scripts\python.exe demo\flightgear_bridge.py --controller ppo_upset --family upset --seed 3 --speed 1000 --hold 0 >nul 2>.tools\check.log || (
    type .tools\check.log
    exit /b 1
)
echo ok> .venv\ready.txt
exit /b 0
