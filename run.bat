@echo off
REM First run: creates .venv, installs everything, then starts the app. Later runs just start it.
cd /d "%~dp0"

if exist .venv goto start

echo Creating virtual environment (Python 3.12 or 3.11 needed) ...
py -3.12 -m venv .venv 2>nul
if not exist .venv py -3.11 -m venv .venv 2>nul
if not exist .venv python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install -U pip

where nvidia-smi >nul 2>nul
if errorlevel 1 goto cpu
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
goto deps
:cpu
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
:deps
pip install -r requirements.txt
goto run

:start
call .venv\Scripts\activate.bat

:run
if not exist .env copy .env.example .env >nul
python -m app.server
pause
