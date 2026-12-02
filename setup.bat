@echo off
cd /d "%~dp0"
set "PY=python"
if exist "%USERPROFILE%\anaconda3\python.exe" set "PY=%USERPROFILE%\anaconda3\python.exe"
if not exist .venv "%PY%" -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip uninstall -y kernels
if not exist .env copy .env.example .env
.venv\Scripts\python.exe build_index.py
echo.
echo Setup finished. Put your Gemini key into .env, then double-click run.bat
pause
