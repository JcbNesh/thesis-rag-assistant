@echo off
REM ===== One-time setup for the RAG demo (Windows) =====
cd /d "%~dp0"

REM 1) Find Python (Anaconda if installed, otherwise "python" from PATH)
set "PY=python"
if exist "%USERPROFILE%\anaconda3\python.exe" set "PY=%USERPROFILE%\anaconda3\python.exe"

REM 2) Create a private virtual environment in .venv (only the first time)
if not exist .venv "%PY%" -m venv .venv

REM 3) Download and install all libraries listed in requirements.txt
REM    (streamlit, pypdf, sentence-transformers + torch, faiss-cpu, google-genai, python-dotenv)
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt

REM 4) Remove the optional "kernels" package (Windows Smart App Control blocks it)
.venv\Scripts\python.exe -m pip uninstall -y kernels

REM 5) Create .env from the template (you paste your API key there)
if not exist .env copy .env.example .env

REM 6) Read the PDFs in data\ and build the FAISS index
.venv\Scripts\python.exe build_index.py

echo.
echo Setup finished. Put your Gemini key into .env, then double-click run.bat
pause
