@echo off
rem One-click PDF -> de-identified Markdown pipeline (Windows).
rem Creates the app's own virtual environment (.venv) on first run,
rem installs requirements.txt into it, then runs inside it.
rem
rem   run.bat             defaults: convert + deid (LLM) + cleanup
rem   run.bat --no-llm    rules-only deid (no local LLM)
rem   run.bat --audit     also write *.audit.md keys
rem   run.bat --keep      keep the original outputs\*.md files
rem   run.bat --prune     drop outputs for PDFs no longer in inputs\
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo First run: creating the app environment in .venv ...
    python -m venv .venv || goto :err
    call ".venv\Scripts\python.exe" -m pip install --upgrade pip || goto :err
    call ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :err
)

call ".venv\Scripts\activate.bat"
python run_pipeline.py %*
echo.
pause
exit /b 0

:err
echo.
echo Environment setup failed - see the messages above.
pause
exit /b 1
