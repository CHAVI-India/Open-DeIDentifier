#!/bin/sh
# One-click PDF -> de-identified Markdown pipeline (Ubuntu/Linux).
# Creates the app's own virtual environment (.venv) on first run,
# installs requirements.txt into it, then runs inside it.
#
#   ./run.sh              defaults: convert + deid (LLM) + cleanup
#   ./run.sh --no-llm     rules-only deid (no local LLM)
#   ./run.sh --audit      also write *.audit.md keys
#   ./run.sh --keep       keep the original outputs/*.md files
#   ./run.sh --prune      drop outputs for PDFs no longer in inputs/
cd "$(dirname "$0")" || exit 1

if command -v python3 >/dev/null 2>&1; then
    PY=python3
else
    PY=python
fi

if [ ! -x ".venv/bin/python" ]; then
    echo "First run: creating the app environment in .venv ..."
    "$PY" -m venv .venv || {
        echo "venv creation failed - on Ubuntu install it first:"
        echo "  sudo apt install python3-venv"
        exit 1
    }
    ./.venv/bin/python -m pip install --upgrade pip
    ./.venv/bin/python -m pip install -r requirements.txt || exit 1
fi

. ./.venv/bin/activate
exec python run_pipeline.py "$@"
