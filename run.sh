#!/usr/bin/env bash
# First run: creates .venv, installs everything, then starts the app. Later runs just start it.
set -e
cd "$(dirname "$0")"

PY=${PYTHON:-}
if [ -z "$PY" ]; then
  for c in python3.12 python3.11 python3; do
    if command -v "$c" >/dev/null 2>&1; then PY=$c; break; fi
  done
fi

if [ ! -d .venv ]; then
  echo "Creating virtual environment with $PY ($($PY --version))"
  "$PY" -m venv .venv
  . .venv/bin/activate
  python -m pip install -U pip
  if command -v nvidia-smi >/dev/null 2>&1; then
    pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
  else
    pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
  fi
  pip install -r requirements.txt
else
  . .venv/bin/activate
fi

[ -f .env ] || cp .env.example .env
python -m app.server
