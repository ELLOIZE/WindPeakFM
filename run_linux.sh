#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
  "${PYTHON:-python3}" -m venv .venv
fi
PY=.venv/bin/python
if [[ ! -f .venv/windpeak_ready ]]; then
  "$PY" -m pip install --upgrade pip
  "$PY" -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
  "$PY" -m pip install -r requirements.txt
  touch .venv/windpeak_ready
fi
"$PY" check.py cuda
case "${1:-auto}" in
    auto)
      [[ -e runs/benchmark.json ]] || "$PY" benchmark.py --device cuda
      "$PY" -u run.py --device cuda ;;
    smoke) "$PY" -u run.py --device cuda --smoke ;;
    benchmark) "$PY" -u benchmark.py --device cuda ;;
    validation) "$PY" -u run.py --device cuda --validate-only ;;
    full) "$PY" -u run.py --device cuda ;;
    *) echo "Use smoke, benchmark, validation, or full"; exit 2 ;;
esac
