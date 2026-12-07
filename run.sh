#!/usr/bin/env bash
# One-click launcher for Mac/Linux. Usage: ./run.sh [full]
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv || exit 1
source .venv/bin/activate
if [ ! -f .venv/.installed ]; then
  pip install --upgrade pip
  if [ "$1" = "full" ]; then pip install -r requirements.txt; else pip install -r requirements-light.txt; fi || exit 1
  python -m spacy download en_core_web_sm
  touch .venv/.installed
fi
python -m streamlit run app.py
