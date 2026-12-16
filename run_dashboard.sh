#!/usr/bin/env bash
# Open the CloudSense dashboard (macOS / Linux). The first run sets everything up.
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
    echo "First run: creating the Python environment and installing packages..."
    python3 -m venv .venv
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install -r requirements.txt
fi
exec .venv/bin/python -m streamlit run dashboard.py
