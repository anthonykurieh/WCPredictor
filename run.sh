#!/usr/bin/env bash
# Launch the WC Predictor dashboard from anywhere.
cd "$(dirname "$0")" || exit 1
exec ./.venv/bin/streamlit run wcpredictor/app/streamlit_app.py "$@"
