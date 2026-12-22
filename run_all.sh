#!/usr/bin/env bash
# Rebuild every table, picture, the notebook and the PDF from data/Loan_default.csv, then run all checks.
set -euo pipefail
cd "$(dirname "$0")"
python3 src/run_analysis.py
python3 src/guide_checks.py
python3 src/make_figures.py
python3 src/build_notebook.py
python3 src/make_policy_pdf.py
python3 src/render_policy_preview.py
python3 src/independent_check.py
python3 src/make_readme.py
python3 -m pytest -q
