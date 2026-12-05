#!/usr/bin/env bash
# Rebuild the whole project in order: data -> figures -> model -> scorecard -> site -> report.
# Run from the project root with the virtual environment active:
#   source .venv/bin/activate && bash scripts/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export QUARTO_PYTHON="${QUARTO_PYTHON:-$(command -v python)}"

python scripts/clean_jobs.py          # Module 2: filter + clean (add --source api after an API pull)
python scripts/make_figures.py        # Module 2: market baseline charts
python scripts/salary_model.py        # Module 5: salary regression + cross-validation
quarto render skill_gap_analysis.qmd  # Module 3: writes data/processed/skill_gap.csv
python scripts/career_scorecard.py    # Module 5: multi-criteria scorecard (needs skill_gap.csv)
quarto render                         # website -> _site/
quarto render final_report.qmd --to docx
