# AD688 Project: Business Analysis Careers in Computer Systems Design

Career evaluation of the Business Analysis pathway in Computer Systems Design and Related Services (NAICS 5415), built as a Quarto website with a Word report. AD688 Business Running Case, Boston University Metropolitan College.

**Team:** Melany Corvo (Modules 1 and 3) and Anel Shaikova (Modules 2 and 5); Modules 4 and 6 shared.

## What is in the repository

| Path | Contents |
|---|---|
| `*.qmd` | Website pages: introduction, data preparation, market baseline, skill gaps, career evaluation, final analytics, recommendations |
| `final_report.qmd` / `final_report.docx` | Final Word report |
| `scripts/` | Data pipeline and analysis (see below); study scope is set in `scripts/config.py` |
| `data/processed/` | Cleaned dataset, data dictionary, pipeline logs and analysis results |
| `data/external/` | BLS employment projections used in the career scorecard (with source URLs) |
| `figures/` | Charts as PNG (report, slides) and Plotly JSON (website) |
| `_freeze/` | Saved page outputs, so the site renders without re-running Python |

Raw data (`data/raw/`), the private `.env` with the API key, and the rendered site (`_site/`) are not committed.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Course dataset: unzip the shared Jobs_2026 folder into data/raw/Jobs_2026/
bash scripts/run_all.sh
```

`run_all.sh` runs, in order: `clean_jobs.py` (filter and clean), `make_figures.py` (market baseline charts), `salary_model.py` (salary regression), the skill-gap page (writes `skill_gap.csv`), `career_scorecard.py` (multi-criteria scorecard), the website and the Word report.

When the MET Career Compass API is available, copy `.env.example` to `.env`, add your key, and run `python scripts/fetch_jobs.py` followed by `python scripts/clean_jobs.py --source api`.

## Publish the website

```bash
quarto publish gh-pages
```
