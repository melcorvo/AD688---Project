"""Project settings for the Module 2 data pipeline.

Everything that defines the study scope lives here, so the team can change the
career pathway, industry or date window in one place and rerun the pipeline:

    python scripts/fetch_jobs.py    # pull raw postings from the MET API
    python scripts/clean_jobs.py    # filter, clean, export CSV + data dictionary
    python scripts/make_figures.py  # market baseline charts
"""

from pathlib import Path

# --- Paths -------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"              # git-ignored
PROCESSED_DIR = ROOT / "data" / "processed"  # committed (small, derived)
FIGURES_DIR = ROOT / "figures"               # committed

RAW_JOBS_FILE = RAW_DIR / "job_facts_raw.jsonl.gz"
# Course dataset (US Jobs_2026, Parquet) - the instructor's fallback while the
# API is unavailable. Download the shared Drive folder and unzip it here.
JOBS2026_DIR = RAW_DIR / "Jobs_2026"
PULL_LOG_FILE = PROCESSED_DIR / "pull_log.csv"
CLEAN_FILE = PROCESSED_DIR / "business_analysis_jobs_clean.csv"
DICTIONARY_FILE = PROCESSED_DIR / "data_dictionary.csv"
PREP_LOG_FILE = PROCESSED_DIR / "prep_log.json"
MARKET_SUMMARY_FILE = PROCESSED_DIR / "market_summary.json"

# --- Study scope -------------------------------------------------------------
COUNTRY = "US"

# Industry: Computer Systems Design and Related Services (NAICS 2022, 4-digit)
NAICS_CODE = "5415"
NAICS_LABEL = "Computer Systems Design and Related Services"

# Posting window (inclusive years, UTC). Explicit years also override the
# API's default "recent days" window on the jobs collections. The course
# Jobs_2026 dataset covers January-October 2026.
YEAR_FROM = 2026
YEAR_TO = 2026

# Career pathway: Business Analysis. A posting belongs to the pathway when its
# title matches one of these roles. Order matters: the first match wins, so the
# more specific patterns come first (e.g. "business systems analyst" before
# the generic "systems analyst").
#
# Title rule: a title is included when (1) an authoritative source names it as
# a business-analysis or related analyst title - O*NET's "sample of reported
# job titles" for the occupations in our literature review, or the IIBA BABOK
# Guide v3 list of other titles business analysts hold - AND (2) its postings
# in NAICS 5415 describe analyst work. Candidates that failed (2) are listed in
# EXCLUDED_TITLES with the reason, so the choice is visible.
PATHWAY_NAME = "Business Analysis"
ROLES = [
    # (role, role_group, title regex (case-insensitive), source of the title)
    ("Business Systems Analyst", "Core", r"\bbusiness\s+systems?\s+analyst",
     "O*NET 15-1211.00 sample title; IIBA BABOK v3"),
    ("Business Analyst", "Core", r"\bbusiness\s+analyst",
     "O*NET 13-1111.00 sample title; IIBA BABOK v3"),
    ("Process & Requirements Analyst", "Core", r"\b(business\s+process|process|requirements?)\s+analyst",
     "IIBA BABOK v3 (process analyst, requirements engineer)"),
    ("Business Intelligence Analyst", "Adjacent", r"\b(business\s+intelligence|bi)\s+analyst",
     "O*NET 15-2051.01 (related occupation of Management Analysts)"),
    ("Data Analyst", "Adjacent", r"\bdata\s+analyst",
     "IIBA BABOK v3"),
    ("Product Analyst", "Adjacent", r"\bproduct\s+analyst",
     "Frequent analyst title in the data; analyst-level role in BABOK's product owner/manager function"),
    ("Systems Analyst", "Adjacent", r"\b(systems?|it|information\s+technology)\s+analyst",
     "O*NET 15-1211.00 sample titles (Systems, Computer Systems, Information Systems, IT Analyst)"),
]
# Titles that match a role pattern but are a different job.
EXCLUDE_TITLE_REGEX = r"\b(service|help)\s+desk\b"

# Candidate titles reviewed and left out (counts: non-duplicate NAICS 5415 postings, 2026).
EXCLUDED_TITLES = [
    ("Functional Analyst", "-", 7, "Not named by O*NET or BABOK; ERP-specific configuration roles (SAP, Workday)"),
    ("Applications Analyst", "O*NET 15-1211.00", 30, "Postings in this industry are clinical application support (e.g. Epic) and DevOps"),
    ("Programmer Analyst", "O*NET 15-1211.00", 17, "Postings are software development roles"),
    ("Management / Program Analyst", "O*NET 13-1111.00", 48, "Postings describe configuration, case or government program administration"),
    ("Requirements Engineer", "IIBA BABOK v3", 3, "All postings are automotive diagnostics (OBD) engineering"),
    ("Service / help desk process analyst", "-", 1, "IT support role; excluded by EXCLUDE_TITLE_REGEX"),
]

# Search phrases sent to the API (q searches title, company, description, SOC
# and NAICS text, so results are broad; the title regexes above decide).
API_QUERIES = [
    "business analyst",
    "business systems analyst",
    "business process analyst",
    "requirements analyst",
    "business intelligence analyst",
    "data analyst",
    "product analyst",
    "systems analyst",
    "it analyst",
]

# --- API pulling -------------------------------------------------------------
API_ENDPOINT = "job-facts"   # richest collection: education, experience, NAICS 2022
PAGE_SIZE = 500              # API maximum
MAX_PAGES_PER_QUERY = 40     # safety cap: 40 x 500 = 20,000 rows per query
REQUEST_PAUSE_SECONDS = 1.0  # be polite to the shared teaching API

# --- Cleaning rules ----------------------------------------------------------
# Annual salaries outside this range are treated as data-entry or parsing
# errors and set to missing (documented on the data preparation page).
SALARY_PLAUSIBLE_MIN = 20_000
SALARY_PLAUSIBLE_MAX = 500_000
EXPERIENCE_PLAUSIBLE_MAX = 25  # years

EXPERIENCE_BANDS = [  # (label, min_years_inclusive, max_years_inclusive)
    ("0-1 years", 0, 1),
    ("2-4 years", 2, 4),
    ("5-7 years", 5, 7),
    ("8+ years", 8, 99),
]

# Employer names: the source sometimes stores a careers-site domain or a
# run-together name. Standardise the ones that appear among top employers.
COMPANY_NAME_FIXES = {
    "Careers.pnc.com": "PNC",
    "Capitalone": "Capital One",
    "Captechconsulting": "CapTech Consulting",
    "Andurilindustries": "Anduril Industries",
    "Caci": "CACI",
    "Hyundaiautoeveramerica": "Hyundai AutoEver America",
    "Cityofphiladelphia": "City of Philadelphia",
    "Avepoint": "AvePoint",
}
# Job boards and staffing firms that repost other employers' jobs; treated as
# intermediaries (is_staffing_agency = True) even when the source flag is empty.
INTERMEDIARIES = {"Jobs via Dice", "Jobgether", "TEKsystems"}

# Salary chart: roles with fewer salaried postings than this are pooled into
# one "Other adjacent roles" box so no box rests on a handful of values.
MIN_SALARIES_PER_ROLE = 15
EDUCATION_ORDER = [
    "High school",
    "Certificate",
    "Associate",
    "Bachelor's",
    "Master's",
    "Doctorate",
    "Not stated",
]
