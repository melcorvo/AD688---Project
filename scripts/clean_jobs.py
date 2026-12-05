"""Step 2 - filter and clean job postings; export the analysis dataset.

Two interchangeable sources feed the same cleaning rules:

  --source jobs2026  the course dataset (US Jobs_2026, Parquet), unzipped into
                     data/raw/Jobs_2026/  [default while the API is down]
  --source api       data/raw/job_facts_raw.jsonl.gz from scripts/fetch_jobs.py

Output: data/processed/business_analysis_jobs_clean.csv
        data/processed/data_dictionary.csv
        data/processed/prep_log.json   (filter funnel + every cleaning decision)

Usage:
    python scripts/clean_jobs.py                  # course dataset
    python scripts/clean_jobs.py --source api     # after an API pull
"""

import argparse
import glob
import gzip
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------
MISSING_TOKENS = {"", "[none]", "none", "null", "nan", "n/a", "unclassified", "[]"}


def is_blank(value) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    if isinstance(value, (list, dict, tuple, np.ndarray)):
        return len(value) == 0
    return str(value).strip().lower() in MISSING_TOKENS


def as_list(value) -> list:
    """Lists arrive as Python/NumPy lists, JSON text, or ' | '-separated text."""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if is_blank(value):
        return []
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("["):
            try:
                value = json.loads(text)
            except ValueError:
                value = re.split(r"\s*[|;]\s*", text.strip("[]"))
        else:
            value = re.split(r"\s*[|;]\s*", text)
    if not isinstance(value, list):
        value = [value]
    items = []
    for item in value:
        if isinstance(item, dict):
            item = item.get("name") or item.get("skill") or item.get("label")
        if not is_blank(item):
            items.append(str(item).strip().strip('"'))
    return list(dict.fromkeys(items))


def first(value):
    items = as_list(value)
    return items[0] if items else None


def as_number(value):
    if is_blank(value):
        return np.nan
    try:
        return float(str(value).replace(",", "").replace("$", ""))
    except ValueError:
        return np.nan


def as_code(value, digits: int):
    """Industry codes may arrive as 541511, 541511.0 or '541511'."""
    if is_blank(value):
        return None
    text = re.sub(r"\.0+$", "", str(value).strip())
    text = re.sub(r"[^0-9]", "", text)
    return text[:digits] if len(text) >= digits else None


def clean_text(value):
    if is_blank(value):
        return None
    return re.sub(r"\s+", " ", str(value)).strip()


def joined(value):
    return " | ".join(as_list(value)) or None


# ---------------------------------------------------------------------------
# Field normalisers (shared by both sources)
# ---------------------------------------------------------------------------
PERIOD_FACTORS = {"hour": 2080, "day": 260, "week": 52, "month": 12, "year": 1}
PERIOD_MAX_RAW = {"hour": 1_000, "day": 3_000, "week": 10_000, "month": 50_000, "year": np.inf}


def period_key(period) -> str:
    text = str(period or "").lower()
    for key in PERIOD_FACTORS:
        if key in text:
            return key
    return "year"


def annualise(value: float, period) -> float:
    if np.isnan(value):
        return np.nan
    key = period_key(period)
    if key != "year" and value < PERIOD_MAX_RAW[key]:
        return value * PERIOD_FACTORS[key]
    return value


def normalise_remote(value) -> str:
    text = str(value or "").lower()
    if "hybrid" in text:
        return "Hybrid"
    if "not remote" in text or "onsite" in text or "on-site" in text or "on site" in text:
        return "Onsite"
    if "remote" in text:
        return "Remote"
    return "Not stated"


def normalise_employment(value) -> str:
    text = str(value or "").lower()
    if "intern" in text:
        return "Internship"
    if "full" in text and "part" in text:
        return "Full- or part-time"
    if "full" in text:
        return "Full-time"
    if "part" in text:
        return "Part-time"
    if "contract" in text or "temp" in text:
        return "Contract / temporary"
    return "Not stated"


def normalise_education(value) -> str:
    text = str(value or "").lower()
    if any(w in text for w in ("ph.d", "phd", "doctor", "professional degree")):
        return "Doctorate"
    if "master" in text:
        return "Master's"
    if "bachelor" in text:
        return "Bachelor's"
    if "associate" in text:
        return "Associate"
    if "nondegree" in text or "non-degree" in text or "certificate" in text:
        return "Certificate"
    if "high school" in text or "ged" in text:
        return "High school"
    return "Not stated"


SENIOR_PATTERN = re.compile(r"\b(senior|sr\.?|lead|principal|staff|manager|director|head|iii|iv)\b", re.I)
JUNIOR_PATTERN = re.compile(r"\b(intern|internship|junior|jr\.?|associate|entry[- ]level|graduate|i)\b", re.I)


def seniority_from_title(title) -> str:
    """Senior/Lead wins over Junior ("Sr. Associate" is senior); otherwise Mid/unspecified."""
    text = str(title or "")
    if SENIOR_PATTERN.search(text):
        return "Senior/Lead"
    if JUNIOR_PATTERN.search(text):
        return "Junior/Associate"
    return "Mid/unspecified"


def experience_band(years: float) -> str:
    if np.isnan(years):
        return "Not stated"
    for label, low, high in C.EXPERIENCE_BANDS:
        if low <= years <= high:
            return label
    return "Not stated"


ROLE_PATTERNS = [(role, group, re.compile(pattern, re.I)) for role, group, pattern, _ in C.ROLES]
EXCLUDE_PATTERN = re.compile(C.EXCLUDE_TITLE_REGEX, re.I)


def match_role(*titles):
    if any(isinstance(t, str) and EXCLUDE_PATTERN.search(t) for t in titles):
        return None, None
    for title in titles:
        if not isinstance(title, str) or not title:
            continue
        for role, group, pattern in ROLE_PATTERNS:
            if pattern.search(title):
                return role, group
    return None, None


# ---------------------------------------------------------------------------
# Source 1: MET API job-facts records (JSONL from fetch_jobs.py)
# ---------------------------------------------------------------------------
def pick(record: dict, *keys):
    metch = record.get("metch_payload") or {}
    for key in keys:
        for source in (record, metch):
            if key in source and not is_blank(source[key]):
                return source[key]
    return None


def flatten_api(record: dict) -> dict:
    title_raw = clean_text(pick(record, "title_raw", "TITLE_RAW", "title"))
    title_clean = clean_text(pick(record, "title_clean", "TITLE_CLEAN", "title_name", "TITLE_NAME"))
    role, role_group = match_role(title_raw, title_clean)
    period = pick(record, "ORIGINAL_PAY_PERIOD", "salary_period")
    naics_code = pick(record, "naics_code", "NAICS_2022_6", "NAICS6")
    return {
        "job_id": pick(record, "job_id", "ID"),
        "country": pick(record, "countryiso"),
        "posted_at": pick(record, "posted_at", "POSTED"),
        "expires_at": pick(record, "EXPIRED"),
        "title_raw": title_raw,
        "title_clean": title_clean,
        "role": role,
        "role_group": role_group,
        "company_name": clean_text(pick(record, "company_name", "COMPANY_NAME", "COMPANY_RAW")),
        "is_staffing_agency": pick(record, "COMPANY_IS_STAFFING"),
        "city": clean_text(pick(record, "city", "CITY_NAME")),
        "state_code": clean_text(pick(record, "state_code")),
        "state_name": clean_text(pick(record, "state_name", "STATE_NAME")),
        "msa_name": clean_text(pick(record, "msa_name", "MSA_NAME")),
        "remote_type": normalise_remote(pick(record, "remote_type", "REMOTE_TYPE_NAME")),
        "employment_type": normalise_employment(pick(record, "employment_type", "EMPLOYMENT_TYPE_NAME")),
        "is_internship": pick(record, "IS_INTERNSHIP"),
        "salary_period_original": period_key(period) if period is not None else None,
        "salary_min": annualise(as_number(pick(record, "SALARY_FROM", "salary_from")), period),
        "salary_max": annualise(as_number(pick(record, "SALARY_TO", "salary_to")), period),
        "salary_point": annualise(as_number(pick(record, "SALARY")), period),
        "salary_source": "api_annualised",
        "min_years_experience": as_number(pick(record, "MIN_YEARS_EXPERIENCE")),
        "max_years_experience": as_number(pick(record, "MAX_YEARS_EXPERIENCE")),
        "min_education": normalise_education(pick(record, "MIN_EDULEVELS_NAME", "EDUCATION_LEVELS_NAME")),
        "naics4": as_code(pick(record, "NAICS_2022_4", "NAICS4") or naics_code, 4),
        "naics4_name": clean_text(pick(record, "NAICS_2022_4_NAME", "NAICS4_NAME")),
        "naics6": as_code(naics_code, 6),
        "naics6_name": clean_text(pick(record, "naics_name", "NAICS_2022_6_NAME", "NAICS6_NAME")),
        "naics_source": "posting",
        "employer_naics4": None,
        "soc_code": clean_text(pick(record, "soc_code", "SOC_2021_5")),
        "soc_name": clean_text(pick(record, "soc_name", "SOC_2021_5_NAME")),
        "occupation_name": clean_text(pick(record, "LOT_V6_OCCUPATION_NAME", "LOT_OCCUPATION_NAME", "onet_name")),
        "skills": joined(pick(record, "skill_names", "SKILLS_NAME")),
        "specialized_skills": joined(pick(record, "SPECIALIZED_SKILLS_NAME")),
        "software_skills": joined(pick(record, "SOFTWARE_SKILLS_NAME")),
        "certifications": joined(pick(record, "CERTIFICATIONS_NAME")),
        **benefit_flags(pick(record, "body", "BODY", "description")),
    }


def from_api(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    funnel = [{"step": "Raw records pulled from the MET API (all search phrases)", "rows": len(records)}]
    df = pd.DataFrame([flatten_api(r) for r in records])

    def keep(mask, step):
        nonlocal df
        df = df[mask].copy()
        funnel.append({"step": step, "rows": len(df)})

    keep(~df["job_id"].duplicated(), "Unique postings (same job found by several phrases removed)")
    keep(df["country"].fillna(C.COUNTRY).eq(C.COUNTRY), f"Located in {C.COUNTRY}")
    keep(df["role"].notna(), f"Title matches a {C.PATHWAY_NAME} role")
    keep(df["naics4"].eq(C.NAICS_CODE), f"Industry NAICS {C.NAICS_CODE} ({C.NAICS_LABEL})")
    source = {"type": "api", "name": "MET Career Compass API", "detail": f"{C.API_ENDPOINT} collection, file {path.name}"}
    return df, funnel, source


# ---------------------------------------------------------------------------
# Source 2: course dataset US Jobs_2026 (Parquet)
# ---------------------------------------------------------------------------
J26_COLUMNS = [
    "ID", "POSTED", "EXPIRED", "TITLE_RAW", "TITLE_CLEAN", "COMPANY_NAME", "COMPANY_IS_STAFFING",
    "EMPLOYER_IS_STAFFING", "IS_DUPLICATE", "CLASSIFICATIONS", "V3_EMPLOYER_NAICS_CODE",
    "V3_EMPLOYER_NAICS_NAME", "GEOGRAPHY", "CITY_NAMES", "MSA_NAMES", "REMOTE_TYPES", "JOB_TYPES",
    "SALARY", "SALARY_FROM", "SALARY_TO", "NORMALIZED_SALARY", "NORMALIZED_SALARY_FROM",
    "NORMALIZED_SALARY_TO", "ORIGINAL_PAY_PERIOD", "SALARY_NORMALIZATION_STATUS",
    "MIN_YEARS_EXPERIENCE", "MAX_YEARS_EXPERIENCE", "REQUIRED_EXPERIENCE_MIN_YEARS",
    "REQUIRED_EXPERIENCE_MAX_YEARS", "MIN_EDULEVELS_NAME", "REQUIRED_EDUCATION_MIN",
    "DIM_EXPERIENCE_STATUS", "DIM_EDUCATION_STATUS",
    "V3_SOURCE_SOC_CODE", "V3_SOURCE_SOC_NAME", "METEOR_V6_OCCUPATION_NAME", "SKILLS_NAME",
    "SPECIALIZED_SKILLS_NAME", "SOFTWARE_SKILLS_NAME", "CERTIFICATIONS_NAME",
]
# Pay text the dataset could not normalise is used only when it already reads
# as an annual amount (checked against the plausible range later).
RAW_SALARY_STATUSES = {"unknown_period", "multiple_offers_or_conflicts"}


def naics_from_classifications(text):
    """Return {4: (code, name), 6: (code, name)} from the CLASSIFICATIONS JSON."""
    out = {}
    try:
        items = json.loads(text) if isinstance(text, str) else []
    except ValueError:
        items = []
    for item in items:
        if item.get("system") != "NAICS":
            continue
        code = str(item.get("code", ""))
        if len(code) in (4, 6) and len(code) not in out:
            out[len(code)] = (code, clean_text(item.get("name")))
    return out


def place_from_geography(text):
    try:
        items = json.loads(text) if isinstance(text, str) else []
    except ValueError:
        items = []
    place = {}
    for kind in ("parsed_worksite", "reported_worksite", "reference_geography"):
        for item in items:
            if item.get("kind") != kind:
                continue
            for key, field in (("city", "city"), ("state_code", "state_code"), ("state_name", "state"), ("msa_name", "msa")):
                if key not in place and not is_blank(item.get(field)):
                    place[key] = clean_text(item.get(field))
    return place


def flatten_j26(row) -> dict:
    naics = naics_from_classifications(row.CLASSIFICATIONS)
    emp4 = as_code(row.V3_EMPLOYER_NAICS_CODE, 4)
    emp6 = as_code(row.V3_EMPLOYER_NAICS_CODE, 6)
    naics_source = "posting" if 4 in naics else ("employer" if emp4 else None)
    naics4 = naics[4][0] if 4 in naics else emp4
    # 6-digit detail must sit inside the chosen 4-digit industry
    if 6 in naics and naics[6][0].startswith(naics4 or "-"):
        naics6, naics6_name = naics[6]
    elif emp6 and emp4 == naics4:
        naics6, naics6_name = emp6, clean_text(row.V3_EMPLOYER_NAICS_NAME)
    else:
        naics6, naics6_name = None, None
    place = place_from_geography(row.GEOGRAPHY)

    if not is_blank(row.NORMALIZED_SALARY):
        sal = (as_number(row.NORMALIZED_SALARY_FROM), as_number(row.NORMALIZED_SALARY_TO),
               as_number(row.NORMALIZED_SALARY), "dataset_normalised")
    elif row.SALARY_NORMALIZATION_STATUS in RAW_SALARY_STATUSES and not is_blank(row.SALARY):
        sal = (as_number(row.SALARY_FROM), as_number(row.SALARY_TO), as_number(row.SALARY), "raw_assumed_annual")
    else:
        sal = (np.nan, np.nan, np.nan, None)

    job_types = as_list(row.JOB_TYPES)
    staffing = row.COMPANY_IS_STAFFING if not is_blank(row.COMPANY_IS_STAFFING) else row.EMPLOYER_IS_STAFFING
    min_exp = as_number(row.MIN_YEARS_EXPERIENCE)
    max_exp = as_number(row.MAX_YEARS_EXPERIENCE)
    if np.isnan(min_exp):
        min_exp = as_number(row.REQUIRED_EXPERIENCE_MIN_YEARS)
    if np.isnan(max_exp):
        max_exp = as_number(row.REQUIRED_EXPERIENCE_MAX_YEARS)
    education = normalise_education(row.MIN_EDULEVELS_NAME if not is_blank(row.MIN_EDULEVELS_NAME)
                                    else row.REQUIRED_EDUCATION_MIN)
    # The provider fills "0-1 years" and "High school" when the posting states
    # nothing; its own *_STATUS columns mark these as not_stated.
    exp_placeholder = row.DIM_EXPERIENCE_STATUS == "not_stated" and not (np.isnan(min_exp) and np.isnan(max_exp))
    edu_placeholder = row.DIM_EDUCATION_STATUS == "not_stated" and education != "Not stated"
    if exp_placeholder:
        min_exp = max_exp = np.nan
    if edu_placeholder:
        education = "Not stated"
    return {
        "job_id": row.ID,
        "country": "US",
        "posted_at": row.POSTED,
        "expires_at": row.EXPIRED,
        "title_raw": clean_text(row.TITLE_RAW),
        "title_clean": clean_text(row.TITLE_CLEAN),
        "role": row.role,
        "role_group": row.role_group,
        "company_name": clean_text(row.COMPANY_NAME),
        "is_staffing_agency": staffing,
        "city": place.get("city") or clean_text(first(row.CITY_NAMES)),
        "state_code": place.get("state_code"),
        "state_name": place.get("state_name"),
        "msa_name": place.get("msa_name") or clean_text(first(row.MSA_NAMES)),
        "remote_type": normalise_remote(first(row.REMOTE_TYPES)),
        "employment_type": normalise_employment(" / ".join(job_types)),
        "is_internship": any("intern" in j.lower() for j in job_types),
        "salary_period_original": clean_text(row.ORIGINAL_PAY_PERIOD),
        "salary_min": sal[0],
        "salary_max": sal[1],
        "salary_point": sal[2],
        "salary_source": sal[3],
        "_raw_salary": as_number(row.SALARY),  # kept only to document the hourly/annual mix
        "_exp_placeholder": exp_placeholder,
        "_edu_placeholder": edu_placeholder,
        "min_years_experience": min_exp,
        "max_years_experience": max_exp,
        "min_education": education,
        "naics4": naics4,
        "naics4_name": naics[4][1] if 4 in naics else (C.NAICS_LABEL if emp4 == C.NAICS_CODE else None),
        "naics6": naics6,
        "naics6_name": naics6_name,
        "naics_source": naics_source,
        "employer_naics4": emp4,
        "soc_code": clean_text(row.V3_SOURCE_SOC_CODE),
        "soc_name": clean_text(row.V3_SOURCE_SOC_NAME),
        "occupation_name": clean_text(row.METEOR_V6_OCCUPATION_NAME),
        "skills": joined(row.SKILLS_NAME),
        "specialized_skills": joined(row.SPECIALIZED_SKILLS_NAME),
        "software_skills": joined(row.SOFTWARE_SKILLS_NAME),
        "certifications": joined(row.CERTIFICATIONS_NAME),
        **benefit_flags(row.BODY),
    }


# Perks advertised in the job text (case-insensitive). Each flag marks that the
# posting mentions the benefit at all; absence can also mean a short ad.
BENEFIT_PATTERNS = {
    "benefit_health": r"\b(?:health|medical|dental|vision)\b[^.]{0,40}\b(?:insurance|coverage|benefits?|plans?)\b|\bmedical, dental",
    "benefit_retirement": r"401\s*\(?k\)?|retirement (?:plan|savings|benefits?)|pension",
    "benefit_bonus": r"\bbonus(?:es)?\b|incentive (?:pay|plan|compensation)",
    "benefit_time_off": r"paid time off|\bPTO\b|paid vacation|paid holidays|parental leave|paid leave",
    "benefit_learning": r"tuition (?:reimbursement|assistance)|education(?:al)? (?:assistance|reimbursement)"
                        r"|professional development|certification reimbursement|learning (?:budget|stipend)",
    "benefit_equity": r"\b(?:stock options?|equity|RSUs?|ESPP|employee stock)\b",
}
BENEFIT_RE = {k: re.compile(p, re.I) for k, p in BENEFIT_PATTERNS.items()}


def benefit_flags(text) -> dict:
    text = text if isinstance(text, str) else ""
    flags = {k: bool(text) and bool(rx.search(text)) for k, rx in BENEFIT_RE.items()}
    flags["n_benefits"] = int(sum(flags.values()))
    flags["has_description"] = bool(text)
    flags["description_length"] = len(text) if text else None  # longer ads mention more perks
    return flags


def from_jobs2026(folder: Path):
    import pyarrow.parquet as pq

    files = sorted(glob.glob(str(folder / "jobs_2026_part_*.parquet")))
    if not files:
        raise SystemExit(f"No jobs_2026_part_*.parquet files in {folder}. Download and unzip the course dataset there.")
    total, matched, monthly = 0, [], []
    for path in files:  # filter by title file by file to keep memory small
        part = pq.read_table(path, columns=J26_COLUMNS).to_pandas()
        total += len(part)
        monthly.append(part["POSTED"].astype(str).str[:7].value_counts())
        roles = [match_role(a, b) for a, b in zip(part["TITLE_RAW"], part["TITLE_CLEAN"])]
        part["role"] = [r for r, _ in roles]
        part["role_group"] = [g for _, g in roles]
        keep = part["role"].notna().to_numpy()
        # Job text is large: read it only for the candidate postings
        part["BODY"] = None
        if keep.any():
            body = pq.read_table(path, columns=["BODY"]).column("BODY").to_pandas()
            part.loc[keep, "BODY"] = body[keep].values
        matched.append(part[keep])
    raw = pd.concat(matched, ignore_index=True)
    funnel = [
        {"step": "All postings in the course dataset (US, 2026)", "rows": total},
        {"step": f"Title matches a {C.PATHWAY_NAME} role", "rows": len(raw)},
    ]
    df = pd.DataFrame([flatten_j26(r) for r in raw.itertuples(index=False)])
    df["_dataset_duplicate"] = raw["IS_DUPLICATE"].fillna(False).astype(bool).values

    in_industry = df["naics4"].eq(C.NAICS_CODE)
    df = df[in_industry].copy()
    funnel.append({"step": f"Industry NAICS {C.NAICS_CODE} (posting code, else employer code)", "rows": len(df)})
    df = df[~df["_dataset_duplicate"]].copy()
    funnel.append({"step": "Not flagged as a duplicate by the dataset", "rows": len(df)})
    df = df[~df["job_id"].duplicated()].drop(columns="_dataset_duplicate")
    funnel.append({"step": "Unique posting ids", "rows": len(df)})
    readme = (folder / "README.md").read_text().splitlines()[0].lstrip("# ") if (folder / "README.md").exists() else ""
    all_by_month = pd.concat(monthly).groupby(level=0).sum().sort_index()
    source = {"type": "jobs2026", "name": "MET Career Compass course dataset", "detail": readme,
              "files": len(files), "all_postings_by_month": {k: int(v) for k, v in all_by_month.items()}}
    return df, funnel, source


# ---------------------------------------------------------------------------
# Shared cleaning
# ---------------------------------------------------------------------------
def as_bool(series: pd.Series) -> pd.Series:
    mapping = {"true": True, "1": True, "yes": True, "false": False, "0": False, "no": False}
    return series.map(lambda v: mapping.get(str(v).strip().lower()) if not is_blank(v) else None)


def clean(df: pd.DataFrame, funnel: list) -> tuple:
    decisions = {}

    df["posted_at"] = pd.to_datetime(df["posted_at"], errors="coerce", utc=True)
    df["expires_at"] = pd.to_datetime(df["expires_at"], errors="coerce", utc=True)
    df = df[df["posted_at"].dt.year.between(C.YEAR_FROM, C.YEAR_TO)].copy()
    years = f"{C.YEAR_FROM}" if C.YEAR_FROM == C.YEAR_TO else f"{C.YEAR_FROM}-{C.YEAR_TO}"
    funnel.append({"step": f"Posted in {years}", "rows": len(df)})

    dup_key = (df["title_raw"].str.lower().fillna("") + "|" + df["company_name"].str.lower().fillna("")
               + "|" + df["city"].str.lower().fillna("") + "|" + df["posted_at"].dt.strftime("%Y-%m-%d").fillna(""))
    df = df[~dup_key.duplicated()].copy()
    funnel.append({"step": "Near-duplicates removed (same title, employer, city and day)", "rows": len(df)})

    # Dates
    df["posted_date"] = df["posted_at"].dt.date
    df["posted_month"] = df["posted_at"].dt.strftime("%Y-%m")
    df["days_open"] = (df["expires_at"] - df["posted_at"]).dt.days
    df.loc[df["days_open"] < 0, "days_open"] = np.nan

    # Salary: one annual figure per posting
    df["salary_annual"] = df[["salary_min", "salary_max"]].mean(axis=1, skipna=True)
    df["salary_annual"] = df["salary_annual"].fillna(df["salary_point"])
    implausible = (~df["salary_annual"].between(C.SALARY_PLAUSIBLE_MIN, C.SALARY_PLAUSIBLE_MAX)
                   & df["salary_annual"].notna())
    decisions["salary_implausible_set_missing"] = int(implausible.sum())
    df.loc[implausible, ["salary_annual", "salary_min", "salary_max"]] = np.nan
    df.loc[implausible, "salary_source"] = None
    df["salary_disclosed"] = df["salary_annual"].notna()
    decisions["salary_by_source"] = df["salary_source"].value_counts().to_dict()
    decisions["salary_hourly_converted"] = int((df["salary_period_original"].eq("hour") & df["salary_disclosed"]).sum())
    if "_raw_salary" in df:  # the provider's raw SALARY column mixes pay periods
        raw = df["_raw_salary"].dropna()
        decisions["raw_salary_values"] = int(len(raw))
        decisions["raw_salary_under_1000"] = int((raw < 1000).sum())

    q1 = df.groupby("role_group")["salary_annual"].transform(lambda s: s.quantile(0.25))
    q3 = df.groupby("role_group")["salary_annual"].transform(lambda s: s.quantile(0.75))
    iqr = q3 - q1
    df["salary_outlier"] = (df["salary_annual"] < q1 - 1.5 * iqr) | (df["salary_annual"] > q3 + 1.5 * iqr)
    decisions["salary_iqr_outliers_flagged_kept"] = int(df["salary_outlier"].sum())

    # Experience and education placeholders (see flatten_j26)
    for flag in ("_exp_placeholder", "_edu_placeholder"):
        if flag in df:
            key = "experience" if flag.startswith("_exp") else "education"
            decisions[f"{key}_placeholder_set_missing"] = int(df[flag].fillna(False).astype(bool).sum())

    # Seniority from the title (junior / mid / senior), so roles can be compared like for like
    df["seniority"] = [seniority_from_title(t) for t in df["title_raw"]]

    # Experience
    for col in ("min_years_experience", "max_years_experience"):
        bad = df[col] > C.EXPERIENCE_PLAUSIBLE_MAX
        decisions[f"{col}_implausible_set_missing"] = int(bad.sum())
        df.loc[bad, col] = np.nan
    swap = df["max_years_experience"] < df["min_years_experience"]
    df.loc[swap, ["min_years_experience", "max_years_experience"]] = (
        df.loc[swap, ["max_years_experience", "min_years_experience"]].values)
    decisions["experience_min_max_swapped"] = int(swap.sum())
    df["experience_band"] = df["min_years_experience"].map(experience_band)

    # Employer names and intermediaries
    fixed = df["company_name"].isin(C.COMPANY_NAME_FIXES)
    decisions["company_names_standardised"] = int(fixed.sum())
    df["company_name"] = df["company_name"].replace(C.COMPANY_NAME_FIXES)
    df["is_staffing_agency"] = as_bool(df["is_staffing_agency"])
    intermediary = df["company_name"].isin(C.INTERMEDIARIES)
    decisions["postings_reflagged_as_intermediary"] = int((intermediary & ~df["is_staffing_agency"].eq(True)).sum())
    df.loc[intermediary, "is_staffing_agency"] = True
    conflict = df["employer_naics4"].notna() & df["employer_naics4"].ne(df["naics4"])
    decisions["industry_posting_differs_from_employer"] = int(conflict.sum())

    # Booleans and labels
    df["is_internship"] = as_bool(df["is_internship"]).fillna(df["employment_type"].eq("Internship"))
    df["state_code"] = df["state_code"].str.upper()
    for col in ("company_name", "city", "state_name", "msa_name"):
        df[col] = df[col].fillna("Not stated")
    df["n_skills"] = df["skills"].fillna("").map(lambda s: len(s.split(" | ")) if s else 0)
    decisions["naics_source"] = df["naics_source"].value_counts().to_dict()
    decisions["description_share"] = round(float(df["has_description"].mean()), 3) if len(df) else None

    # Cross-check of the title-based roles against the provider's SOC codes
    ba = df[df["role"] == "Business Analyst"]
    implausible_soc = df["soc_name"].isin(["Actors", "Models"])
    decisions["soc_check"] = {
        "business_analyst_coded_management_analysts": round(ba["soc_name"].eq("Management Analysts").mean(), 3) if len(ba) else None,
        "business_analyst_n": int(len(ba)),
        "data_analyst_coded_data_scientists": round(df.loc[df["role"] == "Data Analyst", "soc_name"].eq("Data Scientists").mean(), 3),
        "soc_missing": int(df["soc_name"].isna().sum()),
        "soc_implausible": {k: int(v) for k, v in df.loc[implausible_soc, "soc_name"].value_counts().items()},
    }

    n = len(df)
    decisions["missing_share_after_cleaning"] = {
        "salary": round(1 - df["salary_disclosed"].mean(), 3) if n else None,
        "experience": round(df["experience_band"].eq("Not stated").mean(), 3) if n else None,
        "education": round(df["min_education"].eq("Not stated").mean(), 3) if n else None,
        "remote_type": round(df["remote_type"].eq("Not stated").mean(), 3) if n else None,
        "state": round(df["state_name"].eq("Not stated").mean(), 3) if n else None,
        "skills": round(df["skills"].isna().mean(), 3) if n else None,
    }
    return df, decisions


def run(source_name: str, path: Path) -> None:
    if source_name == "api":
        df, funnel, source = from_api(path)
    else:
        df, funnel, source = from_jobs2026(path)
    df, decisions = clean(df, funnel)

    columns = [c for c, *_ in DICTIONARY]
    out = df[columns].sort_values(["posted_date", "job_id"])
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(C.CLEAN_FILE, index=False)
    write_dictionary(out)

    prep_log = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": source,
        "scope": {
            "pathway": C.PATHWAY_NAME,
            "roles": [{"role": r, "group": g, "title_regex": p, "source": s} for r, g, p, s in C.ROLES],
            "excluded_titles": [{"title": t, "named_by": n, "postings": k, "reason": why}
                                for t, n, k, why in C.EXCLUDED_TITLES],
            "country": C.COUNTRY,
            "naics": f"{C.NAICS_CODE} {C.NAICS_LABEL}",
            "years": [C.YEAR_FROM, C.YEAR_TO],
            "api_endpoint": C.API_ENDPOINT,
            "api_queries": C.API_QUERIES,
        },
        "funnel": funnel,
        "decisions": decisions,
        "final_rows": len(out),
        "rows_by_role": out["role"].value_counts().to_dict(),
    }
    C.PREP_LOG_FILE.write_text(json.dumps(prep_log, indent=2, default=str))

    print(f"Source: {source['name']}")
    print("Filter funnel:")
    for step in funnel:
        print(f"  {step['rows']:>9,}  {step['step']}")
    print(f"\nClean dataset: {len(out):,} rows x {out.shape[1]} columns -> {C.CLEAN_FILE.relative_to(C.ROOT)}")


# ---------------------------------------------------------------------------
# Data dictionary: column, description, source field(s)
# ---------------------------------------------------------------------------
DICTIONARY = [
    ("job_id", "Stable posting identifier", "ID / job_id"),
    ("posted_date", "Date the posting was first seen (UTC)", "POSTED"),
    ("posted_month", "Posting month, YYYY-MM", "derived from posted_date"),
    ("days_open", "Days between posting and expiry, when the expiry date is known", "EXPIRED - POSTED"),
    ("title_raw", "Job title as written by the employer", "TITLE_RAW"),
    ("title_clean", "Standardised title from the data provider", "TITLE_CLEAN"),
    ("role", "Business Analysis role assigned by title pattern (see scripts/config.py)", "derived from title"),
    ("role_group", "Core business-analysis role or adjacent analytics role", "derived from role"),
    ("seniority", "Junior/Associate, Mid/unspecified or Senior/Lead, from title keywords", "derived from title"),
    ("company_name", "Employer name", "COMPANY_NAME"),
    ("is_staffing_agency", "True when the posting comes from a staffing or recruiting agency", "COMPANY_IS_STAFFING / EMPLOYER_IS_STAFFING"),
    ("city", "City of the job", "GEOGRAPHY (parsed worksite) / CITY_NAMES"),
    ("state_code", "US state abbreviation", "GEOGRAPHY state_code"),
    ("state_name", "US state name", "GEOGRAPHY state"),
    ("msa_name", "Metropolitan Statistical Area", "GEOGRAPHY msa / MSA_NAMES"),
    ("remote_type", "Remote, Hybrid, Onsite or Not stated", "REMOTE_TYPES"),
    ("employment_type", "Full-time, Part-time, Contract, Internship or Not stated", "JOB_TYPES"),
    ("is_internship", "True for internship postings", "JOB_TYPES"),
    ("salary_min", "Lower bound of advertised pay, annual USD", "NORMALIZED_SALARY_FROM / SALARY_FROM"),
    ("salary_max", "Upper bound of advertised pay, annual USD", "NORMALIZED_SALARY_TO / SALARY_TO"),
    ("salary_annual", "Annual salary used in analysis: midpoint of the range, else the single value", "derived"),
    ("salary_source", "dataset_normalised, raw_assumed_annual (pay period unknown, value already annual) or api_annualised", "derived"),
    ("salary_period_original", "Pay period the employer used (hour, day, week, month, year)", "ORIGINAL_PAY_PERIOD"),
    ("salary_disclosed", "True when the posting states a plausible annual salary", "derived"),
    ("salary_outlier", "True when salary is outside 1.5 x IQR within its role group (kept, flagged)", "derived"),
    ("min_years_experience", "Minimum years of experience requested", "MIN_YEARS_EXPERIENCE / REQUIRED_EXPERIENCE_MIN_YEARS"),
    ("max_years_experience", "Maximum years of experience requested", "MAX_YEARS_EXPERIENCE / REQUIRED_EXPERIENCE_MAX_YEARS"),
    ("experience_band", "Minimum experience grouped: 0-1, 2-4, 5-7, 8+ years or Not stated", "derived"),
    ("min_education", "Lowest education level requested (Not stated when the provider marks it not_stated)", "MIN_EDULEVELS_NAME / REQUIRED_EDUCATION_MIN, DIM_EDUCATION_STATUS"),
    ("naics4", "NAICS 2022 4-digit industry code", "CLASSIFICATIONS (NAICS_2022_4) / V3_EMPLOYER_NAICS_CODE"),
    ("naics4_name", "NAICS 2022 4-digit industry name", "CLASSIFICATIONS"),
    ("naics6", "NAICS 2022 6-digit industry code", "CLASSIFICATIONS (NAICS_2022_6) / V3_EMPLOYER_NAICS_CODE"),
    ("naics6_name", "NAICS 2022 6-digit industry name", "CLASSIFICATIONS / V3_EMPLOYER_NAICS_NAME"),
    ("naics_source", "posting = industry code of the posting; employer = employer's code used because the posting had none", "derived"),
    ("employer_naics4", "Employer's own 4-digit NAICS, when known (may differ from the posting's industry)", "V3_EMPLOYER_NAICS_CODE"),
    ("soc_code", "Standard Occupational Classification code", "V3_SOURCE_SOC_CODE"),
    ("soc_name", "SOC occupation name", "V3_SOURCE_SOC_NAME"),
    ("occupation_name", "Occupation label from the data provider's taxonomy", "METEOR_V6_OCCUPATION_NAME"),
    ("skills", "All extracted skills, separated by ' | '", "SKILLS_NAME"),
    ("specialized_skills", "Specialised (technical) skills, ' | ' separated", "SPECIALIZED_SKILLS_NAME"),
    ("software_skills", "Software and tools, ' | ' separated", "SOFTWARE_SKILLS_NAME"),
    ("certifications", "Certifications mentioned, ' | ' separated", "CERTIFICATIONS_NAME"),
    ("n_skills", "Number of extracted skills", "derived"),
    ("has_description", "True when the posting's job text is available (benefit flags are False otherwise)", "BODY"),
    ("description_length", "Length of the job text in characters", "BODY"),
    ("benefit_health", "Job text mentions health, medical, dental or vision coverage", "BODY (keyword match)"),
    ("benefit_retirement", "Job text mentions a 401(k), retirement plan or pension", "BODY (keyword match)"),
    ("benefit_bonus", "Job text mentions a bonus or incentive pay", "BODY (keyword match)"),
    ("benefit_time_off", "Job text mentions paid time off, holidays or parental leave", "BODY (keyword match)"),
    ("benefit_learning", "Job text mentions tuition or education assistance or professional development", "BODY (keyword match)"),
    ("benefit_equity", "Job text mentions stock options, equity, RSUs or an employee stock plan", "BODY (keyword match)"),
    ("n_benefits", "Number of the six benefit types mentioned (0-6)", "derived"),
]


def write_dictionary(out: pd.DataFrame) -> None:
    rows = []
    for column, description, source in DICTIONARY:
        series = out[column]
        non_missing = series.replace({"Not stated": np.nan}).dropna()
        example = non_missing.iloc[0] if len(non_missing) else ""
        if isinstance(example, str) and len(example) > 60:
            example = example[:57] + "..."
        dtype = str(series.dtype)
        type_label = ("boolean" if dtype == "bool" else "integer" if dtype.startswith("int")
                      else "number" if dtype.startswith("float") else "text")
        if column in ("is_staffing_agency", "is_internship"):
            type_label = "boolean"
        rows.append({
            "column": column,
            "type": type_label,
            "description": description,
            "source_field": source,
            "missing_pct": round(100 * (1 - len(non_missing) / len(series)), 1) if len(series) else None,
            "example": example,
        })
    pd.DataFrame(rows).to_csv(C.DICTIONARY_FILE, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["jobs2026", "api"], default="jobs2026")
    parser.add_argument("--path", type=Path, help="override the input folder/file")
    args = parser.parse_args()
    default = C.JOBS2026_DIR if args.source == "jobs2026" else C.RAW_JOBS_FILE
    run(args.source, args.path or default)
