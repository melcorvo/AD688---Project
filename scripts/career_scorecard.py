"""Step 5 - multi-criteria career scorecard (extends the Module 3 career evaluation).

Builds on the Module 3 framing of roles as more or less ATTRACTIVE (how good the
job is) and ATTAINABLE (how realistic it is to get), and scores five career
paths on six categories, separately for each team member:

  Attractiveness (50%)
    Pay (20%)                     seniority-adjusted median advertised salary
    Growth (10%)                  BLS 2025-35 projected employment growth of the
                                  matching occupation + pay step from mid to senior
    Benefits & flexibility (10%)  benefit types mentioned in the job text (adjusted
                                  for text length) +
                                  share of remote/hybrid postings
    Location flexibility (10%)    how widely postings spread across states
  Attainability (50%)
    Access (25%)                  number of openings, employer diversity,
                                  share of non-senior titles, share asking <= 4 years
    Skill fit (25%, personal)     how well each member's self-ratings cover the
                                  skills that path's postings ask for

Each metric is scaled to 0-100 against fixed goalposts (as in the UNDP Human
Development Index): natural bounds for shares (0-1), 0-35% for BLS growth (the
highest of the three projections), 1.0-1.6 for the senior pay step, and the
10th-90th percentile of all postings for pay and benefits. Fixed goalposts keep
small differences small; ranking paths from worst (0) to best (100) instead
would turn a 0.05 gap into 100 points, so that min-max version is only reported
as a check. A category is the mean of its metrics, and the total is the
weighted sum of categories. Shares
from small groups are shrunk toward the pathway-wide value (weight n/(n+10)),
and diversity uses the unbiased Simpson index, so small paths are not ranked on
noise. Robustness: (1) the ranking under four alternative weight sets and
(2) a bootstrap that resamples postings within each path 1,000 times.

Input : data/processed/business_analysis_jobs_clean.csv, skill_gap.csv,
        model_coefficients.csv, data/external/bls_projections.csv
Output: data/processed/career_scorecard.csv, career_scorecard.json,
        figures/scorecard_<member>.png/.json, figures/scorecard_categories.png/.json

Usage:  python scripts/career_scorecard.py
"""

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go

import config as cfg
from make_figures import BLUE, INK_2, ORANGE, SURFACE, finish

SCORECARD_FILE = cfg.PROCESSED_DIR / "career_scorecard.csv"
SCORECARD_JSON = cfg.PROCESSED_DIR / "career_scorecard.json"
BLS_FILE = cfg.ROOT / "data" / "external" / "bls_projections.csv"

SPECIALISED = "Specialised analyst"
PATH_OF_ROLE = {
    "Business Analyst": "Business Analyst",
    "Business Systems Analyst": "Business Systems Analyst",
    "Data Analyst": "Data Analyst",
    "Systems Analyst": "Systems / IT Analyst",
    # too few postings each to score alone; pooled as in the salary model
    "Business Intelligence Analyst": SPECIALISED,
    "Product Analyst": SPECIALISED,
    "Process & Requirements Analyst": SPECIALISED,
}
BLS_OCCUPATION_OF_ROLE = {  # O*NET / SOC crosswalk of each role
    "Business Analyst": "Management analysts",
    "Process & Requirements Analyst": "Management analysts",
    "Business Systems Analyst": "Computer systems analysts",
    "Systems Analyst": "Computer systems analysts",
    "Data Analyst": "Data scientists",
    "Business Intelligence Analyst": "Data scientists",
    "Product Analyst": "Data scientists",
}
SKILL_LABELS = {
    "SQL": "SQL (Programming Language)", "Business Requirements": "Business Requirements",
    "Python": "Python (Programming Language)", "Microsoft Excel": "Microsoft Excel",
    "Tableau": "Tableau (Business Intelligence Software)", "Power BI": "Power BI",
    "Business Analysis": "Business Analysis",
}

CATEGORIES = [  # (category, pillar, metrics)
    ("Pay", "Attractiveness", ["pay_adjusted_median"]),
    ("Growth", "Attractiveness", ["bls_growth_pct", "senior_pay_step"]),
    ("Benefits & flexibility", "Attractiveness", ["benefit_types_mean", "remote_hybrid_share"]),
    ("Location flexibility", "Attractiveness", ["state_diversity"]),
    ("Access", "Attainability", ["openings", "employer_diversity", "non_senior_share", "up_to_4_years_share"]),
    ("Skill fit", "Attainability", ["skill_fit"]),
]
WEIGHT_SETS = {
    "Default (graduate view)": {"Pay": 20, "Growth": 10, "Benefits & flexibility": 10, "Location flexibility": 10,
                                "Access": 25, "Skill fit": 25},
    "Equal weights": {c: 100 / 6 for c, _, _ in CATEGORIES},
    "Pay first": {"Pay": 35, "Growth": 15, "Benefits & flexibility": 10, "Location flexibility": 5,
                  "Access": 20, "Skill fit": 15},
    "Access first": {"Pay": 10, "Growth": 5, "Benefits & flexibility": 5, "Location flexibility": 5,
                     "Access": 40, "Skill fit": 35},
    "Market only (no skill fit)": {"Pay": 25, "Growth": 15, "Benefits & flexibility": 15, "Location flexibility": 15,
                                   "Access": 30, "Skill fit": 0},
}
DEFAULT = "Default (graduate view)"
SHRINK_K = 10
N_BOOT = 1000


# ---------------------------------------------------------------------------
def shrink(p, n, p_all):
    """Pull a share from a small group toward the overall share."""
    w = n / (n + SHRINK_K)
    return w * p + (1 - w) * p_all


def simpson_diversity(values: pd.Series) -> float:
    """Unbiased Simpson diversity: chance two different postings differ."""
    counts = values.value_counts().to_numpy()
    n = counts.sum()
    if n < 2:
        return np.nan
    return 1 - (counts * (counts - 1)).sum() / (n * (n - 1))


def benefit_length_adjustment(df: pd.DataFrame) -> dict:
    """Slope of benefit mentions on log text length (within paths), used to
    compare paths as if their postings were equally long."""
    import statsmodels.formula.api as smf
    d = df[df["has_description"]].assign(log_len=lambda x: np.log(x["description_length"]))
    fit = smf.ols("n_benefits ~ C(path) + log_len", d).fit()
    return {"benefit_len_slope": float(fit.params["log_len"]), "mean_log_len": float(d["log_len"].mean()),
            "benefit_len_corr": float(d["n_benefits"].corr(d["log_len"]))}


def metrics(df: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    paid = df[df["salary_disclosed"]]
    # mid-level-equivalent salary: remove the seniority effect estimated by the salary model
    adj = paid["salary_annual"] / np.exp(paid["seniority"].map(ctx["seniority_coef"]).fillna(0))
    step_all = (paid.loc[paid["seniority"] == "Senior/Lead", "salary_annual"].median()
                / paid.loc[paid["seniority"] == "Mid/unspecified", "salary_annual"].median())
    stated_work = df[df["remote_type"] != "Not stated"]
    flex_all = stated_work["remote_type"].isin(["Remote", "Hybrid"]).mean()
    stated_exp = df[df["experience_band"] != "Not stated"]
    exp_all = stated_exp["experience_band"].isin(["0-1 years", "2-4 years"]).mean()

    rows = {}
    for path, g in df.groupby("path"):
        gp = paid[paid["path"] == path]
        sen, mid = gp[gp["seniority"] == "Senior/Lead"], gp[gp["seniority"] == "Mid/unspecified"]
        n_step = min(len(sen), len(mid))
        step = sen["salary_annual"].median() / mid["salary_annual"].median() if n_step else step_all
        gw = g[g["remote_type"] != "Not stated"]
        ge = g[g["experience_band"] != "Not stated"]
        desc = g[g["has_description"]]
        demand = {s: g["skills"].fillna("").str.contains(lbl, regex=False).mean() for s, lbl in SKILL_LABELS.items()}
        row = {
            "postings": len(g),
            "salaried_postings": len(gp),
            "pay_adjusted_median": adj[paid["path"] == path].median(),
            "bls_growth_pct": ctx["bls_growth"][path],
            "senior_pay_step": shrink(step, n_step, step_all) if n_step else step_all,
            # longer ads mention more perks: compare paths at the average text length
            "benefit_types_mean": (desc["n_benefits"] - ctx["benefit_len_slope"]
                                   * (np.log(desc["description_length"]) - ctx["mean_log_len"])).mean(),
            "remote_hybrid_share": shrink(gw["remote_type"].isin(["Remote", "Hybrid"]).mean() if len(gw) else flex_all,
                                          len(gw), flex_all),
            "state_diversity": simpson_diversity(g.loc[g["state_name"] != "Not stated", "state_name"]),
            "openings": len(g),
            "employer_diversity": simpson_diversity(g.loc[g["company_name"] != "Not stated", "company_name"]),
            "non_senior_share": 1 - g["seniority"].eq("Senior/Lead").mean(),
            "up_to_4_years_share": shrink(ge["experience_band"].isin(["0-1 years", "2-4 years"]).mean() if len(ge) else exp_all,
                                          len(ge), exp_all),
        }
        total_demand = sum(demand.values())
        for person, ratings in ctx["ratings"].items():
            row[f"skill_fit_{person}"] = sum(demand[s] * ratings[s] / 5 for s in demand) / total_demand
        rows[path] = row
    return pd.DataFrame(rows).T


def goalposts(df: pd.DataFrame, ctx: dict) -> dict:
    """Fixed 0 and 100 anchors for each metric (see module docstring)."""
    paid = df[df["salary_disclosed"]]
    adj = paid["salary_annual"] / np.exp(paid["seniority"].map(ctx["seniority_coef"]).fillna(0))
    return {
        "pay_adjusted_median": (adj.quantile(0.10), adj.quantile(0.90)),
        "bls_growth_pct": (0, 35),
        "senior_pay_step": (1.0, 1.6),
        "benefit_types_mean": (0, df.loc[df["has_description"], "n_benefits"].quantile(0.90)),
        "remote_hybrid_share": (0, 1),
        "state_diversity": (0, 1),
        "openings": (0, df["path"].value_counts().max()),
        "employer_diversity": (0, 1),
        "non_senior_share": (0, 1),
        "up_to_4_years_share": (0, 1),
        "skill_fit": (0.2, 1.0),  # all skills rated 1 -> 0.2, all rated 5 -> 1.0
    }


def scores(m: pd.DataFrame, persons: list, posts: dict = None) -> dict:
    """Category scores (0-100) per path; skill fit per person.
    posts=None -> relative min-max scaling (robustness check only)."""
    def scale(col):
        s = m[col].astype(float)
        if posts is not None:
            lo, hi = posts["skill_fit" if col.startswith("skill_fit") else col]
            return ((s - lo) / (hi - lo) * 100).clip(0, 100)
        rng = s.max() - s.min()
        return (s - s.min()) / rng * 100 if rng > 0 else s * 0 + 50
    out = {}
    for person in persons:
        cat = {}
        for name, _, cols in CATEGORIES:
            cols = [f"skill_fit_{person}" if c == "skill_fit" else c for c in cols]
            cat[name] = pd.concat([scale(c) for c in cols], axis=1).mean(axis=1)
        out[person] = pd.DataFrame(cat)
    return out


def total(cat: pd.DataFrame, weights: dict) -> pd.Series:
    w = pd.Series(weights) / sum(weights.values())
    return (cat[w.index] * w).sum(axis=1)


# ---------------------------------------------------------------------------
def scorecard_figure(cat: pd.DataFrame, person: str, tot: pd.Series) -> None:
    w = pd.Series(WEIGHT_SETS[DEFAULT]) / 100
    pillars = {p: [c for c, pil, _ in CATEGORIES if pil == p] for p in ("Attractiveness", "Attainability")}
    pts = pd.DataFrame({p: (cat[cs] * w[cs]).sum(axis=1) for p, cs in pillars.items()})
    order = tot.sort_values().index
    fig = go.Figure()
    for pillar, color in (("Attractiveness", BLUE), ("Attainability", ORANGE)):
        fig.add_trace(go.Bar(
            x=pts.loc[order, pillar], y=order, orientation="h", name=f"{pillar} (50%)",
            marker=dict(color=color, line=dict(color=SURFACE, width=2)),
            hovertemplate=f"%{{y}}<br>{pillar}: %{{x:.1f}} of 50 points<extra></extra>",
        ))
    fig.add_trace(go.Scatter(
        x=tot[order] + 1.5, y=order, mode="text", text=[f"{v:.0f}" for v in tot[order]],
        textposition="middle right", textfont=dict(color=INK_2, size=13), showlegend=False, hoverinfo="skip"))
    fig.update_layout(barmode="stack", barcornerradius=0, legend=dict(traceorder="normal"))
    fig.update_xaxes(range=[0, 108], title="Weighted score (0-100)")
    fig.update_yaxes(showgrid=False)
    finish(fig, f"scorecard_{person.lower()}", f"Career Path Scorecard - {person}",
           "Default weights · attractiveness and attainability, 50 points each", height=360)


def categories_figure(cats: dict) -> None:
    persons = list(cats)
    base = cats[persons[0]].drop(columns="Skill fit")
    table = base.join(pd.DataFrame({f"Skill fit ({p})": cats[p]["Skill fit"] for p in persons}))
    table = table.loc[total(cats[persons[0]], WEIGHT_SETS[DEFAULT]).sort_values(ascending=False).index]
    labels = [c.replace(" & ", " &<br>").replace("Location ", "Location<br>").replace("Skill fit (", "Skill fit<br>(")
              for c in table.columns]
    fig = go.Figure(go.Heatmap(
        z=table.values, x=labels, y=table.index, zmin=0, zmax=100,
        colorscale=[[0, "#eef4fc"], [0.5, "#5598e7"], [1, "#104281"]], xgap=2, ygap=2,
        text=table.round(0).values, texttemplate="%{text:.0f}", textfont=dict(size=13),
        colorbar=dict(title="Score", thickness=12),
        hovertemplate="%{y} - %{x}: %{z:.0f}/100<extra></extra>",
    ))
    fig.update_xaxes(showgrid=False, side="top", tickangle=0)
    fig.update_yaxes(showgrid=False, autorange="reversed")
    finish(fig, "scorecard_categories", "Category Scores by Career Path",
           "0-100 against fixed goalposts for each measure", height=380)


# ---------------------------------------------------------------------------
def main() -> None:
    df = pd.read_csv(cfg.CLEAN_FILE)
    df["path"] = df["role"].map(PATH_OF_ROLE)
    gap = pd.read_csv(cfg.PROCESSED_DIR / "skill_gap.csv").set_index("skill")
    persons = [p for p in ("Melany", "Ani") if p in gap.columns]
    coefs = pd.read_csv(cfg.PROCESSED_DIR / "model_coefficients.csv")
    sen = coefs[coefs["factor"] == "Seniority"].set_index("level")["coef_log"].to_dict()
    bls = pd.read_csv(BLS_FILE).set_index("occupation")["projected_growth_pct"]
    role_growth = df["role"].map(BLS_OCCUPATION_OF_ROLE).map(bls)
    ctx = {
        "seniority_coef": {"Mid/unspecified": 0.0, **sen},
        "bls_growth": role_growth.groupby(df["path"]).mean().to_dict(),  # posting-weighted within a path
        "ratings": {p: gap[p].to_dict() for p in persons},
        **benefit_length_adjustment(df),
    }

    m = metrics(df, ctx)
    posts = goalposts(df, ctx)
    cats = scores(m, persons, posts)
    cats_minmax = scores(m, persons)

    # Sensitivity to the weights
    sensitivity = {p: {name: total(cats[p], w).sort_values(ascending=False).round(1).to_dict()
                       for name, w in WEIGHT_SETS.items()} for p in persons}
    lo, hi = posts["senior_pay_step"]
    step_only = ((m["senior_pay_step"].astype(float) - lo) / (hi - lo) * 100).clip(0, 100)
    for p in persons:
        sensitivity[p]["Default weights, min-max scaling"] = (
            total(cats_minmax[p], WEIGHT_SETS[DEFAULT]).sort_values(ascending=False).round(1).to_dict())
        no_bls = cats[p].assign(Growth=step_only)  # growth from posting data only
        sensitivity[p]["Default weights, growth without BLS"] = (
            total(no_bls, WEIGHT_SETS[DEFAULT]).sort_values(ascending=False).round(1).to_dict())

    # Bootstrap: resample postings within each path
    rng = np.random.default_rng(2026)
    groups = [g.index.to_numpy() for _, g in df.groupby("path")]
    boot_tot = {p: [] for p in persons}
    for _ in range(N_BOOT):
        idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in groups])
        bc = scores(metrics(df.loc[idx].reset_index(drop=True), ctx), persons, posts)
        for p in persons:
            boot_tot[p].append(total(bc[p], WEIGHT_SETS[DEFAULT]))
    bootstrap = {}
    for p in persons:
        bt = pd.DataFrame(boot_tot[p])
        ranks = bt.rank(axis=1, ascending=False)
        bootstrap[p] = {path: {"p_first": float((ranks[path] == 1).mean()),
                               "median_rank": float(ranks[path].median()),
                               "score_p05": float(bt[path].quantile(0.05)),
                               "score_p95": float(bt[path].quantile(0.95))} for path in bt.columns}

    # Save
    out = m.copy()
    for p in persons:
        out = out.join(cats[p].add_prefix(f"{p}: ").drop(columns=[f"{p}: {c}" for c in ("Pay", "Growth",
                       "Benefits & flexibility", "Location flexibility", "Access")] if p != persons[0] else []))
        out[f"total_{p}"] = total(cats[p], WEIGHT_SETS[DEFAULT])
    out.rename_axis("path").round(4).to_csv(SCORECARD_FILE)
    SCORECARD_JSON.write_text(json.dumps({
        "categories": [{"category": c, "pillar": pil, "metrics": ms, "default_weight": WEIGHT_SETS[DEFAULT][c]}
                       for c, pil, ms in CATEGORIES],
        "weight_sets": WEIGHT_SETS,
        "paths": PATH_OF_ROLE,
        "bls_occupation_of_role": BLS_OCCUPATION_OF_ROLE,
        "shrinkage_k": SHRINK_K, "n_bootstrap": N_BOOT,
        "benefit_length": {"slope_per_log_length": ctx["benefit_len_slope"], "corr": ctx["benefit_len_corr"]},
        "goalposts": {k: [float(a), float(b)] for k, (a, b) in posts.items()},
        "category_scores": {p: cats[p].round(1).to_dict("index") for p in persons},
        "totals": {p: total(cats[p], WEIGHT_SETS[DEFAULT]).round(1).to_dict() for p in persons},
        "sensitivity": sensitivity,
        "bootstrap": bootstrap,
    }, indent=2, default=float))

    for p in persons:
        scorecard_figure(cats[p], p, total(cats[p], WEIGHT_SETS[DEFAULT]))
    categories_figure(cats)

    pd.set_option("display.width", 220)
    print(m.round(3).to_string())
    for p in persons:
        print(f"\n== {p}: category scores and default total")
        print(cats[p].round(0).assign(total=total(cats[p], WEIGHT_SETS[DEFAULT]).round(1))
              .sort_values("total", ascending=False).to_string())
        print("bootstrap P(first):", {k: round(v["p_first"], 2) for k, v in bootstrap[p].items()})
        print("sensitivity winners:", {k: next(iter(v)) for k, v in sensitivity[p].items()})


if __name__ == "__main__":
    main()
