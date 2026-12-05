"""Step 4 (Module 5) - what is associated with higher advertised pay?

Track: regression. Ordinary least squares on log annual salary, so each
coefficient reads as an approximate percentage difference holding the other
factors constant. Standard errors are heteroskedasticity-robust (HC3).

Predictors
  seniority      title level (reference: Mid/unspecified)
  role           pathway role; roles with < MIN_SALARIES_PER_ROLE salaried
                 postings pooled into "Other specialised analyst"
                 (reference: Business Analyst)
  work           remote / hybrid / onsite / not stated (reference: Onsite)
  region         US Census region of the job (reference: South)
  skill_*        posting mentions each of the seven skills the team rated
                 in the skill-gap analysis (reference: not mentioned)

Evaluation: 5-fold cross-validation repeated 20 times. Out-of-sample R^2 and
mean absolute error in dollars, compared with (a) predicting the median
salary, (b) a seniority-only regression, (c) a random forest on the same
predictors (to check whether a flexible model finds structure the linear one
misses).

Output: data/processed/model_coefficients.csv, data/processed/model_results.json,
        figures/model_effects.png/.json, figures/model_cv.png/.json

Usage:  python scripts/salary_model.py
"""

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import statsmodels.formula.api as smf
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RepeatedKFold

import config as cfg  # not "C": patsy formulas use C() for categoricals
from make_figures import AXIS, BLUE, INK_2, MUTED, finish

COEF_FILE = cfg.PROCESSED_DIR / "model_coefficients.csv"
RESULTS_FILE = cfg.PROCESSED_DIR / "model_results.json"

SKILLS = {  # model term -> skill label used by the data provider
    "skill_sql": "SQL (Programming Language)",
    "skill_python": "Python (Programming Language)",
    "skill_excel": "Microsoft Excel",
    "skill_tableau": "Tableau (Business Intelligence Software)",
    "skill_powerbi": "Power BI",
    "skill_requirements": "Business Requirements",
    "skill_business_analysis": "Business Analysis",
}
SKILL_LABELS = {"skill_sql": "SQL", "skill_python": "Python", "skill_excel": "Microsoft Excel",
                "skill_tableau": "Tableau", "skill_powerbi": "Power BI",
                "skill_requirements": "Business Requirements", "skill_business_analysis": "Business Analysis"}

REGIONS = {  # US Census Bureau regions
    "Northeast": "CT ME MA NH RI VT NJ NY PA",
    "Midwest": "IL IN MI OH WI IA KS MN MO NE ND SD",
    "South": "DE DC FL GA MD NC SC VA WV AL KY MS TN AR LA OK TX",
    "West": "AZ CO ID MT NV NM UT WY AK CA HI OR WA",
}
STATE_REGION = {code: region for region, codes in REGIONS.items() for code in codes.split()}
REFERENCE = {"seniority": "Mid/unspecified", "role": "Business Analyst", "work": "Onsite", "region": "South"}
OTHER_ROLE = "Other specialised analyst"

FORMULA = ("log_salary ~ C(seniority, Treatment('Mid/unspecified'))"
           " + C(role, Treatment('Business Analyst'))"
           " + C(work, Treatment('Onsite'))"
           " + C(region, Treatment('South'))"
           " + " + " + ".join(SKILLS))
SENIORITY_ONLY = "log_salary ~ C(seniority, Treatment('Mid/unspecified'))"


def prepare_all() -> pd.DataFrame:
    """All postings with model features (used for the selection check); roles are
    pooled by the number of *salaried* postings so both samples share categories."""
    df = pd.read_csv(cfg.CLEAN_FILE)
    counts = df.loc[df["salary_disclosed"], "role"].value_counts()
    small = counts[counts < cfg.MIN_SALARIES_PER_ROLE].index
    df["role"] = df["role"].where(~df["role"].isin(small), OTHER_ROLE)
    df["work"] = df["remote_type"]
    df["region"] = df["state_code"].map(STATE_REGION).fillna("Not stated")
    skills = df["skills"].fillna("")
    for term, label in SKILLS.items():
        df[term] = skills.str.contains(label, regex=False).astype(int)
    df["disclosed"] = df["salary_disclosed"].astype(int)
    df.attrs["pooled_roles"] = sorted(small)
    return df


def prepare() -> pd.DataFrame:
    df = prepare_all()
    d = df[df["salary_disclosed"]].copy()
    d["log_salary"] = np.log(d["salary_annual"])
    d.attrs["pooled_roles"] = df.attrs["pooled_roles"]
    return d


# ---------------------------------------------------------------------------
# Robustness checks
# ---------------------------------------------------------------------------
KEY_TERMS = {  # effects quoted in the text, compared across checks
    ("Seniority", "Senior/Lead"), ("Seniority", "Junior/Associate"), ("Role", "Business Systems Analyst"),
    ("Skill mentioned", "Python"), ("Skill mentioned", "Tableau"), ("Skill mentioned", "SQL"),
    ("Skill mentioned", "Microsoft Excel"), ("Region", "Northeast"),
}


def effects(fit) -> dict:
    ci = fit.conf_int()
    out = {}
    for term in fit.params.index.drop("Intercept"):
        key = term_label(term)
        if key in KEY_TERMS:
            out[" | ".join(key)] = {"pct": float(np.exp(fit.params[term]) - 1),
                                    "ci_low": float(np.exp(ci.loc[term, 0]) - 1),
                                    "ci_high": float(np.exp(ci.loc[term, 1]) - 1)}
    return out


def selection_check(all_posts: pd.DataFrame, d: pd.DataFrame, ols_fit) -> dict:
    """Do postings that state pay differ from those that do not, and does
    re-weighting the salaried sample to look like all postings change the results?"""
    def profile(x):
        return {
            "postings": int(len(x)),
            "Senior/Lead titles": float(x["seniority"].eq("Senior/Lead").mean()),
            "Junior/Associate titles": float(x["seniority"].eq("Junior/Associate").mean()),
            "Business Analyst role": float(x["role"].eq("Business Analyst").mean()),
            "Data Analyst role": float(x["role"].eq("Data Analyst").mean()),
            "Northeast": float(x["region"].eq("Northeast").mean()),
            "South": float(x["region"].eq("South").mean()),
            "West": float(x["region"].eq("West").mean()),
            "Work arrangement stated": float(x["work"].ne("Not stated").mean()),
            "Mentions SQL": float(x["skill_sql"].mean()),
            "Mentions Python": float(x["skill_python"].mean()),
            "Mentions Tableau": float(x["skill_tableau"].mean()),
        }
    rhs = FORMULA.split("~", 1)[1]
    logit = smf.logit("disclosed ~" + rhs, all_posts).fit(disp=0)
    p = logit.predict(d).clip(0.05, 1)  # floor keeps any single posting from dominating
    w = all_posts["disclosed"].mean() / p   # stabilised inverse-probability weights
    ipw = smf.wls(FORMULA, d, weights=w).fit(cov_type="HC3")
    sig = {term_label(t): float(v) for t, v in logit.pvalues.items() if t != "Intercept" and v < 0.05}
    return {
        "profile_disclosed": profile(all_posts[all_posts["disclosed"] == 1]),
        "profile_not_disclosed": profile(all_posts[all_posts["disclosed"] == 0]),
        "disclosure_rate_by_region": all_posts.groupby("region")["disclosed"].mean().round(3).to_dict(),
        "logit_significant_predictors": {" | ".join(k): v for k, v in sig.items()},
        "logit_pseudo_r2": float(logit.prsquared),
        "ipw_weight_max": float(w.max()),
        "effects_ols": effects(ols_fit),
        "effects_ipw": effects(ipw),
    }


def seniority_validation(all_posts: pd.DataFrame) -> dict:
    """Title-based seniority should line up with the experience postings ask for."""
    e = all_posts.dropna(subset=["min_years_experience"])
    g = e.groupby("seniority")["min_years_experience"]
    return {lvl: {"postings": int(g.size()[lvl]), "median_years": float(g.median()[lvl]),
                  "mean_years": float(g.mean()[lvl]),
                  "share_5plus": float((e.loc[e["seniority"] == lvl, "min_years_experience"] >= 5).mean())}
            for lvl in g.size().index}


def joint_skill_test(fit) -> dict:
    """Python and Tableau often appear together: test them jointly."""
    test = fit.wald_test("skill_python = 0, skill_tableau = 0", scalar=True)
    both = np.exp(fit.params["skill_python"] + fit.params["skill_tableau"]) - 1
    return {"p_value": float(test.pvalue), "statistic": float(test.statistic), "combined_pct": float(both)}


def collinearity(d: pd.DataFrame) -> dict:
    from patsy import dmatrix
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    X = dmatrix(FORMULA.split("~", 1)[1], d, return_type="dataframe")
    cols = [c for c in X.columns if c != "Intercept"]
    vif = {" | ".join(term_label(c)): float(variance_inflation_factor(X.values, X.columns.get_loc(c))) for c in cols}
    both = ((d["skill_python"] == 1) & (d["skill_tableau"] == 1)).mean()
    return {
        "vif": dict(sorted(vif.items(), key=lambda kv: -kv[1])),
        "max_vif": max(vif.values()),
        "corr_python_tableau": float(d["skill_python"].corr(d["skill_tableau"])),
        "share_both_python_tableau": float(both),
        "share_tableau_with_python": float(both / d["skill_tableau"].mean()),
    }


def term_label(term: str):
    """'C(role, Treatment(...))[T.Data Analyst]' -> ('Role', 'Data Analyst')."""
    if term in SKILLS:
        return "Skill mentioned", SKILL_LABELS[term]
    factor = term.split("(")[1].split(",")[0]
    level = term.split("[T.")[1].rstrip("]")
    return {"seniority": "Seniority", "role": "Role", "work": "Work arrangement", "region": "Region"}[factor], level


def cross_validate(d: pd.DataFrame) -> pd.DataFrame:
    folds = RepeatedKFold(n_splits=5, n_repeats=20, random_state=2026)
    rf_cols = ["seniority", "role", "work", "region"]
    X_rf = pd.get_dummies(d[rf_cols]).join(d[list(SKILLS)]).astype(float)
    rows = []
    for train, test in folds.split(d):
        tr, te = d.iloc[train], d.iloc[test]
        y = te["salary_annual"].values
        preds = {
            "Median salary (no model)": np.full(len(te), tr["salary_annual"].median()),
            "Seniority only (OLS)": np.exp(smf.ols(SENIORITY_ONLY, tr).fit().predict(te)),
            "Full model (OLS)": np.exp(smf.ols(FORMULA, tr).fit().predict(te)),
        }
        rf = RandomForestRegressor(n_estimators=400, min_samples_leaf=5, random_state=0, n_jobs=-1)
        rf.fit(X_rf.iloc[train], tr["log_salary"])
        preds["Random forest (same predictors)"] = np.exp(rf.predict(X_rf.iloc[test]))
        for name, p in preds.items():
            log_y, log_p = np.log(y), np.log(p)
            r2 = 1 - ((log_y - log_p) ** 2).sum() / ((log_y - log_y.mean()) ** 2).sum()
            rows.append({"model": name, "mae": np.abs(y - p).mean(), "r2_log": r2})
    return rows


def effects_figure(coefs: pd.DataFrame) -> None:
    order = ["Seniority", "Role", "Skill mentioned", "Work arrangement", "Region"]
    c = coefs.copy()
    c["factor_rank"] = c["factor"].map({f: i for i, f in enumerate(order)})
    c = c.sort_values(["factor_rank", "pct_effect"], ascending=[True, False])
    c["label"] = c["factor"] + ": " + c["level"]
    c = c.iloc[::-1]  # first factor on top
    sig = (c["ci_low"] > 0) | (c["ci_high"] < 0)
    colors = [BLUE if s else AXIS for s in sig]
    fig = go.Figure()
    fig.add_vline(x=0, line=dict(color=MUTED, width=1))
    fig.add_trace(go.Scatter(
        x=c["pct_effect"], y=c["label"], mode="markers",
        marker=dict(size=10, color=colors, line=dict(color="#fcfcfb", width=2)),
        error_x=dict(type="data", symmetric=False, array=c["ci_high"] - c["pct_effect"],
                     arrayminus=c["pct_effect"] - c["ci_low"], color=AXIS, thickness=2, width=0),
        customdata=np.stack([c["ci_low"], c["ci_high"], c["p_value"], c["n_level"]], axis=1),
        hovertemplate="%{y}<br>%{x:+.0%} (95% CI %{customdata[0]:+.0%} to %{customdata[1]:+.0%})"
                      "<br>p = %{customdata[2]:.3f}, postings: %{customdata[3]}<extra></extra>",
        showlegend=False,
    ))
    fig.update_xaxes(tickformat="+.0%", title="Difference in advertised salary vs. reference, other factors held constant")
    fig.update_yaxes(showgrid=False)
    finish(fig, "model_effects", "What Is Associated with Higher Pay?",
           "Regression estimates with 95% CI · blue = CI excludes zero", height=120 + 28 * len(c))


def cv_figure(cv: pd.DataFrame) -> None:
    cv = cv.sort_values("mae", ascending=False)
    best = cv["mae"].idxmin()
    fig = go.Figure(go.Bar(
        x=cv["mae"], y=cv.index, orientation="h",
        marker=dict(color=[BLUE if i == best else AXIS for i in cv.index]),
        text=[f"${v:,.0f}  (R² {r:.2f})" for v, r in zip(cv["mae"], cv["r2_log"])],
        textposition="outside", textfont=dict(color=INK_2), cliponaxis=False,
        hovertemplate="%{y}: mean absolute error %{x:$,.0f}<extra></extra>",
    ))
    fig.update_xaxes(tickprefix="$", tickformat="~s", range=[0, cv["mae"].max() * 1.35],
                     title="Mean absolute error on held-out postings (lower is better)")
    fig.update_yaxes(showgrid=False)
    finish(fig, "model_cv", "How Well Does the Model Predict New Postings?",
           "5-fold cross-validation, repeated 20 times", height=290)


SCENARIOS = [  # (label, overrides on the reference profile)
    ("Junior Business Analyst, SQL", {"seniority": "Junior/Associate", "skill_sql": 1}),
    ("Mid-level Business Analyst, SQL", {"skill_sql": 1}),
    ("Mid-level Business Analyst, SQL + Python + Tableau", {"skill_sql": 1, "skill_python": 1, "skill_tableau": 1}),
    ("Mid-level Business Analyst, SQL + Python + Tableau, Northeast",
     {"skill_sql": 1, "skill_python": 1, "skill_tableau": 1, "region": "Northeast"}),
    ("Senior Business Analyst, SQL + Python + Tableau", {"seniority": "Senior/Lead", "skill_sql": 1,
                                                          "skill_python": 1, "skill_tableau": 1}),
]


def scenarios(fit) -> list:
    """Predicted typical (median) advertised salary for illustrative candidate profiles:
    Business Analyst, onsite, South, only the listed skills mentioned."""
    base = {"seniority": REFERENCE["seniority"], "role": REFERENCE["role"], "work": REFERENCE["work"],
            "region": REFERENCE["region"], **{t: 0 for t in SKILLS}}
    rows = []
    for label, change in SCENARIOS:
        frame = pd.DataFrame([{**base, **change}])
        pred = fit.get_prediction(frame).summary_frame(alpha=0.05)
        rows.append({"profile": label, "salary": float(np.exp(pred["mean"].iloc[0])),
                     "ci_low": float(np.exp(pred["mean_ci_lower"].iloc[0])),
                     "ci_high": float(np.exp(pred["mean_ci_upper"].iloc[0]))})
    return rows


def main() -> None:
    d = prepare()
    fit = smf.ols(FORMULA, d).fit(cov_type="HC3")
    ci = fit.conf_int()
    rows = []
    for term in fit.params.index.drop("Intercept"):
        factor, level = term_label(term)
        col = {"Seniority": "seniority", "Role": "role", "Work arrangement": "work", "Region": "region"}.get(factor)
        n_level = int(d[term].sum()) if term in SKILLS else int((d[col] == level).sum())
        rows.append({
            "factor": factor, "level": level, "term": term, "coef_log": fit.params[term],
            "pct_effect": np.exp(fit.params[term]) - 1,
            "ci_low": np.exp(ci.loc[term, 0]) - 1, "ci_high": np.exp(ci.loc[term, 1]) - 1,
            "p_value": fit.pvalues[term], "n_level": n_level,
        })
    coefs = pd.DataFrame(rows)
    coefs.round(4).to_csv(COEF_FILE, index=False)

    cv = pd.DataFrame(cross_validate(d)).groupby("model")[["mae", "r2_log"]].mean()

    base = fit.params["Intercept"]
    results = {
        "n": int(fit.nobs), "n_parameters": int(len(fit.params)),
        "r2": fit.rsquared, "adj_r2": fit.rsquared_adj,
        "f_pvalue": float(fit.f_pvalue),
        "reference": {**REFERENCE, "skills": "not mentioned"},
        "pooled_roles": d.attrs["pooled_roles"],
        "levels": {col: d[col].value_counts().to_dict() for col in ["seniority", "role", "work", "region"]},
        "skill_shares": {SKILL_LABELS[t]: float(d[t].mean()) for t in SKILLS},
        "reference_profile_salary": float(np.exp(base)),
        "cv": cv.round(4).to_dict("index"),
        "scenarios": scenarios(fit),
        "formula": FORMULA,
        "robustness": {
            "selection": selection_check(prepare_all(), d, fit),
            "seniority_validation": seniority_validation(prepare_all()),
            "collinearity": collinearity(d),
            "joint_python_tableau": joint_skill_test(fit),
        },
    }
    RESULTS_FILE.write_text(json.dumps(results, indent=2, default=str))

    effects_figure(coefs)
    cv_figure(cv)

    print(f"n = {results['n']}, R^2 = {fit.rsquared:.3f} (adj {fit.rsquared_adj:.3f})")
    print(cv.round(3).to_string())
    print(coefs[["factor", "level", "pct_effect", "ci_low", "ci_high", "p_value", "n_level"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
