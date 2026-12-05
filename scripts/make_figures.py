"""Step 3 - market baseline charts and summary numbers.

Input : data/processed/business_analysis_jobs_clean.csv
Output: figures/<name>.png   static image for the Word report and slides
        figures/<name>.json  Plotly figure for the interactive website
        data/processed/market_summary.json   headline numbers quoted on the pages

All charts share one Plotly template (ad688) so the site looks consistent; the
skill-gap charts in Module 3 can import it:  from make_figures import TEMPLATE

Usage:
    python scripts/make_figures.py
"""

import json

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

import config as C

# ---------------------------------------------------------------------------
# Shared look: light surface, recessive hairline grid, text in ink tokens,
# categorical hues in fixed order (blue, then orange) - never cycled.
# ---------------------------------------------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

TEMPLATE = go.layout.Template(layout=dict(
    font=dict(family=FONT, size=13, color=INK_2),
    title=dict(font=dict(size=17, color=INK), xref="container", x=0.015, xanchor="left",
               yref="container", y=1, yanchor="top", pad=dict(t=16)),
    paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
    colorway=[BLUE, ORANGE],
    xaxis=dict(gridcolor=GRID, gridwidth=1, linecolor=AXIS, zeroline=False, ticks="", automargin=True,
               tickfont=dict(color=MUTED), title=dict(font=dict(color=INK_2), standoff=12)),
    yaxis=dict(gridcolor=GRID, gridwidth=1, linecolor=AXIS, zeroline=False, ticks="", automargin=True,
               tickfont=dict(color=INK_2), title=dict(font=dict(color=INK_2), standoff=12)),
    legend=dict(orientation="h", yanchor="bottom", y=1.03, x=0, font=dict(color=INK_2), title=None),
    hoverlabel=dict(bgcolor="white", bordercolor=AXIS, font=dict(family=FONT, color=INK, size=12)),
    margin=dict(l=20, r=40, t=95, b=40),
    barcornerradius=4,
    bargap=0.35,
))
pio.templates["ad688"] = TEMPLATE

def subtitle(text: str) -> str:
    return f"<span style='font-size:13px;color:{INK_2}'>{text}</span>"


def finish(fig: go.Figure, name: str, title: str, sub: str, height: int, verbose: bool = True) -> None:
    """Apply the template and save PNG + JSON. The data source goes in the
    Quarto figure caption, so charts carry no footer text."""
    has_legend = sum(1 for t in fig.data if t.showlegend is not False) >= 2
    fig.update_layout(template="ad688", height=height,
                      title=dict(text=f"{title}<br>{subtitle(sub)}"),
                      margin=dict(t=125 if has_legend else 95))
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.write_json(C.FIGURES_DIR / f"{name}.json")
    fig.write_image(C.FIGURES_DIR / f"{name}.png", width=900, height=height, scale=2)
    if verbose:
        print(f"  figures/{name}.png + .json")


def hbar(counts: pd.Series, name: str, title: str, sub: str, label_fmt="{:,}",
         colors=None, hover="%{y}: %{x:,} postings<extra></extra>") -> None:
    """Horizontal bars, largest on top, value at the bar tip."""
    counts = counts.iloc[::-1]
    fig = go.Figure(go.Bar(
        x=counts.values, y=counts.index.astype(str), orientation="h",
        marker=dict(color=colors[::-1] if colors is not None else BLUE),
        text=[label_fmt.format(v) for v in counts.values], textposition="outside",
        textfont=dict(color=INK_2), cliponaxis=False, hovertemplate=hover,
    ))
    fig.update_xaxes(showgrid=True, showticklabels=False, range=[0, counts.max() * 1.15])
    fig.update_yaxes(showgrid=False, linecolor=AXIS)
    finish(fig, name, title, sub, height=110 + 34 * len(counts))


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def volume_by_month(df: pd.DataFrame) -> None:
    # A month the data only just reach (e.g. 1 October) would read as a collapse
    last_day = pd.Timestamp(df["posted_date"].max())
    partial = last_day.day < 15
    data = df[df["posted_month"] != last_day.strftime("%Y-%m")] if partial else df
    monthly = (data.groupby(["posted_month", "role_group"]).size().unstack(fill_value=0)
                   .reindex(columns=["Core", "Adjacent"], fill_value=0).sort_index())
    monthly.index = pd.to_datetime(monthly.index + "-01")
    fig = go.Figure()
    labels = {"Core": "Core business-analysis roles", "Adjacent": "Adjacent analytics roles"}
    for group, color in (("Core", BLUE), ("Adjacent", ORANGE)):
        series = monthly[group]
        fig.add_trace(go.Scatter(
            x=series.index, y=series.values, name=labels[group], mode="lines+markers",
            line=dict(color=color, width=2), marker=dict(size=8, color=color, line=dict(color=SURFACE, width=2)),
            hovertemplate=f"{labels[group]}<br>%{{x|%B %Y}}: %{{y:,}} postings<extra></extra>",
        ))
        fig.add_annotation(x=series.index[-1], y=series.values[-1], text=f"{series.values[-1]:,}",
                           xanchor="left", xshift=8, showarrow=False, font=dict(color=INK_2, size=12))
    fig.update_xaxes(showgrid=False, tickformat="%b<br>%Y", dtick="M1", title=None)
    fig.update_yaxes(title="Postings per month", rangemode="tozero")
    note = f" · {last_day:%b %Y} omitted (partial month)" if partial else ""
    finish(fig, "volume_by_month", "Job postings per month",
           f"NAICS {C.NAICS_CODE}{note}", height=460)


def salary_by_role(df: pd.DataFrame) -> None:
    paid = df[df["salary_disclosed"]].copy()
    counts = paid["role"].value_counts()
    small = counts[counts < C.MIN_SALARIES_PER_ROLE].index
    other = "Other adjacent roles"
    if len(small):
        other = f"Other adjacent ({', '.join(sorted(r.replace(' Analyst', '') for r in small))})"
        paid.loc[paid["role"].isin(small), "role"] = other
    order = paid.groupby("role")["salary_annual"].median().sort_values().index
    fig = go.Figure()
    for role in order:
        values = paid.loc[paid["role"] == role, "salary_annual"]
        group = paid.loc[paid["role"] == role, "role_group"].iloc[0]
        fig.add_trace(go.Box(
            x=values, name=f"{role} (n={len(values):,})", orientation="h",
            marker=dict(color=BLUE if group == "Core" else ORANGE, size=5, opacity=0.5),
            line=dict(width=1.5), fillcolor="rgba(0,0,0,0)", boxpoints="outliers",
            showlegend=False,
            hovertemplate="%{x:$,.0f}<extra>" + role + "</extra>",
        ))
    # legend entries for the two role groups (identity never by color alone)
    for group, color in (("Core", BLUE), ("Adjacent", ORANGE)):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=f"{group} roles",
                                 marker=dict(color=color, size=10, symbol="square")))
    fig.update_xaxes(title="Annual salary (USD)", tickprefix="$", tickformat="~s")
    fig.update_yaxes(showgrid=False)
    share = paid.shape[0] / max(len(df), 1)
    finish(fig, "salary_by_role", "Advertised annual salary by role",
           f"Postings stating pay ({share:.0%}) · box = middle 50%, line = median",
           height=140 + 52 * len(order))


def top_states(df: pd.DataFrame) -> None:
    counts = df.loc[df["state_name"] != "Not stated", "state_name"].value_counts().head(10)
    hbar(counts, "top_states", "Where the jobs are: top 10 states",
         "Number of postings by state")


def share_hbar(values: pd.Series, order: list, name: str, title: str, sub: str) -> None:
    """Shares in a fixed (ordinal) order, first category on top, computed only
    over postings that state the field; the subtitle says how many do, so a
    large 'not stated' share is visible without dwarfing the real answers."""
    stated = values[values != "Not stated"]
    order = [o for o in order if o != "Not stated"]
    counts = stated.value_counts().reindex(order, fill_value=0)
    share = counts / counts.sum()
    sub = f"{sub} · among the {len(stated):,} postings ({len(stated) / len(values):.0%}) that state it"
    labels = counts.index[::-1]
    fig = go.Figure(go.Bar(
        x=share.values[::-1], y=labels, orientation="h", marker=dict(color=BLUE),
        text=[f"{v:.0%}" for v in share.values[::-1]], textposition="outside",
        textfont=dict(color=INK_2), cliponaxis=False, customdata=counts.values[::-1],
        hovertemplate="%{y}: %{customdata:,} postings (%{x:.0%})<extra></extra>",
    ))
    fig.update_xaxes(showticklabels=False, range=[0, share.max() * 1.2])
    fig.update_yaxes(showgrid=False)
    finish(fig, name, title, sub, height=130 + 34 * len(counts))


def experience(df: pd.DataFrame) -> None:
    order = [label for label, *_ in C.EXPERIENCE_BANDS]
    share_hbar(df["experience_band"], order, "experience", "How much experience employers ask for",
               "Minimum years requested")


def education(df: pd.DataFrame) -> None:
    share_hbar(df["min_education"], C.EDUCATION_ORDER, "education", "Minimum education requested",
               "Lowest degree accepted")


def remote(df: pd.DataFrame) -> None:
    share_hbar(df["remote_type"], ["Onsite", "Hybrid", "Remote"], "remote",
               "Remote, hybrid or onsite?", "Work arrangement")


SENIORITY_ORDER = ["Junior/Associate", "Mid/unspecified", "Senior/Lead"]


def salary_by_seniority(df: pd.DataFrame) -> None:
    """Median advertised salary by title seniority, core vs adjacent roles."""
    paid = df[df["salary_disclosed"]]
    fig = go.Figure()
    for group, color in (("Core", BLUE), ("Adjacent", ORANGE)):
        sub = paid[paid["role_group"] == group]
        med = sub.groupby("seniority")["salary_annual"].median().reindex(SENIORITY_ORDER)
        n = sub["seniority"].value_counts().reindex(SENIORITY_ORDER, fill_value=0)
        fig.add_trace(go.Bar(
            x=med.values, y=SENIORITY_ORDER, orientation="h", name=f"{group} roles",
            marker=dict(color=color), customdata=n.values,
            text=[f"${v / 1000:,.0f}k (n={k})" if pd.notna(v) else "" for v, k in zip(med.values, n.values)],
            textposition="outside", textfont=dict(color=INK_2), cliponaxis=False,
            hovertemplate=f"{group} roles, %{{y}}: median %{{x:$,.0f}} (n=%{{customdata}})<extra></extra>",
        ))
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.12)
    fig.update_xaxes(tickprefix="$", tickformat="~s", range=[0, paid["salary_annual"].median() * 1.9],
                     title="Median annual salary (USD)")
    fig.update_yaxes(showgrid=False, autorange="reversed")
    finish(fig, "salary_by_seniority", "Seniority drives pay",
           "Median advertised salary by title level · postings stating pay", height=380)


def top_employers(df: pd.DataFrame) -> None:
    known = df[df["company_name"] != "Not stated"]
    counts = known["company_name"].value_counts().head(15)
    staffing = known.groupby("company_name")["is_staffing_agency"].agg(lambda s: bool(s.fillna(False).mean() >= 0.5))
    colors = [ORANGE if staffing.get(name, False) else BLUE for name in counts.index]
    hbar(counts, "top_employers", "Top 15 hiring employers",
         "Postings per employer; orange = staffing agency or job board", colors=colors)


def summary(df: pd.DataFrame) -> dict:
    paid = df[df["salary_disclosed"]]
    def pct(x):
        return round(float(x), 3)
    out = {
        "n_postings": int(len(df)),
        "date_min": str(df["posted_date"].min()),
        "date_max": str(df["posted_date"].max()),
        "n_employers": int(df.loc[df["company_name"] != "Not stated", "company_name"].nunique()),
        "share_salary_disclosed": pct(df["salary_disclosed"].mean()),
        "median_salary": float(paid["salary_annual"].median()) if len(paid) else None,
        "median_salary_by_role": paid.groupby("role")["salary_annual"].median().round(-2).to_dict(),
        "n_by_role": df["role"].value_counts().to_dict(),
        "top_state": df.loc[df["state_name"] != "Not stated", "state_name"].value_counts().idxmax(),
        "share_remote": pct(df["remote_type"].eq("Remote").mean()),
        "share_hybrid": pct(df["remote_type"].eq("Hybrid").mean()),
        "share_onsite": pct(df["remote_type"].eq("Onsite").mean()),
        "share_bachelor_or_less": pct(df["min_education"].isin(["High school", "Certificate", "Associate", "Bachelor's"]).mean()),
        "share_education_stated": pct(df["min_education"].ne("Not stated").mean()),
        "share_experience_stated": pct(df["experience_band"].ne("Not stated").mean()),
        "share_remote_stated": pct(df["remote_type"].ne("Not stated").mean()),
        "n_with_salary": int(df["salary_disclosed"].sum()),
        "busiest_month": df["posted_month"].value_counts().idxmax(),
        "busiest_month_share": pct(df["posted_month"].value_counts(normalize=True).max()),
        "share_0_4_years": pct(df["experience_band"].isin(["0-1 years", "2-4 years"]).mean()),
        "share_staffing": pct(df["is_staffing_agency"].fillna(False).astype(bool).mean()),
        "n_salary_by_role": paid["role"].value_counts().to_dict(),
        # Pay disclosure differs by state, so pooled medians lean toward states that publish pay
        "salary_disclosure_by_state": (
            df[df["state_name"] != "Not stated"].groupby("state_name")
              .agg(postings=("job_id", "size"), disclosed=("salary_disclosed", "mean"),
                   median_salary=("salary_annual", "median"))
              .query("postings >= 15").round({"disclosed": 3, "median_salary": -2})
              .sort_values("disclosed").to_dict("index")),
        "top_employer": df.loc[df["company_name"] != "Not stated", "company_name"].value_counts().idxmax(),
        "top_direct_employer": df.loc[(df["company_name"] != "Not stated") & ~df["is_staffing_agency"].fillna(False).astype(bool),
                                      "company_name"].value_counts().idxmax(),
    }
    C.MARKET_SUMMARY_FILE.write_text(json.dumps(out, indent=2, default=str))
    return out


def main() -> None:
    df = pd.read_csv(C.CLEAN_FILE, parse_dates=["posted_date"])
    df["posted_date"] = df["posted_date"].dt.date
    print(f"Building figures from {len(df):,} postings")
    volume_by_month(df)
    salary_by_role(df)
    salary_by_seniority(df)
    top_states(df)
    experience(df)
    education(df)
    remote(df)
    top_employers(df)
    s = summary(df)
    print(f"Summary -> {C.MARKET_SUMMARY_FILE.relative_to(C.ROOT)} (median salary {s['median_salary']:,.0f})")


if __name__ == "__main__":
    main()
