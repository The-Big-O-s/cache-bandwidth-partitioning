"""APP-5: results view from the experiment CSV.

Final charts and tables, filterable by scenario. Reads data/results.csv (the
output of `python -m cbp.experiments.runner`) or an uploaded CSV, and reuses the
figures from cbp.experiments.charts (EXP-7).

Lives in app/pages/ so Streamlit adds it next to streamlit_app.py as a page.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

# Streamlit does not add src/ to the import path, so add it here.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from cbp.experiments import charts  # noqa: E402

DEFAULT_CSV = ROOT / "data" / "results.csv"
TEXT_COLUMNS = {
    c: str for c in ("mix_id", "kinds_spec", "kinds", "qos", "cache", "bandwidth", "objective", "status")
}
NUMERIC_COLUMNS = ("n", "C", "B", "score", "total", "evaluated", "seconds")

st.set_page_config(page_title="Results", layout="wide")
st.title("Experiment results")


def load(source) -> pd.DataFrame:
    # keep_default_na=False: empty cells stay "" (skipped rows, no-QoS mixes).
    return pd.read_csv(source, dtype=TEXT_COLUMNS, keep_default_na=False)


def prepare(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (rows that ran, rows that were skipped). Gap is computed on the full set."""
    skipped = raw[raw["status"] != "ok"].copy()
    df = raw[raw["status"] == "ok"].copy()
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col])
    df["feasible"] = df["feasible"].astype(str).str.lower().eq("true")
    df["qos"] = df["qos"].replace("", "none")
    df = charts.add_gap(df)
    return df, skipped


# ---------- Data source ----------
uploaded = st.sidebar.file_uploader("Results CSV (optional)", type="csv")
if uploaded is not None:
    raw = load(uploaded)
elif DEFAULT_CSV.exists():
    raw = load(DEFAULT_CSV)
    st.sidebar.caption(f"Using {DEFAULT_CSV.relative_to(ROOT)}")
else:
    st.info(
        "No results yet. Run `python -m cbp.experiments.runner --out data/results.csv` "
        "or upload a CSV in the sidebar."
    )
    st.stop()

required = {"mix_id", "algorithm", "status", "score", "feasible", "seconds", "n", "C", "B", "qos"}
if required - set(raw.columns):
    st.error(f"The CSV is missing columns: {sorted(required - set(raw.columns))}")
    st.stop()

df, skipped = prepare(raw)

# ---------- Scenario filters ----------
st.sidebar.header("Scenario")
FILTERS = (
    ("mix_id", "Mix"),
    ("n", "Apps (n)"),
    ("C", "Cache units (C)"),
    ("B", "Bandwidth units (B)"),
    ("qos", "QoS"),
    ("objective", "Objective"),
    ("kinds_spec", "Profile mix"),
)
mask = pd.Series(True, index=df.index)
skipped_mask = pd.Series(True, index=skipped.index)
for col, label in FILTERS:
    if col not in df.columns:
        continue
    options = sorted(df[col].unique(), key=str)
    chosen = st.sidebar.multiselect(label, options, default=options)
    mask &= df[col].isin(chosen)
    if col in skipped.columns:
        skipped_mask &= skipped[col].astype(str).isin([str(c) for c in chosen]) | (col == "qos")

view = df[mask]
if view.empty:
    st.warning("No rows match these filters.")
    st.stop()

# ---------- Headline numbers ----------
c1, c2, c3 = st.columns(3)
c1.metric("Mixes", view["mix_id"].nunique())
c2.metric("Rows", len(view))
c3.metric("Skipped (brute force too big)", len(skipped[skipped_mask]))

# ---------- Tables ----------
st.subheader("Summary by algorithm")
summary = (
    view.groupby("algorithm")
    .agg(
        mixes=("mix_id", "nunique"),
        mean_score=("score", "mean"),
        mean_gap=("gap", "mean"),
        max_gap=("gap", "max"),
        qos_met=("feasible", "mean"),
        median_seconds=("seconds", "median"),
        mean_evaluated=("evaluated", "mean"),
    )
    .reset_index()
)
st.dataframe(summary, hide_index=True, width="stretch")
st.caption(
    "gap = (optimum - method) / optimum on the objective score. It is empty when a "
    "method breaks QoS or the mix has no feasible optimum, and those cases are left out of the averages."
)

st.subheader("Gap per mix")
heuristics = [h for h in charts.HEURISTICS if h in set(view["algorithm"])]
gap_table = view[view["algorithm"].isin(heuristics)].pivot_table(
    index="mix_id", columns="algorithm", values="gap", aggfunc="first", dropna=False
)
st.dataframe(gap_table, width="stretch")

# ---------- Charts (EXP-7) ----------
st.subheader("Charts")
with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp)
    figures = {
        "Gap distribution": charts.plot_gap_distribution(view, out),
        "Runtime vs n": charts.plot_runtime(view, out),
        "QoS feasibility": charts.plot_feasibility(view, out),
    }
    extra = charts.plot_gap_vs_characteristic(view, out)
    for path in extra:
        figures[path.stem.replace("_", " ").capitalize()] = path

    names = list(figures)
    cols = st.columns(2)
    for i, name in enumerate(names):
        with cols[i % 2]:
            st.markdown(f"**{name}**")
            st.image(figures[name].read_bytes())

if not extra:
    st.caption(
        "Gap-vs-characteristic charts need the MOD-4 columns "
        f"({', '.join(charts.CHARACTERISTICS)}) in the CSV (EXP-6)."
    )

# ---------- Raw data ----------
with st.expander("Rows"):
    st.dataframe(view, hide_index=True, width="stretch")
    st.download_button("Download filtered CSV", view.to_csv(index=False), "results_filtered.csv", "text/csv")

if len(skipped):
    with st.expander("Skipped rows"):
        st.dataframe(skipped[["mix_id", "algorithm", "status", "n", "C", "B"]], hide_index=True, width="stretch")