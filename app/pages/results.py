"""APP-5: results view from the experiment CSV.

Final charts and tables, filterable by scenario. Reads data/results.csv (the
output of `python -m cbp.experiments.runner`) or an uploaded CSV. Loading, the
gap and the per-method summary come from cbp.experiments.metrics (EXP-2); the
figures come from cbp.experiments.charts (EXP-7).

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

from cbp.experiments import charts, metrics  # noqa: E402

DEFAULT_CSV = ROOT / "data" / "results.csv"
FILTERS = (
    ("mix_id", "Mix"),
    ("n", "Apps (n)"),
    ("C", "Cache units (C)"),
    ("B", "Bandwidth units (B)"),
    ("qos", "QoS"),
    ("objective", "Objective"),
    ("kinds_spec", "Profile mix"),
)

st.set_page_config(page_title="Results", layout="wide")
st.title("Experiment results")


def load(source) -> pd.DataFrame:
    """Every CSV row (skipped ones too) with its gap and outcome."""
    df = metrics.add_gap(metrics.load_results(source))
    if "qos" in df.columns:  # no QoS is an empty cell in the CSV
        df["qos"] = df["qos"].fillna("").astype(str).replace("", "none")
    return df


@st.cache_data(show_spinner="Drawing charts...")
def render_figures(frame: pd.DataFrame) -> dict[str, bytes]:
    """Figures from charts.py as PNG bytes, cached per filtered table."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        figures = {
            "Gap distribution": charts.plot_gap_distribution(frame, out),
            "Runtime vs n": charts.plot_runtime(frame, out),
            "QoS feasibility": charts.plot_feasibility(frame, out),
        }
        for path in charts.plot_gap_vs_characteristic(frame, out):
            figures[path.stem.replace("_", " ").capitalize()] = path
        return {name: path.read_bytes() for name, path in figures.items()}


# ---------- Data source ----------
uploaded = st.sidebar.file_uploader("Results CSV (optional)", type="csv")
if uploaded is not None:
    source = uploaded
elif DEFAULT_CSV.exists():
    source = DEFAULT_CSV
    st.sidebar.caption(f"Using {DEFAULT_CSV.relative_to(ROOT)}")
else:
    st.info(
        "No results yet. Run `python -m cbp.experiments.runner --out data/results.csv` "
        "or upload a CSV in the sidebar."
    )
    st.stop()

try:
    df = load(source)
except ValueError as error:
    st.error(f"Could not read the CSV: {error}")
    st.stop()

missing = [c for c in charts.COLS.values() if c not in df.columns]
if missing:
    st.error(f"The CSV is missing columns: {missing}")
    st.stop()

# ---------- Scenario filters ----------
st.sidebar.header("Scenario")
mask = pd.Series(True, index=df.index)
for col, label in FILTERS:
    if col not in df.columns:
        continue
    options = sorted(df[col].unique(), key=str)
    chosen = st.sidebar.multiselect(label, options, default=options)
    mask &= df[col].isin(chosen)

view = df[mask]
if view.empty:
    st.warning("No rows match these filters.")
    st.stop()

ran = charts.only_ran(view)
skipped = view[view["status"] != "ok"]

# ---------- Headline numbers ----------
c1, c2, c3 = st.columns(3)
c1.metric("Mixes", view["mix_id"].nunique())
c2.metric("Rows that ran", len(ran))
c3.metric("Skipped (brute force too big)", len(skipped))

if ran.empty:
    st.warning("Every selected row was skipped, so there is nothing to show.")
    st.stop()

# ---------- Tables ----------
st.subheader("Summary by algorithm")
extra = ran.groupby("algorithm").agg(
    mean_score=("score", "mean"),
    median_seconds=("seconds", "median"),
    mean_evaluated=("evaluated", "mean"),
)
summary = metrics.summarize(view).merge(extra, on="algorithm", how="left")
st.dataframe(summary, hide_index=True, width="stretch")
st.caption(
    "gap = (optimum - method) / optimum on the objective score, averaged only over the "
    "'ok' mixes. qos_violated: the method broke QoS although a feasible allocation exists. "
    "qos_impossible: no allocation meets QoS. skipped: the method was not run."
)

st.subheader("Gap per mix")
heuristics = [h for h in charts.HEURISTICS if h in set(ran["algorithm"])]
gap_table = ran[ran["algorithm"].isin(heuristics)].pivot_table(
    index="mix_id", columns="algorithm", values="gap", aggfunc="first", dropna=False
)
st.dataframe(gap_table, width="stretch")

# ---------- Charts (EXP-7) ----------
st.subheader("Charts")
figures = render_figures(ran)
cols = st.columns(2)
for i, (name, png) in enumerate(figures.items()):
    with cols[i % 2]:
        st.markdown(f"**{name}**")
        st.image(png)

if not any(trait in ran.columns for trait in charts.CHARACTERISTICS):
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
        st.dataframe(
            skipped[["mix_id", "algorithm", "status", "n", "C", "B", "qos"]],
            hide_index=True,
            width="stretch",
        )