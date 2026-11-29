"""Streamlit app: build a problem (workload mix, C, B, QoS), look at its
miss-rate curves and compare the partitioning algorithms (APP-1 + APP-2).
Run from the repo root:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations
import sys
from pathlib import Path

# Streamlit does not add src/ to the import path (pytest does), so add it here.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from cbp.algorithms.registry import (  # noqa: E402
    BRUTE_FORCE_MAX_EVALUATIONS,
    allocation_frame,
    available_algorithms,
    run_all,
    summary_frame,
)

from cbp.model.problem import Problem  # noqa: E402
from cbp.model.workload import KINDS, make_mix  # noqa: E402

st.set_page_config(page_title="Cache & bandwidth partitioning", layout="wide")
st.title("Cache & bandwidth partitioning")

# ---------- Inputs ----------
with st.sidebar:
    st.header("Problem")
    n = st.number_input("Number of apps (n)", min_value=1, max_value=8, value=4, step=1)
    seed = st.number_input("Seed", min_value=0, value=0, step=1)
    cache_units = st.number_input("Cache units (C)", min_value=int(n), value=max(16, int(n)), step=1)
    bandwidth_units = st.number_input("Bandwidth units (B)", min_value=int(n), value=max(16, int(n)), step=1)
    qos = st.slider("QoS (minimum normalized performance)", 0.0, 1.0, 0.0, 0.05)
    random_kinds = st.checkbox("Random program types", value=True)
    kinds = None
    if not random_kinds:
        kinds = [
            st.selectbox(f"App {i} type", KINDS, index=i % len(KINDS), key=f"kind_{i}")
            for i in range(int(n))
        ]

# ---------- Problem ----------
mix = make_mix(int(n), seed=int(seed), kinds=kinds)
problem = Problem(mix, C=int(cache_units), B=int(bandwidth_units), qos=qos or None)

st.subheader("Workload mix")
st.dataframe(
    pd.DataFrame(
        [
            {
                "name": w.name, "kind": w.kind, "floor": round(w.floor, 3),
                "steepness": round(w.steepness, 3), "midpoint": round(w.midpoint, 2),
                "mem_intensity": round(w.mem_intensity, 1), "base_cpi": round(w.base_cpi, 2),
                "qos": problem.qos[i] if problem.qos else 0.0,
            }
            for i, w in enumerate(problem.workloads)
        ]
    ),
    hide_index=True,
    width="stretch",
)

# ---------- Algorithm comparison (APP-2) ----------

st.subheader("Algorithm comparison")
st.subheader("Miss-rate curves")
curves = pd.DataFrame({w.name: w.miss_curve(problem.C) for w in problem.workloads})
curves.index.name = "cache units"
st.line_chart(curves)

st.subheader("Algorithm comparison")
algorithms = available_algorithms()
chosen = st.multiselect("Algorithms", list(algorithms), default=list(algorithms))

if st.button("Run comparison"):
    results, skipped = run_all(problem, algorithms, chosen)
    st.session_state["comparison"] = (problem, results, skipped)

saved = st.session_state.get("comparison")
if saved is not None and saved[0] == problem:
    _, results, skipped = saved
    if skipped:
        st.info(
            f"Skipped {', '.join(skipped)}: more than {BRUTE_FORCE_MAX_EVALUATIONS:,} "
            "allocations to try at this size. Use fewer apps or smaller C and B."
        )
    if results:
        summary = summary_frame(results)
        st.dataframe(summary, hide_index=True, width="stretch")
        st.bar_chart(summary.set_index("algorithm")["score"])
        if not summary["feasible"].all():
            st.warning("Algorithms marked feasible = False break the QoS requirement.")
        with st.expander("Allocation per app"):
            st.dataframe(allocation_frame(problem, results), hide_index=True, width="stretch")
    else:
        st.write("Pick at least one algorithm.")
else:
    st.caption("Press 'Run comparison' to run the selected algorithms on this problem.")

st.caption(
    f"Problem: n = {problem.n}, C = {problem.C} cache units, B = {problem.B} bandwidth units, "
    f"QoS >= {qos:.2f} per app."
)