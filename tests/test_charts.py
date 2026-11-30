import numpy as np
import pandas as pd
import pytest

from cbp.experiments import charts

def _synthetic_csv(path, with_characteristics=True):
    rng = np.random.default_rng(0)
    rows = []
    for mix in range(30):
        n = 2 + mix % 4
        opt = 100 + rng.random() * 10
        trait = rng.random()
        base = {"mix_id": mix, "n": n}
        if with_characteristics:
            base.update(cache_sensitivity=trait, memory_intensity=rng.random(), nonlinearity=rng.random())
        for method, factor, secs in [("dp", 1.0, 0.01 * n**2), ("greedy", 0.95, 0.001 * n),
                                     ("equal_split", 0.8, 1e-5)]:
            value = opt * factor
            rows.append({**base, "algorithm": method, "total": value, "score": value,
                         "feasible": True, "seconds": secs, "status": "ok"})
    pd.DataFrame(rows).to_csv(path, index=False)

def test_gap_is_computed_against_the_optimum():
    df = pd.DataFrame({
        "mix_id": [1, 1, 1], "algorithm": ["dp", "greedy", "equal_split"], "n": [3] * 3,
        "total": [10.0, 8.0, 5.0], "score": [10.0, 8.0, 5.0],
        "feasible": [True] * 3, "seconds": [1.0] * 3,
    })
    g = charts.add_gap(df).set_index("algorithm")["gap"]
    assert g["dp"] == pytest.approx(0.0)
    assert g["greedy"] == pytest.approx(0.2)
    assert g["equal_split"] == pytest.approx(0.5)

def test_gap_uses_score_not_total():
    # worst objective: total is large, score (slowest app) is small
    df = pd.DataFrame({
        "mix_id": [1, 1], "algorithm": ["dp", "equal_split"], "n": [3, 3],
        "total": [30.0, 9.0], "score": [0.5, 0.4], "feasible": [True, True], "seconds": [1.0, 1.0],
    })
    gaps = charts.add_gap(df).set_index("algorithm")["gap"]
    assert gaps["equal_split"] == pytest.approx(0.2)
    assert (charts.add_gap(df)["gap"].dropna() >= 0).all()

def test_infeasible_method_is_excluded_from_the_gap():
    df = pd.DataFrame({
        "mix_id": [1, 1], "algorithm": ["dp", "greedy"], "n": [3, 3],
        "total": [10.0, 9.0], "score": [10.0, 9.0],
        "feasible": [True, False], "seconds": [1.0, 1.0],
    })
    g = charts.add_gap(df).set_index("algorithm")["gap"]
    assert np.isnan(g["greedy"])

def test_gap_is_nan_without_a_feasible_optimum():
    df = pd.DataFrame({
        "mix_id": [1, 1], "algorithm": ["dp", "greedy"], "n": [3, 3],
        "total": [0.0, 9.0], "score": [0.0, 9.0],
        "feasible": [False, True], "seconds": [1.0, 1.0],
    })
    assert charts.add_gap(df)["gap"].isna().all()

def test_csv_missing_required_columns_gives_clear_error(tmp_path):
    p = tmp_path / "bad.csv"
    pd.DataFrame({"x": [1]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="Missing columns"):
        charts.load_results(p)

def test_build_all_generates_every_figure(tmp_path):
    csv = tmp_path / "results.csv"
    _synthetic_csv(csv)
    paths = charts.build_all(csv, tmp_path / "figs")
    names = {p.name for p in paths}
    assert {"gap_distribution.png", "runtime.png", "feasibility.png", "gap_vs_cache_sensitivity.png"} <= names
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)

def test_build_all_skips_missing_characteristics(tmp_path):
    csv = tmp_path / "results.csv"
    _synthetic_csv(csv, with_characteristics=False)
    paths = charts.build_all(csv, tmp_path / "figs")
    assert {p.name for p in paths} == {"gap_distribution.png", "runtime.png", "feasibility.png"}

def test_feasibility_share_per_method(tmp_path):
    df = pd.DataFrame({
        "mix_id": [1, 2, 1, 2], "algorithm": ["dp", "dp", "equal_split", "equal_split"], "n": [3] * 4,
        "total": [10.0, 10.0, 5.0, 5.0], "score": [10.0, 10.0, 5.0, 5.0],
        "feasible": [True, True, True, False], "seconds": [1.0] * 4,
    })
    path = charts.plot_feasibility(df, tmp_path)
    assert path.exists() and path.stat().st_size > 0
    
def test_optimum_prefers_dp_and_falls_back_to_exact():
    with_dp = pd.DataFrame({"algorithm": ["dp", "exact", "greedy"]})
    only_exact = pd.DataFrame({"algorithm": ["exact", "greedy"]})
    assert charts.optimum_method(with_dp) == "dp"
    assert charts.optimum_method(only_exact) == "exact"
    
def test_skipped_exact_is_not_a_feasible_point_in_feasibility_chart(tmp_path):
    csv = tmp_path / "results.csv"
    pd.DataFrame([
        {"mix_id": 1, "algorithm": "dp", "n": 4, "score": 1.0, "total": 1.0,
         "feasible": True, "seconds": 0.1, "status": "ok"},
        {"mix_id": 1, "algorithm": "exact", "n": 4, "score": None, "total": None,
         "feasible": None, "seconds": None, "status": "skipped"},
    ]).to_csv(csv, index=False)
    df = charts.load_results(csv)
    rate = df.groupby("algorithm")["feasible"].mean()
    assert "exact" not in rate.index
    path = charts.plot_feasibility(df, tmp_path)
    assert path.exists()