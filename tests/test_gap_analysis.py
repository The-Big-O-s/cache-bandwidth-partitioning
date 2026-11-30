"""Tests for EXP-6: gap vs program characteristics."""
import numpy as np
import pandas as pd
import pytest

from cbp.experiments import gap_analysis as ga
from cbp.experiments import metrics
from cbp.experiments.full_run import run_full
from cbp.experiments.runner import FEATURE_COLUMNS, run_mix, write_csv
from cbp.experiments.sweeps import SweepPoint, to_mix_spec
from cbp.model.characterization import METRICS, mix_features


def _row(mix, algorithm, score, feasible=True, status="ok", **extra):
    base = {
        "mix_id": str(mix), "algorithm": algorithm, "status": status,
        "score": score, "feasible": feasible,
        "n": 2, "C": 8, "B": 8, "qos": "", "kinds_spec": "random", "objective": "sum",
        **{f: 0.0 for f in FEATURE_COLUMNS},
    }
    base.update(extra)
    return base


def _frame(rows):
    return ga.add_scenario(metrics.add_gap(pd.DataFrame(rows)))


def _mixes_with_gap(feature, values, gaps, algorithm="greedy"):
    rows = []
    for i, (v, g) in enumerate(zip(values, gaps)):
        rows.append(_row(i, "dp", 10.0, **{feature: v}))
        rows.append(_row(i, algorithm, 10.0 * (1 - g), **{feature: v}))
    return _frame(rows)


# ---------- runner columns ----------

def test_runner_rows_carry_the_mix_features():
    spec = to_mix_spec(SweepPoint(n=3, seed=1, contention="medium", qos=None, mix="cache_sensitive"))
    row = run_mix(spec)[0]
    problem = spec.problem()
    mean = mix_features(problem.workloads, c_ref=problem.C, how="mean")
    peak = mix_features(problem.workloads, c_ref=problem.C, how="max")
    for m in METRICS:
        assert row[m] == pytest.approx(mean[m])
        assert row[f"{m}_max"] == pytest.approx(peak[m])
        assert row[f"{m}_max"] >= row[m] - 1e-12


def test_load_asks_to_rerun_when_features_are_missing(tmp_path):
    path = tmp_path / "old.csv"
    pd.DataFrame([_row(0, "dp", 1.0)]).drop(columns=list(FEATURE_COLUMNS)).to_csv(path, index=False)
    with pytest.raises(ValueError, match="MOD-4"):
        ga.load(path)


# ---------- scenario columns ----------

def test_scenario_recovers_the_sweep_levels():
    point = SweepPoint(n=3, seed=0, contention="high", qos=0.5, mix="streaming_heavy", objective="worst")
    df = ga.add_scenario(pd.DataFrame(run_mix(to_mix_spec(point))))
    assert set(df["contention"]) == {"high"}
    assert set(df["qos_level"]) == {"0.5"}
    assert set(df["mix"]) == {"streaming_heavy"}


def test_scenario_labels_outside_the_sweep():
    df = ga.add_scenario(pd.DataFrame([
        _row(0, "dp", 1.0, C=9, B=6, n=3, qos="0.3|0.5|0.3", kinds_spec="cliff|cliff|cliff"),
        _row(1, "dp", 1.0, qos=np.nan, kinds_spec="random"),
    ]))
    assert df.loc[0, "contention"] == "C/n=3,B/n=2"
    assert df.loc[0, "qos_level"] == "mixed"
    assert df.loc[0, "mix"] == "custom"
    assert (df.loc[1, "contention"], df.loc[1, "qos_level"], df.loc[1, "mix"]) == ("medium", "none", "random")


# ---------- correlations and groups ----------

def test_correlation_follows_the_gap():
    df = _mixes_with_gap("nonconvexity", [0.0, 0.1, 0.2, 0.3, 0.4], [0.0, 0.01, 0.02, 0.05, 0.09])
    corr = ga.correlations(df).set_index(["algorithm", "feature"])
    assert corr.loc[("greedy", "nonconvexity"), "spearman"] == pytest.approx(1.0)
    assert corr.loc[("greedy", "nonconvexity"), "mixes"] == 5
    # A metric that never changes says nothing.
    assert np.isnan(corr.loc[("greedy", "memory_intensity"), "spearman"])


def test_groups_split_into_equal_terciles():
    values = list(range(9))
    df = _mixes_with_gap("cache_sensitivity", values, [v / 100 for v in values])
    g = ga.groups(df, features=["cache_sensitivity"]).set_index("level")
    assert list(g.index) == list(ga.TERCILES)
    assert list(g["mixes"]) == [3, 3, 3]
    assert g.loc["low", "gap_mean"] < g.loc["mid", "gap_mean"] < g.loc["high", "gap_mean"]


def test_qos_violation_is_counted_not_averaged_as_a_gap():
    rows = []
    for i in range(3):
        rows.append(_row(i, "dp", 10.0, cache_sensitivity=i))
        rows.append(_row(i, "greedy", 9.0, feasible=(i != 2), cache_sensitivity=i))
    g = ga.groups(_frame(rows), features=["cache_sensitivity"]).set_index("level")
    assert g.loc["high", "qos_violated"] == 1.0
    assert np.isnan(g.loc["high", "gap_mean"])
    assert g.loc["low", "gap_mean"] == pytest.approx(0.1)


def test_mixes_without_a_feasible_optimum_are_left_out():
    rows = [
        _row(0, "dp", 10.0), _row(0, "greedy", 9.0),
        _row(1, "dp", 10.0, feasible=False), _row(1, "greedy", 9.0, feasible=False),
    ]
    df = _frame(rows)
    assert list(ga.winners(df)["mix_id"]) == ["0"]
    assert ga.correlations(df)["mixes"].max() == 1


# ---------- winners ----------

def test_winner_rules():
    rows = [
        # 0: higher score wins
        _row(0, "dp", 10.0), _row(0, "greedy", 9.0), _row(0, "equal_split", 8.0),
        # 1: meeting QoS beats a higher score that breaks it
        _row(1, "dp", 10.0), _row(1, "greedy", 9.5, feasible=False), _row(1, "equal_split", 8.0),
        # 2: same score -> tie
        _row(2, "dp", 10.0), _row(2, "greedy", 9.0), _row(2, "equal_split", 9.0),
        # 3: both heuristics break QoS
        _row(3, "dp", 10.0), _row(3, "greedy", 9.0, feasible=False),
        _row(3, "equal_split", 8.0, feasible=False),
    ]
    w = ga.winners(_frame(rows)).set_index("mix_id")["winner"]
    assert w.to_dict() == {"0": "greedy", "1": "equal_split", "2": "tie", "3": "none"}


def test_win_rates_add_up_per_level():
    rows = []
    for i, (obj, best) in enumerate([("sum", "greedy"), ("sum", "equal_split"), ("worst", "greedy")]):
        other = "equal_split" if best == "greedy" else "greedy"
        rows += [_row(i, "dp", 10.0, objective=obj), _row(i, best, 9.0, objective=obj),
                 _row(i, other, 8.0, objective=obj)]
    rates = ga.win_rates(ga.winners(_frame(rows)), dims=["objective"]).set_index("level")
    assert rates.loc["sum", "mixes"] == 2
    assert rates.loc["sum", "share_greedy"] == pytest.approx(0.5)
    assert rates.loc["worst", "share_greedy"] == pytest.approx(1.0)
    shares = rates.filter(like="share_").sum(axis=1)
    assert np.allclose(shares, 1.0)


# ---------- end to end ----------

def test_command_writes_every_table(tmp_path, capsys):
    points = [
        SweepPoint(n=n, seed=s, contention=c, qos=None, mix="random")
        for n in (2, 3) for s in range(2) for c in ("high", "low")
    ]
    csv = write_csv(run_full(points), tmp_path / "results.csv")
    assert ga.main([str(csv), "--out-dir", str(tmp_path / "out")]) == 0
    for name in ("correlations", "groups", "winners", "win_rates"):
        assert (tmp_path / "out" / f"exp6_{name}.csv").stat().st_size > 0
    table = pd.read_csv(tmp_path / "out" / "exp6_winners.csv")
    assert len(table) == len(points)
    assert set(table["winner"]) <= {"greedy", "equal_split", "tie", "none"}
    assert "Win rates" in capsys.readouterr().out
