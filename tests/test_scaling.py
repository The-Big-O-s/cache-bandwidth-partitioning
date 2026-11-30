"""Tests for EXP-3: runtime scaling experiment."""
import csv
from math import comb

import numpy as np
import pandas as pd
import pytest

from cbp.experiments import scaling
from cbp.experiments.runner import ALGORITHMS

FAST = {name: ALGORITHMS[name] for name in ("equal_split", "greedy", "dp")}


def _row(sweep, n, C, B, algorithm, seconds, status="ok", evaluated=None, seed=0, limit=5.0):
    return {
        "sweep": sweep, "n": n, "C": C, "B": B, "seed": seed, "algorithm": algorithm,
        "status": status, "seconds": seconds, "evaluated": evaluated, "score": 1.0, "time_limit": limit,
    }


def _synthetic():
    """greedy follows its theory exactly; exact times out at n=5."""
    rows = []
    for n in range(2, 7):
        rows.append(_row("n", n, 16, 16, "greedy", 1e-6 * scaling.theory_ops("greedy", n, 16, 16)))
    for n in range(2, 5):
        ops = scaling.theory_ops("exact", n, 16, 16)
        rows.append(_row("n", n, 16, 16, "exact", 1e-6 * ops, evaluated=comb(15, n - 1) ** 2))
    rows.append(_row("n", 5, 16, 16, "exact", None, status="timeout"))
    rows.append(_row("n", 6, 16, 16, "exact", None, status="skipped"))
    return pd.DataFrame(rows, columns=list(scaling.SCALING_COLUMNS))


# ---------- theory and sweeps ----------

def test_theory_ops_known_values():
    assert scaling.theory_ops("equal_split", 4, 16, 8) == 4
    assert scaling.theory_ops("greedy", 4, 16, 8) == 4 * (4 * 16 + 1)
    assert scaling.theory_ops("dp", 2, 4, 3) == 63
    assert scaling.theory_ops("exact", 3, 6, 5) == 3 * comb(5, 2) * comb(4, 2) == 180
    with pytest.raises(ValueError):
        scaling.theory_ops("nope", 2, 4, 4)


def test_dp_transitions_formula():
    # 10270 is the `evaluated` value dp reports for n=4, C=16, B=8 in the runner CSV.
    assert scaling.dp_transitions(4, 16, 8) == 10270
    assert scaling.dp_transitions(3, 6, 5) == 402
    assert scaling.expected_evaluated("dp", 4, 16, 8) == 10270
    assert scaling.expected_evaluated("exact", 4, 16, 8) == 15925
    assert scaling.expected_evaluated("greedy", 4, 16, 8) is None


@pytest.mark.parametrize("n,C,B", [(2, 6, 5), (3, 6, 5), (4, 16, 8)])
def test_real_dp_and_exact_report_the_predicted_evaluations(n, C, B):
    from cbp.experiments.runner import MixSpec

    problem = MixSpec(seed=0, n=n, C=C, B=B).problem()
    assert ALGORITHMS["dp"](problem).evaluated == scaling.expected_evaluated("dp", n, C, B)
    if n <= 3:  # keep the brute force quick
        assert ALGORITHMS["exact"](problem).evaluated == scaling.expected_evaluated("exact", n, C, B)


def test_default_sweeps_are_valid_and_change_one_variable():
    index = {"n": 0, "C": 1, "B": 2}
    for sweep, points in scaling.default_sweeps().items():
        assert len(points) >= 4
        for n, C, B in points:
            assert 1 <= n <= min(C, B)
        for i in range(3):
            changes = len({p[i] for p in points}) > 1
            assert changes == (i == index[sweep])


# ---------- running ----------

def test_run_scaling_gives_a_row_per_point_seed_and_method():
    rows = scaling.run_scaling({"n": [(2, 6, 5), (3, 6, 5)]}, FAST, seeds=2, repeats=1)
    assert len(rows) == 2 * 2 * len(FAST)
    assert {r["status"] for r in rows} == {"ok"}
    assert all(r["seconds"] > 0 and r["evaluated"] >= 1 for r in rows)
    assert {r["sweep"] for r in rows} == {"n"}


def test_run_scaling_is_reproducible_in_everything_but_time():
    sweeps = {"C": [(3, 6, 5), (3, 8, 5)]}
    a = scaling.run_scaling(sweeps, FAST, seeds=2, repeats=1)
    b = scaling.run_scaling(sweeps, FAST, seeds=2, repeats=1)
    strip = lambda rows: [{k: v for k, v in r.items() if k != "seconds"} for r in rows]  # noqa: E731
    assert strip(a) == strip(b)


def test_run_scaling_rejects_bad_counts():
    with pytest.raises(ValueError):
        scaling.run_scaling({"n": [(2, 6, 5)]}, FAST, seeds=0)


def test_exact_runs_under_the_limit_and_counts_every_allocation():
    rows = scaling.run_scaling({"n": [(3, 6, 5)]}, {"exact": ALGORITHMS["exact"]},
                               seeds=1, repeats=1, time_limit=60)
    assert rows[0]["status"] == "ok"
    assert rows[0]["evaluated"] == comb(5, 2) * comb(4, 2) == 60


def test_exact_is_stopped_at_the_time_limit_and_later_points_are_skipped():
    rows = scaling.run_scaling({"C": [(4, 16, 8), (4, 24, 8)]}, {"exact": ALGORITHMS["exact"]},
                               seeds=1, repeats=1, time_limit=0.01)
    assert [r["status"] for r in rows] == ["timeout", "skipped"]
    assert rows[0]["time_limit"] == 0.01


# ---------- analysis ----------

def test_fit_table_matches_a_method_that_follows_its_theory():
    fit = scaling.fit_table(_synthetic()).set_index("algorithm")
    greedy = fit.loc["greedy"]
    assert greedy["points"] == 5
    assert greedy["slope_measured"] == pytest.approx(greedy["slope_theory"])
    assert greedy["ratio_spread"] == pytest.approx(1.0)
    assert greedy["timeouts"] == 0


def test_fit_table_reports_the_timeout_and_checks_the_evaluation_count():
    exact = scaling.fit_table(_synthetic()).set_index("algorithm").loc["exact"]
    assert exact["points"] == 3
    assert exact["timeouts"] == 1
    assert exact["first_timeout"] == 5
    assert bool(exact["evaluated_matches_theory"]) is True


def test_fit_table_flags_a_wrong_evaluation_count():
    df = _synthetic()
    df.loc[(df["algorithm"] == "exact") & (df["n"] == 3), "evaluated"] = 1
    exact = scaling.fit_table(df).set_index("algorithm").loc["exact"]
    assert bool(exact["evaluated_matches_theory"]) is False


def test_fit_table_checks_the_dp_transition_count():
    rows = [_row("n", n, 16, 16, "dp", 1e-3 * n, evaluated=scaling.dp_transitions(n, 16, 16)) for n in range(2, 6)]
    fit = scaling.fit_table(pd.DataFrame(rows, columns=list(scaling.SCALING_COLUMNS))).set_index("algorithm")
    assert bool(fit.loc["dp", "evaluated_matches_theory"]) is True
    rows[1]["evaluated"] += 1
    fit = scaling.fit_table(pd.DataFrame(rows, columns=list(scaling.SCALING_COLUMNS))).set_index("algorithm")
    assert bool(fit.loc["dp", "evaluated_matches_theory"]) is False


def test_median_times_ignores_timeouts_and_skipped_rows():
    points = scaling.median_times(_synthetic())
    assert sorted(points.loc[points["algorithm"] == "exact", "n"]) == [2, 3, 4]


# ---------- files and command line ----------

def test_csv_round_trip(tmp_path):
    rows = [_row("n", 2, 16, 16, "greedy", 0.001, evaluated=10)]
    path = scaling.write_csv(rows, tmp_path / "nested" / "scaling.csv")
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        read = list(reader)
        assert tuple(reader.fieldnames) == scaling.SCALING_COLUMNS
    assert read[0]["algorithm"] == "greedy"
    back = scaling.load_scaling(path)
    assert back.loc[0, "seconds"] == pytest.approx(0.001)


def test_load_scaling_reports_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"x": [1]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Missing columns"):
        scaling.load_scaling(path)


def test_build_figures_draws_one_png_per_sweep(tmp_path):
    paths = scaling.build_figures(_synthetic(), tmp_path / "figs")
    assert [p.name for p in paths] == ["scaling_n.png"]
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)


def test_command_line_can_analyse_an_existing_csv(tmp_path):
    csv_path = scaling.write_csv(_synthetic().to_dict("records"), tmp_path / "scaling.csv")
    fit_path = tmp_path / "fit.csv"
    figures = tmp_path / "figs"
    code = scaling.main(["--no-run", "--out", str(csv_path), "--fit", str(fit_path), "--figures", str(figures)])
    assert code == 0
    assert tuple(pd.read_csv(fit_path).columns) == scaling.FIT_COLUMNS
    assert (figures / "scaling_n.png").exists()