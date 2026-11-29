import numpy as np
import pandas as pd
import pytest

from cbp.experiments.metrics import (
    OUTCOMES,
    SUMMARY_COLUMNS,
    add_gap,
    load_results,
    main,
    summarize,
)
from cbp.experiments.runner import MixSpec, run_experiments, write_csv


def _row(mix, algorithm, score, feasible=True, status="ok"):
    return {"mix_id": mix, "algorithm": algorithm, "status": status,
            "score": score, "feasible": feasible}


def _df(*rows):
    return pd.DataFrame(list(rows))


def _by_method(df, column):
    return df.set_index("algorithm")[column]


# ---------- gap ----------

def test_gap_is_relative_distance_to_the_optimum():
    out = add_gap(_df(_row("m", "dp", 10.0), _row("m", "greedy", 8.0), _row("m", "equal_split", 5.0)))
    gap = _by_method(out, "gap")
    assert gap["dp"] == pytest.approx(0.0)
    assert gap["greedy"] == pytest.approx(0.2)
    assert gap["equal_split"] == pytest.approx(0.5)
    assert (out["outcome"] == "ok").all()


def test_gap_is_per_mix():
    out = add_gap(_df(_row("a", "dp", 10.0), _row("a", "greedy", 9.0),
                      _row("b", "dp", 4.0), _row("b", "greedy", 3.0)))
    assert out["gap"].tolist() == pytest.approx([0.0, 0.1, 0.0, 0.25])


def test_falls_back_to_exact_when_dp_did_not_run():
    out = add_gap(_df(_row("m", "exact", 10.0), _row("m", "greedy", 9.0)))
    assert _by_method(out, "reference").eq("exact").all()
    assert _by_method(out, "gap")["greedy"] == pytest.approx(0.1)


def test_dp_is_preferred_over_exact():
    out = add_gap(_df(_row("m", "exact", 10.0), _row("m", "dp", 10.0), _row("m", "greedy", 9.0)))
    assert out["reference"].eq("dp").all()


def test_skipped_reference_falls_back():
    out = add_gap(_df(_row("m", "exact", np.nan, np.nan, "skipped"),
                      _row("m", "dp", 10.0), _row("m", "greedy", 5.0)))
    assert _by_method(out, "outcome")["exact"] == "skipped"
    assert _by_method(out, "gap")["greedy"] == pytest.approx(0.5)


# ---------- QoS outcomes ----------

def test_method_that_breaks_qos_has_no_gap():
    out = add_gap(_df(_row("m", "dp", 10.0), _row("m", "greedy", 9.0, feasible=False)))
    assert _by_method(out, "outcome")["greedy"] == "qos_violated"
    assert np.isnan(_by_method(out, "gap")["greedy"])


def test_mix_without_feasible_allocation_is_qos_impossible():
    out = add_gap(_df(_row("m", "dp", 10.0, feasible=False), _row("m", "greedy", 9.0, feasible=False)))
    assert out["outcome"].eq("qos_impossible").all()
    assert out["gap"].isna().all()


def test_mix_without_reference_has_no_gap():
    out = add_gap(_df(_row("m", "greedy", 9.0), _row("m", "equal_split", 5.0)))
    assert out["outcome"].eq("no_reference").all()
    assert out["gap"].isna().all()


def test_violations_never_enter_the_average():
    df = _df(
        _row("a", "dp", 10.0), _row("a", "greedy", 9.0),
        _row("b", "dp", 10.0), _row("b", "greedy", 1.0, feasible=False),
        _row("c", "dp", 10.0, feasible=False), _row("c", "greedy", 1.0, feasible=False),
    )
    s = summarize(df).set_index("algorithm")
    assert s.loc["greedy", "ok"] == 1
    assert s.loc["greedy", "qos_violated"] == 1
    assert s.loc["greedy", "qos_impossible"] == 1
    assert s.loc["greedy", "gap_mean"] == pytest.approx(0.1)
    assert s.loc["greedy", "gap_max"] == pytest.approx(0.1)


def test_summary_counts_add_up_to_the_mixes():
    df = _df(
        _row("a", "dp", 10.0), _row("a", "exact", np.nan, np.nan, "skipped"),
        _row("b", "dp", 10.0), _row("b", "exact", 10.0),
    )
    s = summarize(df)
    assert list(s.columns) == list(SUMMARY_COLUMNS)
    assert (s[list(OUTCOMES)].sum(axis=1) == s["mixes"]).all()
    assert s.set_index("algorithm").loc["exact", "skipped"] == 1


def test_bad_feasible_value_is_rejected():
    with pytest.raises(ValueError, match="feasible"):
        add_gap(_df(_row("m", "dp", 10.0, feasible="maybe")))


def test_missing_columns_give_a_clear_error():
    with pytest.raises(ValueError, match="Missing columns"):
        add_gap(pd.DataFrame({"mix_id": ["m"]}))


# ---------- end to end with the runner's CSV ----------

def _results_csv(tmp_path, **spec):
    mixes = [MixSpec(seed=s, n=3, C=6, B=5, **spec) for s in range(4)]
    return write_csv(run_experiments(mixes), tmp_path / "results.csv")


def test_reads_the_runner_csv_and_optima_agree(tmp_path):
    out = add_gap(load_results(_results_csv(tmp_path)))
    by = out.set_index(["mix_id", "algorithm"])
    for mix in out["mix_id"].unique():
        # DP and brute force are both exact: same optimum.
        assert by.loc[(mix, "exact"), "gap"] == pytest.approx(0.0, abs=1e-9)
    assert (out.loc[out["outcome"] == "ok", "gap"] >= -1e-9).all()


def test_skipped_rows_are_not_read_as_feasible(tmp_path):
    mixes = [MixSpec(seed=0, n=3, C=6, B=5)]
    path = write_csv(run_experiments(mixes, exact_limit=0), tmp_path / "results.csv")
    out = add_gap(load_results(path))
    exact = out[out["algorithm"] == "exact"].iloc[0]
    assert exact["outcome"] == "skipped"
    assert pd.isna(exact["feasible"])


def test_strict_qos_is_counted_as_impossible(tmp_path):
    out = add_gap(load_results(_results_csv(tmp_path, qos=1.0)))
    assert out["outcome"].eq("qos_impossible").all()


def test_main_writes_both_csvs(tmp_path, capsys):
    results = _results_csv(tmp_path, qos=0.3)
    assert main([str(results), "--out", str(tmp_path / "m.csv"),
                 "--summary", str(tmp_path / "out" / "s.csv")]) == 0
    rows = pd.read_csv(tmp_path / "m.csv")
    summary = pd.read_csv(tmp_path / "out" / "s.csv")
    assert {"gap", "outcome", "optimum", "reference"} <= set(rows.columns)
    assert set(summary["algorithm"]) == {"equal_split", "greedy", "dp", "exact"}
    assert "gap_mean" in capsys.readouterr().out
