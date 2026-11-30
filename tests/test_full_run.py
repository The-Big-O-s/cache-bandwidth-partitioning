import json

import pandas as pd

from cbp.experiments.full_run import FULL_SWEEP, QUICK_SWEEP, config_record, main, run_full
from cbp.experiments.runner import run_mix
from cbp.experiments.sweeps import SweepPoint, mix_id, sweep_points, to_mix_spec


def _tiny_points():
    return [
        SweepPoint(n=2, seed=0, contention="high", qos=None, mix="random"),
        SweepPoint(n=3, seed=1, contention="medium", qos=0.3, mix="cache_sensitive"),
    ]


def _without_time(rows):
    return [{k: v for k, v in r.items() if k != "seconds"} for r in rows]


def test_rows_use_the_runner_column_names():
    rows = run_full(_tiny_points(), progress=False)
    assert all("algorithm" in r for r in rows)
    assert all("method" not in r for r in rows)


def test_skipped_rows_are_kept():
    points = _tiny_points()
    expected = sum(len(run_mix(to_mix_spec(p))) for p in points)
    assert len(run_full(points, progress=False)) == expected


def test_every_point_appears_in_the_output():
    points = _tiny_points()
    rows = run_full(points, progress=False)
    assert {r["mix_id"] for r in rows} == {mix_id(p) for p in points}


def test_run_full_is_deterministic_apart_from_time():
    a = _without_time(run_full(_tiny_points(), progress=False))
    b = _without_time(run_full(_tiny_points(), progress=False))
    assert a == b


def test_full_sweep_has_no_duplicate_mix_ids():
    ids = [mix_id(p) for p in sweep_points(**FULL_SWEEP)]
    assert len(ids) == len(set(ids))


def test_config_record_describes_the_points():
    points = list(sweep_points(**QUICK_SWEEP))
    cfg = config_record(points, "quick")
    assert cfg["points"] == len(points)
    assert cfg["n_values"] == [2]


def test_config_record_takes_levels_from_the_points():
    points = [SweepPoint(n=2, seed=0, contention="low", qos=0.3, mix="random", objective="worst")]
    cfg = config_record(points, "custom")
    assert cfg["contention"] == ["low"]
    assert cfg["qos_levels"] == [0.3]
    assert cfg["mixes"] == ["random"]
    assert cfg["objectives"] == ["worst"]


def test_main_writes_csv_and_config(tmp_path):
    out = tmp_path / "results.csv"
    assert main(["--out", str(out), "--quick", "--quiet"]) == 0

    df = pd.read_csv(out)
    assert "algorithm" in df.columns and "method" not in df.columns
    assert "status" in df.columns

    cfg = json.loads(out.with_suffix(".config.json").read_text(encoding="utf-8"))
    assert cfg["sweep"] == "quick"
    assert cfg["points"] == len(list(sweep_points(**QUICK_SWEEP)))