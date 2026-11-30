import pandas as pd

from cbp.experiments.charts import COLS
from cbp.experiments.full_run import FULL_SWEEP, run_full
from cbp.experiments.sweeps import SweepPoint, mix_id, sweep_points


def _tiny_points():
    return [
        SweepPoint(n=2, seed=0, contention="high", qos=None, mix="random"),
        SweepPoint(n=3, seed=1, contention="medium", qos=0.3, mix="cache_sensitive"),
    ]


def test_full_sweep_has_no_duplicate_mix_ids():
    ids = [mix_id(p) for p in sweep_points(**FULL_SWEEP)]
    assert len(ids) == len(set(ids))


def test_run_full_output_has_every_column_charts_expects():
    df = run_full(_tiny_points())
    for col in COLS.values():
        assert col in df.columns


def test_every_point_appears_in_the_output():
    points = _tiny_points()
    df = run_full(points)
    assert set(df["mix_id"]) == {mix_id(p) for p in points}


def test_run_full_is_deterministic_apart_from_time():
    a = run_full(_tiny_points()).drop(columns="seconds")
    b = run_full(_tiny_points()).drop(columns="seconds")
    pd.testing.assert_frame_equal(a, b)