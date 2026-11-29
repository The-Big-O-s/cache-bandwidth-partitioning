import sys
import pytest
from cbp.algorithms import registry
from cbp.algorithms.equal_split import equal_split
from cbp.model.problem import Problem
from cbp.model.workload import make_mix

def _problem(n=3, seed=2, C=6, B=6, **kwargs):
    return Problem(make_mix(n, seed=seed), C=C, B=B, **kwargs)

def _block_optional_modules(monkeypatch):
    """Pretend brute force, greedy and dp are not merged yet."""
    for _, module, _ in registry._OPTIONAL:
        monkeypatch.setitem(sys.modules, module, None)  # makes the import fail
# ---------- available_algorithms ----------
def test_equal_split_is_always_available(monkeypatch):
    _block_optional_modules(monkeypatch)
    assert registry.available_algorithms() == {"equal split": equal_split}

def test_optional_algorithm_is_discovered_when_it_exists(monkeypatch):
    import types

    _block_optional_modules(monkeypatch)
    fake = types.ModuleType("cbp.algorithms.exact")
    fake.brute_force = equal_split
    monkeypatch.setitem(sys.modules, "cbp.algorithms.exact", fake)
    assert set(registry.available_algorithms()) == {"equal split", "brute force"}
# ---------- brute force budget ----------
def test_brute_force_evaluations_formula():
    # compositions of 6 into 3 parts >= 1: C(5, 2) = 10 for each resource
    assert registry.brute_force_evaluations(_problem()) == 10 * 10

def test_brute_force_is_skipped_when_too_big():
    def must_not_run(problem):
        raise AssertionError("brute force should have been skipped")

    big = _problem(n=5, C=32, B=32)
    assert registry.brute_force_evaluations(big) > registry.BRUTE_FORCE_MAX_EVALUATIONS
    results, skipped = registry.run_all(
        big, {"equal split": equal_split, "brute force": must_not_run}
    )
    assert skipped == ["brute force"]
    assert list(results) == ["equal split"]

def test_brute_force_runs_when_small():
    results, skipped = registry.run_all(
        _problem(), {"equal split": equal_split, "brute force": equal_split}
    )
    assert skipped == []
    assert list(results) == ["equal split", "brute force"]
# ---------- run_all ----------
def test_run_all_respects_the_chosen_names():
    algos = {"equal split": equal_split, "other": equal_split}
    results, _ = registry.run_all(_problem(), algos, names=["other"])
    assert list(results) == ["other"]

def test_run_all_returns_results_for_the_problem():
    p = _problem()
    results, _ = registry.run_all(p, {"equal split": equal_split})
    assert results["equal split"].allocation == equal_split(p).allocation
# ---------- summary_frame / allocation_frame ----------
def test_summary_gap_is_relative_to_the_best_feasible_score():
    p = _problem()
    even = p.result([2, 2, 2], [2, 2, 2], evaluated=1, seconds=0.0)
    skewed = p.result([4, 1, 1], [4, 1, 1], evaluated=1, seconds=0.0)
    df = registry.summary_frame({"even": even, "skewed": skewed}).set_index("algorithm")
    best = max(even.score, skewed.score)
    assert df.loc["even", "gap"] == pytest.approx((best - even.score) / best)
    assert df.loc["skewed", "gap"] == pytest.approx((best - skewed.score) / best)
    assert df["gap"].min() == pytest.approx(0.0)

def test_summary_gap_is_nan_for_methods_that_break_qos():
    p = _problem(qos=1.0)  # nobody reaches maximum performance
    r = p.result([2, 2, 2], [2, 2, 2], evaluated=1, seconds=0.0)
    df = registry.summary_frame({"even": r})
    assert bool(df.loc[0, "feasible"]) is False
    assert df["gap"].isna().all()

def test_allocation_frame_has_one_row_per_algorithm_and_app():
    p = _problem()
    results, _ = registry.run_all(p, {"equal split": equal_split, "again": equal_split})
    df = registry.allocation_frame(p, results)
    assert len(df) == 2 * p.n
    assert list(df.columns) == ["algorithm", "app", "cache", "bandwidth", "perf"]
    assert df.groupby("algorithm")["cache"].sum().eq(p.C).all()
