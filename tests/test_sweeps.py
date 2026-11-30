import pytest
from cbp.experiments.sweeps import (
    CONTENTION, MIXES, QOS_LEVELS, SweepPoint, build_problem, mix_counts, sweep_points,
)

@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("mix", [m for m in MIXES if m != "random"])
def test_named_mixes_have_exactly_n_apps(n, mix):
    assert sum(mix_counts(mix, n).values()) == n

def test_random_mix_has_no_fixed_counts():
    assert mix_counts("random", 4) is None

def test_unknown_mix_is_rejected():
    with pytest.raises(ValueError):
        mix_counts("nope", 3)

@pytest.mark.parametrize("contention", list(CONTENTION))
@pytest.mark.parametrize("mix", MIXES)
def test_every_point_builds_a_valid_problem(contention, mix):
    p = build_problem(SweepPoint(n=3, seed=1, contention=contention, qos=0.5, mix=mix))
    assert p.n == 3
    assert p.C == p.B == CONTENTION[contention] * 3

def test_higher_contention_means_fewer_units_per_app():
    per_app = {k: CONTENTION[k] for k in ("high", "medium", "low")}
    assert per_app["high"] < per_app["medium"] < per_app["low"]

def test_cache_sensitive_mix_uses_cliff_and_streaming():
    p = build_problem(SweepPoint(n=4, seed=0, contention="medium", qos=None, mix="cache_sensitive"))
    kinds = sorted(w.kind for w in p.workloads)
    assert kinds == ["cliff", "cliff", "streaming", "streaming"]

def test_build_problem_is_deterministic():
    point = SweepPoint(n=3, seed=5, contention="low", qos=0.3, mix="random")
    a, b = build_problem(point), build_problem(point)
    assert a.workloads == b.workloads

def test_sweep_size_is_the_product_of_the_levels():
    points = list(sweep_points(
        n_values=(2, 3), seeds=range(2), contentions=("high",),
        qos_levels=QOS_LEVELS, mixes=MIXES, objectives=("sum",),
    ))
    assert len(points) == 2 * 2 * 1 * len(QOS_LEVELS) * len(MIXES) * 1
    assert len(set(points)) == len(points)  # no duplicates