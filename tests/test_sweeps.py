import pytest

from cbp.experiments.sweeps import (
    CONTENTION,
    MIX_GROUPS,
    MIXES,
    QOS_LEVELS,
    SweepPoint,
    build_problem,
    dominant_count,
    mix_id,
    mix_kinds,
    sweep_points,
    to_mix_spec,
)
from cbp.model.workload import KINDS


# ---------- mix composition ----------

def test_every_mix_group_uses_only_known_kinds():
    for dominant, minority in MIX_GROUPS.values():
        for kind in (*dominant, *minority):
            assert kind in KINDS


@pytest.mark.parametrize("n", range(1, 7))
@pytest.mark.parametrize("mix", list(MIX_GROUPS))
def test_named_mixes_have_exactly_n_apps(n, mix):
    assert len(mix_kinds(mix, n)) == n


@pytest.mark.parametrize("n", range(3, 9))
@pytest.mark.parametrize("mix", list(MIX_GROUPS))
def test_dominant_group_is_a_strict_majority_for_n_at_least_3(n, mix):
    dominant, _ = MIX_GROUPS[mix]
    kinds = mix_kinds(mix, n)
    in_dominant = sum(k in dominant for k in kinds)
    assert in_dominant > n - in_dominant


@pytest.mark.parametrize("n", range(2, 9))
@pytest.mark.parametrize("mix", list(MIX_GROUPS))
def test_both_groups_are_present(n, mix):
    dominant, minority = MIX_GROUPS[mix]
    kinds = mix_kinds(mix, n)
    assert any(k in dominant for k in kinds)
    assert any(k in minority for k in kinds)


def test_cache_sensitive_mix_has_cliff_and_diminishing_and_a_streaming_minority():
    kinds = mix_kinds("cache_sensitive", 4)
    assert "cliff" in kinds
    assert "diminishing" in kinds
    assert kinds.count("streaming") == 1


def test_streaming_heavy_mix_is_dominated_by_streaming_and_gradual():
    kinds = mix_kinds("streaming_heavy", 4)
    assert sum(k in ("streaming", "gradual") for k in kinds) == 3


def test_odd_n_breaks_the_tie_toward_the_dominant_group():
    assert dominant_count(3) == 2
    assert dominant_count(5) == 4


def test_even_n_is_not_split_evenly_by_default():
    assert dominant_count(4) == 3


def test_random_mix_has_no_fixed_kinds():
    assert mix_kinds("random", 4) is None


def test_unknown_mix_is_rejected():
    with pytest.raises(ValueError):
        mix_kinds("nope", 3)


# ---------- SweepPoint validation ----------

@pytest.mark.parametrize(
    "kwargs",
    [
        {"contention": "High"},
        {"mix": "nope"},
        {"objective": "best"},
        {"qos": 1.5},
        {"qos": -0.1},
        {"n": 0},
        {"seed": -1},
        {"seed": True},
    ],
)
def test_invalid_sweep_point_fails_on_creation(kwargs):
    base = dict(n=3, seed=0, contention="medium", qos=None, mix="random", objective="sum")
    base.update(kwargs)
    with pytest.raises(ValueError):
        SweepPoint(**base)


def test_numpy_integers_are_accepted():
    np = pytest.importorskip("numpy")
    point = SweepPoint(n=np.int64(3), seed=np.int32(2), contention="low", qos=None, mix="random")
    assert point.n == 3 and isinstance(point.n, int)
    assert point.seed == 2 and isinstance(point.seed, int)


# ---------- problems and budgets ----------

@pytest.mark.parametrize("contention", list(CONTENTION))
@pytest.mark.parametrize("mix", MIXES)
def test_every_point_builds_a_valid_problem(contention, mix):
    p = build_problem(SweepPoint(n=3, seed=1, contention=contention, qos=0.5, mix=mix))
    assert p.n == 3
    assert p.C == p.B == CONTENTION[contention] * 3


def test_build_problem_uses_the_mix_kinds():
    point = SweepPoint(n=4, seed=0, contention="medium", qos=None, mix="streaming_heavy")
    kinds = [w.kind for w in build_problem(point).workloads]
    assert kinds == mix_kinds("streaming_heavy", 4)


def test_build_problem_is_deterministic():
    point = SweepPoint(n=3, seed=5, contention="low", qos=0.3, mix="random")
    assert build_problem(point).workloads == build_problem(point).workloads


def test_higher_contention_means_fewer_units_per_app():
    assert CONTENTION["high"] < CONTENTION["medium"] < CONTENTION["low"]


# ---------- sweep enumeration ----------

def test_sweep_size_is_the_product_of_the_levels():
    points = list(sweep_points(
        n_values=(2, 3), seeds=range(2), contentions=("high",),
        qos_levels=QOS_LEVELS, mixes=MIXES, objectives=("sum",),
    ))
    assert len(points) == 2 * 2 * 1 * len(QOS_LEVELS) * len(MIXES) * 1
    assert len(set(points)) == len(points)


def test_generator_seeds_are_not_exhausted_between_n_values():
    seeds = (s for s in range(2))
    points = list(sweep_points(n_values=(2, 3), seeds=seeds, contentions=("high",),
                               qos_levels=(None,), mixes=("random",), objectives=("sum",)))
    assert len(points) == 2 * 2


# ---------- mix ids and MixSpec ----------

def test_mix_id_encodes_the_point():
    point = SweepPoint(n=3, seed=7, contention="low", qos=0.3, mix="cache_sensitive", objective="worst")
    identifier = mix_id(point)
    for part in ("low", "cache_sensitive", "0.3", "worst", "n3", "s7"):
        assert part in identifier


def test_mix_ids_are_unique_across_a_sweep():
    points = list(sweep_points(n_values=(2, 3), seeds=range(2)))
    ids = [mix_id(p) for p in points]
    assert len(set(ids)) == len(ids)


def test_mix_id_does_not_round_close_qos_values_together():
    a = SweepPoint(n=3, seed=0, contention="low", qos=0.333, mix="random")
    b = SweepPoint(n=3, seed=0, contention="low", qos=0.334, mix="random")
    assert mix_id(a) != mix_id(b)


def test_to_mix_spec_reproduces_the_problem_exactly():
    point = SweepPoint(n=3, seed=2, contention="medium", qos=0.5, mix="cache_sensitive")
    spec = to_mix_spec(point)
    assert spec.mix_id == mix_id(point)
    assert spec.problem() == build_problem(point)