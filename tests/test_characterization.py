"""Tests for MOD-4: characterization metrics."""
import dataclasses

import numpy as np
import pytest

from cbp.model.characterization import (
    CSV_FIELDS,
    DEFAULT_C_REF,
    Characterization,
    characterize,
    characterize_mix,
)
from cbp.model.workload import KINDS, Workload, make_mix, make_workload

SEEDS = range(20)
TOL = 1e-12


def _w(kind, seed=0):
    return make_workload(kind, np.random.default_rng(seed))


# ---------- the record ----------

def test_record_keeps_identity_and_memory_intensity():
    w = _w("streaming", 3)
    r = characterize(w)
    assert isinstance(r, Characterization)
    assert (r.name, r.kind) == (w.name, w.kind)
    assert r.memory_intensity == w.mem_intensity
    assert r.c_ref == DEFAULT_C_REF == 64


def test_record_is_frozen():
    r = characterize(_w("cliff"))
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.nonlinearity = 0.0


def test_as_dict_matches_csv_fields():
    r = characterize(_w("gradual"))
    d = r.as_dict()
    assert tuple(d) == CSV_FIELDS
    assert set(CSV_FIELDS) == {
        "name", "kind", "c_ref", "cache_sensitivity", "memory_intensity", "nonlinearity",
    }
    assert d["cache_sensitivity"] == r.cache_sensitivity


# ---------- metric values ----------

@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("c_ref", [1, 8, 64])
def test_metrics_are_in_range(kind, seed, c_ref):
    r = characterize(_w(kind, seed), c_ref)
    assert 0.0 <= r.cache_sensitivity < 1.0
    assert 0.0 <= r.nonlinearity <= 0.5 + TOL
    assert r.memory_intensity > 0


@pytest.mark.parametrize("kind", KINDS)
def test_sensitivity_is_the_miss_rate_drop(kind):
    w = _w(kind, 2)
    for c_ref in (1, 8, 64):
        assert characterize(w, c_ref).cache_sensitivity == pytest.approx(1.0 - w.miss_rate(c_ref))


def test_nonlinearity_is_zero_with_only_two_points():
    # c_ref=1 gives a curve with 2 points, which is always a straight line.
    assert characterize(_w("cliff"), 1).nonlinearity == pytest.approx(0.0)


def test_nearly_flat_curve_scores_low():
    w = Workload(name="flat", kind="gradual", floor=0.5, steepness=0.001,
                 midpoint=1000.0, mem_intensity=10.0, base_cpi=1.0)
    r = characterize(w)
    assert r.cache_sensitivity < 0.05
    assert r.nonlinearity < 0.01


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("seed", range(5))
def test_sensitivity_never_decreases_with_more_cache(kind, seed):
    w = _w(kind, seed)
    values = [characterize(w, c).cache_sensitivity for c in (1, 4, 16, 64, 128)]
    assert all(b >= a - TOL for a, b in zip(values, values[1:]))


@pytest.mark.parametrize("seed", SEEDS)
def test_profiles_are_told_apart(seed):
    cliff, gradual, streaming = (characterize(_w(k, seed)) for k in ("cliff", "gradual", "streaming"))
    # Streaming barely benefits from cache and its curve is nearly flat.
    assert streaming.cache_sensitivity < cliff.cache_sensitivity
    assert streaming.nonlinearity < gradual.nonlinearity < cliff.nonlinearity
    # Streaming is the one that hits memory the hardest.
    assert streaming.memory_intensity > gradual.memory_intensity


# ---------- c_ref validation ----------

@pytest.mark.parametrize("bad", [0, -1, 2.5, True, "8"])
def test_c_ref_must_be_a_positive_integer(bad):
    with pytest.raises(ValueError):
        characterize(_w("cliff"), bad)


def test_c_ref_accepts_whole_floats_and_numpy_ints():
    for ok in (64.0, np.int64(64)):
        r = characterize(_w("cliff"), ok)
        assert r.c_ref == 64 and type(r.c_ref) is int


# ---------- mixes ----------

def test_characterize_mix_keeps_order_and_is_reproducible():
    mix = make_mix(5, seed=11)
    rows = characterize_mix(mix)
    assert isinstance(rows, tuple) and len(rows) == 5
    assert [r.name for r in rows] == [w.name for w in mix]
    assert characterize_mix(make_mix(5, seed=11)) == rows
    assert characterize_mix(make_mix(5, seed=12)) != rows