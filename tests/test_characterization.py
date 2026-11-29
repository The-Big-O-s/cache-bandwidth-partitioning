"""Tests for MOD-4: characterization metrics."""
import dataclasses

import numpy as np
import pytest

from cbp.model.characterization import (
    CSV_FIELDS,
    METRICS,
    characterize,
    characterize_mix,
    mix_features,
)
from cbp.model.workload import KINDS, Workload, make_mix, make_workload

C_REF = 16  # a typical problem C


def _w(kind, seed=0):
    return make_workload(kind, np.random.default_rng(seed))


# ---------- the record ----------

def test_record_keeps_identity_and_is_csv_ready():
    w = _w("streaming", 3)
    r = characterize(w, C_REF)

    assert (r.name, r.kind, r.c_ref) == (w.name, w.kind, C_REF)
    assert r.memory_intensity == w.mem_intensity
    assert tuple(r.as_dict()) == CSV_FIELDS
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.nonlinearity = 0.0


# ---------- metric values ----------

@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("seed", range(3))
def test_metrics_are_in_range(kind, seed):
    r = characterize(_w(kind, seed), C_REF)

    assert 0.0 <= r.cache_sensitivity < 1.0
    assert 0.0 <= r.nonlinearity <= 0.5
    assert r.nonconvexity >= 0.0
    assert r.memory_intensity > 0


@pytest.mark.parametrize("kind", KINDS)
def test_sensitivity_is_the_miss_rate_drop(kind):
    w = _w(kind, 2)

    assert characterize(w, C_REF).cache_sensitivity == pytest.approx(1.0 - w.miss_rate(C_REF))


def test_two_point_curve_is_a_straight_line():
    r = characterize(_w("cliff"), 1)

    assert r.nonlinearity == pytest.approx(0.0)
    assert r.nonconvexity == pytest.approx(0.0)


def test_nearly_flat_curve_scores_low():
    w = Workload(name="flat", kind="gradual", floor=0.5, steepness=0.001,
                 midpoint=1000.0, mem_intensity=10.0, base_cpi=1.0)
    r = characterize(w, 64)

    assert r.cache_sensitivity < 0.05
    assert r.nonlinearity < 0.01
    assert r.nonconvexity < 0.01


@pytest.mark.parametrize("seed", range(3))
def test_nonconvexity_tells_cliff_from_diminishing(seed):
    cliff, dim, gradual, streaming = (characterize(_w(k, seed), C_REF) for k in KINDS)

    # Diminishing returns: the gain of one more unit only shrinks.
    assert dim.nonconvexity == pytest.approx(0.0)
    # A cliff makes the gain grow before the drop, far more than the others.
    assert cliff.nonconvexity > max(gradual.nonconvexity, streaming.nonconvexity, dim.nonconvexity)
    assert streaming.memory_intensity > gradual.memory_intensity


# ---------- c_ref ----------

def test_c_ref_is_required():
    with pytest.raises(TypeError):
        characterize(_w("cliff"))


@pytest.mark.parametrize("bad", [0, -1, 2.5, True, "8"])
def test_c_ref_must_be_a_positive_integer(bad):
    with pytest.raises(ValueError):
        characterize(_w("cliff"), bad)


def test_c_ref_accepts_whole_floats_and_numpy_ints():
    for ok in (16.0, np.int64(16)):
        assert type(characterize(_w("cliff"), ok).c_ref) is int


# ---------- mixes ----------

def test_characterize_mix_keeps_order_and_is_reproducible():
    mix = make_mix(5, seed=11)
    rows = characterize_mix(mix, C_REF)

    assert [r.name for r in rows] == [w.name for w in mix]
    assert characterize_mix(make_mix(5, seed=11), C_REF) == rows


def test_mix_features_summarizes_every_metric():
    mix = make_mix(4, seed=1)
    rows = characterize_mix(mix, C_REF)

    mean, peak = mix_features(mix, C_REF), mix_features(mix, C_REF, how="max")

    assert tuple(mean) == METRICS
    for m in METRICS:
        values = [getattr(r, m) for r in rows]
        assert mean[m] == pytest.approx(np.mean(values))
        assert peak[m] == pytest.approx(max(values))


def test_mix_features_rejects_bad_input():
    with pytest.raises(ValueError):
        mix_features(make_mix(2, seed=0), C_REF, how="median")
    with pytest.raises(ValueError):
        mix_features([], C_REF)
