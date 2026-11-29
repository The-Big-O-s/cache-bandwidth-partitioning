from __future__ import annotations

import numbers
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields

import numpy as np

from cbp.model.workload import Workload

__all__ = [
    "Characterization",
    "CSV_FIELDS",
    "METRICS",
    "characterize",
    "characterize_mix",
    "mix_features",
]


# Checks that c_ref is a whole number >= 1 and returns it as a Python int.
def _check_c_ref(c_ref) -> int:
    if isinstance(c_ref, bool) or not isinstance(c_ref, numbers.Real) or float(c_ref) != int(c_ref):
        raise ValueError(f"c_ref must be an integer, got {c_ref!r}")
    c_ref = int(c_ref)
    if c_ref < 1:
        raise ValueError(f"c_ref must be >= 1, got {c_ref}")
    return c_ref


@dataclass(frozen=True)
class Characterization:
    name: str                # workload name, e.g. "app0-cliff"
    kind: str                # workload profile: cliff, diminishing, gradual, streaming
    c_ref: int               # cache size the metrics were computed with (use problem.C)
    cache_sensitivity: float # miss-rate drop from 0 to c_ref cache units
    memory_intensity: float  # memory accesses per thousand instructions
    nonlinearity: float      # mean distance between the curve and its chord
    nonconvexity: float      # how much the gain of one more unit ever grows (cliffs)

    # A plain dict, ready to be written as a CSV row (keys are CSV_FIELDS).
    def as_dict(self) -> dict:
        return asdict(self)


# Column names, in order, for CSV files.
CSV_FIELDS: tuple[str, ...] = tuple(f.name for f in fields(Characterization))

# The numeric metrics (what mix_features summarizes and the charts plot).
METRICS: tuple[str, ...] = (
    "cache_sensitivity",
    "memory_intensity",
    "nonlinearity",
    "nonconvexity",
)


# Computes the metrics of one workload. c_ref should be the problem's cache
# budget C: the curve beyond C is never reachable by any allocation.
def characterize(w: Workload, c_ref: int) -> Characterization:
    c_ref = _check_c_ref(c_ref)
    curve = w.miss_curve(c_ref)  # miss rate with 0, 1, ..., c_ref cache units

    sensitivity = float(curve[0] - curve[-1])

    # Straight line from the first to the last point of the curve.
    line = np.linspace(curve[0], curve[-1], c_ref + 1)
    nonlinearity = float(np.mean(np.abs(curve - line)))

    # gain[c] = miss-rate drop from giving the (c+1)-th unit. With diminishing
    # returns it only shrinks (0 here); a cliff makes it grow before the drop,
    # which is exactly where one-unit-at-a-time greedy choices go wrong.
    gain = -np.diff(curve)
    nonconvexity = float(np.clip(np.diff(gain), 0.0, None).sum())

    return Characterization(
        name=w.name,
        kind=w.kind,
        c_ref=c_ref,
        cache_sensitivity=sensitivity,
        memory_intensity=float(w.mem_intensity),
        nonlinearity=nonlinearity,
        nonconvexity=nonconvexity,
    )


# Computes the metrics of every workload in a mix, keeping the same order.
def characterize_mix(workloads: Iterable[Workload], c_ref: int) -> tuple[Characterization, ...]:
    return tuple(characterize(w, c_ref) for w in workloads)


# One value per metric for a whole mix, to store in the experiment CSV row
# (one row per mix and method). how="mean" averages the apps; how="max" keeps
# the most extreme app (e.g. a single cliff app can be enough to fool greedy).
def mix_features(workloads: Iterable[Workload], c_ref: int, how: str = "mean") -> dict[str, float]:
    if how not in ("mean", "max"):
        raise ValueError(f"how must be 'mean' or 'max', got {how!r}")
    rows = characterize_mix(workloads, c_ref)
    if not rows:
        raise ValueError("need at least one workload")
    reduce = np.mean if how == "mean" else np.max
    return {m: float(reduce([getattr(r, m) for r in rows])) for m in METRICS}
