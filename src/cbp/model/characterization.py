"""MOD-4: characterization metrics.

Three numbers that describe how a workload behaves, computed from its miss
curve and stored in a small immutable record next to the workload's identity
(name and kind). This module only READS a Workload: it does not change
workload.py, PROFILES or perf(), which stay frozen for MOD-5.

Metrics (all evaluated up to a reference cache size c_ref):

* cache_sensitivity: how much of the miss rate the cache can remove,
      miss(0) - miss(c_ref) = 1 - miss(c_ref)            (0 = useless, 1 = all)
* memory_intensity: memory accesses per thousand instructions (the workload's
      own mem_intensity). A high value means more pressure on memory.
* nonlinearity: how far the miss curve is from a straight line between its two
      ends, as the mean absolute gap in miss-rate units (0 = a straight line;
      always <= 0.5 for a curve that only goes down). A cliff or a sharp early
      drop scores high; a gentle slope scores low.
"""
from __future__ import annotations

import numbers
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields

import numpy as np

from cbp.model.workload import Workload

__all__ = [
    "DEFAULT_C_REF",
    "Characterization",
    "CSV_FIELDS",
    "characterize",
    "characterize_mix",
]

# Same cache scale the profile ranges in workload.py were designed for.
DEFAULT_C_REF = 64


# Checks that c_ref is a whole number >= 1 and returns it as a Python int.
def _check_c_ref(c_ref) -> int:
    if isinstance(c_ref, bool) or not isinstance(c_ref, numbers.Real) or float(c_ref) != int(c_ref):
        raise ValueError(f"c_ref must be an integer, got {c_ref!r}")
    c_ref = int(c_ref)
    if c_ref < 1:
        raise ValueError(f"c_ref must be >= 1, got {c_ref}")
    return c_ref


# The three metrics of one workload, plus who it belongs to.
@dataclass(frozen=True)
class Characterization:
    name: str                # workload name, e.g. "app0-cliff"
    kind: str                # workload profile: cliff, diminishing, gradual, streaming
    c_ref: int               # cache size the metrics were computed with
    cache_sensitivity: float
    memory_intensity: float
    nonlinearity: float

    # A plain dict, ready to be written as a CSV row (keys are CSV_FIELDS).
    def as_dict(self) -> dict:
        return asdict(self)


# Column names, in order, for CSV files.
CSV_FIELDS: tuple[str, ...] = tuple(f.name for f in fields(Characterization))


# Computes the three metrics of one workload.
def characterize(w: Workload, c_ref: int = DEFAULT_C_REF) -> Characterization:
    c_ref = _check_c_ref(c_ref)
    curve = w.miss_curve(c_ref)  # miss rate with 0, 1, ..., c_ref cache units

    sensitivity = float(curve[0] - curve[-1])

    # Straight line from the first to the last point of the curve.
    line = np.linspace(curve[0], curve[-1], c_ref + 1)
    nonlinearity = float(np.mean(np.abs(curve - line)))

    return Characterization(
        name=w.name,
        kind=w.kind,
        c_ref=c_ref,
        cache_sensitivity=sensitivity,
        memory_intensity=float(w.mem_intensity),
        nonlinearity=nonlinearity,
    )


# Computes the metrics of every workload in a mix, keeping the same order.
def characterize_mix(
    workloads: Iterable[Workload], c_ref: int = DEFAULT_C_REF
) -> tuple[Characterization, ...]:
    return tuple(characterize(w, c_ref) for w in workloads)