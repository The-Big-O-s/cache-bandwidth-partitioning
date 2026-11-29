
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


DEFAULT_C_REF = 64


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