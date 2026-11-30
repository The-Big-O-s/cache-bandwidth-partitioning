"""EXP-4: sweep definitions shared by the experiments.

A sweep point is one configuration to run: how many apps, how scarce the
resources are (contention), the QoS requirement and the mix of program types.
This module only describes the points; running them is EXP-1's job.
"""
from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from cbp.model.problem import Problem
from cbp.model.workload import KINDS, make_mix

__all__ = [
    "CONTENTION",
    "QOS_LEVELS",
    "OBJECTIVES",
    "MIXES",
    "MIX_GROUPS",
    "SweepPoint",
    "dominant_count",
    "mix_kinds",
    "budgets",
    "build_problem",
    "mix_id",
    "to_mix_spec",
    "sweep_points",
]

# Units of cache and of bandwidth per app. Fewer units per app = more contention.
CONTENTION: dict[str, int] = {"high": 2, "medium": 4, "low": 8}

# Minimum normalized performance per app. None means no QoS requirement.
QOS_LEVELS: tuple[float | None, ...] = (None, 0.3, 0.5)

OBJECTIVES: tuple[str, ...] = ("sum", "worst")

# name -> (kinds of the dominant group, kinds of the minority group)
MIX_GROUPS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "cache_sensitive": (("cliff", "diminishing"), ("streaming",)),
    "streaming_heavy": (("streaming", "gradual"), ("cliff", "diminishing")),
}

# "random" lets make_mix pick each type at random; the others are fixed groups.
MIXES: tuple[str, ...] = ("random", *MIX_GROUPS)

# Share of apps that the dominant group gets in a named mix (rounded up).
DOMINANT_SHARE = 0.75


def _check_int(value, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


@dataclass(frozen=True)
class SweepPoint:
    n: int
    seed: int
    contention: str   # key of CONTENTION
    qos: float | None
    mix: str          # one of MIXES
    objective: str = "sum"

    def __post_init__(self) -> None:
        object.__setattr__(self, "n", _check_int(self.n, "n", 1))
        object.__setattr__(self, "seed", _check_int(self.seed, "seed", 0))
        if self.contention not in CONTENTION:
            raise ValueError(f"unknown contention {self.contention!r}; expected {tuple(CONTENTION)}")
        if self.mix not in MIXES:
            raise ValueError(f"unknown mix {self.mix!r}; expected {MIXES}")
        if self.objective not in OBJECTIVES:
            raise ValueError(f"unknown objective {self.objective!r}; expected {OBJECTIVES}")
        if self.qos is not None:
            qos = float(self.qos)
            if not 0.0 <= qos <= 1.0:
                raise ValueError(f"qos must be in [0, 1] or None, got {self.qos!r}")
            object.__setattr__(self, "qos", qos)


def dominant_count(n: int) -> int:
    """Apps given to the dominant group. Always a strict majority for n >= 3,
    and at least one app of each group for n >= 2."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if n == 1:
        return 1
    return min(n - 1, math.ceil(DOMINANT_SHARE * n))


def mix_kinds(mix: str, n: int) -> list[str] | None:
    """Program type of each app, in order; None for the random mix."""
    if mix == "random":
        return None
    if mix not in MIX_GROUPS:
        raise ValueError(f"unknown mix {mix!r}; expected one of {MIXES}")
    dominant, minority = MIX_GROUPS[mix]
    k = dominant_count(n)
    return (
        [dominant[i % len(dominant)] for i in range(k)]
        + [minority[i % len(minority)] for i in range(n - k)]
    )


def budgets(point: SweepPoint) -> tuple[int, int]:
    """(C, B) for a point. Shared by build_problem and to_mix_spec."""
    units = CONTENTION[point.contention] * point.n
    return units, units


def build_problem(point: SweepPoint) -> Problem:
    """Turn a sweep point into a Problem with C and B set by its contention level."""
    C, B = budgets(point)
    workloads = make_mix(point.n, seed=point.seed, kinds=mix_kinds(point.mix, point.n))
    return Problem(workloads, C=C, B=B, objective=point.objective, qos=point.qos)


def mix_id(point: SweepPoint) -> str:
    """Identifier that encodes the whole point, so every CSV row can be traced to it."""
    qos = "none" if point.qos is None else f"{point.qos:.2f}"
    return (
        f"{point.contention}-{point.mix}-qos{qos}-{point.objective}"
        f"-n{point.n}-s{point.seed}"
    )


def to_mix_spec(point: SweepPoint):
    """Convert a sweep point into the MixSpec that EXP-1's runner consumes."""
    # ADJUST: import path and field names must match MixSpec in the EXP-1 runner.
    from cbp.experiments.runner import MixSpec

    C, B = budgets(point)
    return MixSpec(
        mix_id=mix_id(point),
        n=point.n,
        seed=point.seed,
        kinds=mix_kinds(point.mix, point.n),
        C=C,
        B=B,
        objective=point.objective,
        qos=point.qos,
    )


def sweep_points(
    n_values: Iterable[int] = (2, 3, 4),
    seeds: Iterable[int] = range(10),
    contentions: Iterable[str] = tuple(CONTENTION),
    qos_levels: Iterable[float | None] = QOS_LEVELS,
    mixes: Iterable[str] = MIXES,
    objectives: Iterable[str] = OBJECTIVES,
) -> Iterator[SweepPoint]:
    """Every combination of the given levels, in a fixed order."""
    # Materialize once: a generator passed as one level would otherwise run out.
    levels = [tuple(n_values), tuple(seeds), tuple(contentions),
              tuple(qos_levels), tuple(mixes), tuple(objectives)]
    for n, seed, contention, qos, mix, objective in itertools.product(*levels):
        yield SweepPoint(n, seed, contention, qos, mix, objective)