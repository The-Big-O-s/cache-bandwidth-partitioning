"""EXP-4: sweep definitions shared by the experiments.
A sweep point is one configuration to run: how many apps, how scarce the
resources are (contention), the QoS requirement and the mix of program types.
This module only describes the points; running them is EXP-1's job.
"""
from __future__ import annotations
from collections.abc import Iterator
from dataclasses import dataclass
from cbp.model.problem import Problem
from cbp.model.workload import make_mix

__all__ = [
    "CONTENTION",
    "QOS_LEVELS",
    "MIXES",
    "SweepPoint",
    "mix_counts",
    "build_problem",
    "sweep_points",
]

# Units of cache and of bandwidth per app. Fewer units per app = more contention.
CONTENTION: dict[str, int] = {"high": 2, "medium": 4, "low": 8}

# Minimum normalized performance per app. None means no QoS requirement.
QOS_LEVELS: tuple[float | None, ...] = (None, 0.3, 0.5)

# Mix of program types, as a share of "cliff"/"diminishing" vs "streaming"/"gradual".
# "random" lets make_mix pick each type at random.
MIXES: tuple[str, ...] = ("random", "cache_sensitive", "streaming_heavy")

@dataclass(frozen=True)
class SweepPoint:
    n: int
    seed: int
    contention: str   # key of CONTENTION
    qos: float | None
    mix: str          # one of MIXES
    objective: str = "sum"

def mix_counts(mix: str, n: int) -> dict[str, int] | None:
    """Number of apps of each type for a named mix; None for the random mix."""
    if mix == "random":
        return None
    if mix == "cache_sensitive":
        sensitive = (n + 1) // 2  # ceiling: the extra app goes to this group
        return {"cliff": sensitive, "streaming": n - sensitive}
    if mix == "streaming_heavy":
        heavy = (n + 1) // 2
        return {"streaming": heavy, "gradual": n - heavy}
    raise ValueError(f"unknown mix {mix!r}; expected one of {MIXES}")

def build_problem(point: SweepPoint) -> Problem:
    """Turn a sweep point into a Problem with C and B set by its contention level."""
    if point.contention not in CONTENTION:
        raise ValueError(f"unknown contention {point.contention!r}")
    units = CONTENTION[point.contention] * point.n
    counts = mix_counts(point.mix, point.n)
    workloads = make_mix(point.n, seed=point.seed, kinds=counts)
    return Problem(workloads, C=units, B=units, objective=point.objective, qos=point.qos)

def sweep_points(
    n_values: tuple[int, ...] = (2, 3, 4),
    seeds: range = range(10),
    contentions: tuple[str, ...] = tuple(CONTENTION),
    qos_levels: tuple[float | None, ...] = QOS_LEVELS,
    mixes: tuple[str, ...] = MIXES,
    objectives: tuple[str, ...] = ("sum", "worst"),
) -> Iterator[SweepPoint]:
    """Every combination of the given levels, in a fixed order."""
    for n in n_values:
        for seed in seeds:
            for contention in contentions:
                for qos in qos_levels:
                    for mix in mixes:
                        for objective in objectives:
                            yield SweepPoint(n, seed, contention, qos, mix, objective)