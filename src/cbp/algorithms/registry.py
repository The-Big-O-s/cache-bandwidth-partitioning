"""APP-2 helper: run several algorithms on one Problem and compare them.
Algorithms that are not merged yet are simply left out, so the app works with
whatever exists in `main` and picks up the rest automatically.
"""
from __future__ import annotations
import importlib
from collections.abc import Callable, Mapping, Sequence
from math import comb
import pandas as pd
from cbp.algorithms.equal_split import equal_split
from cbp.model.problem import Problem, Result

__all__ = [
    "BRUTE_FORCE_MAX_EVALUATIONS",
    "available_algorithms",
    "brute_force_evaluations",
    "run_all",
    "summary_frame",
    "allocation_frame",
]

Algorithm = Callable[[Problem], Result]

# (label, module, function). ADJUST the module/function names if the merged
# algorithms are named differently.
_OPTIONAL = (
    ("brute force", "cbp.algorithms.exact", "brute_force"),
    ("dp", "cbp.algorithms.dp", "dp"),
    ("greedy", "cbp.algorithms.greedy", "greedy"),
)

BRUTE_FORCE_LABEL = "brute force"
# Brute force tries every (cache, bandwidth) split, so it is only run when the
# estimated number of allocations is small enough for an interactive app.
BRUTE_FORCE_MAX_EVALUATIONS = 5_000  # ~1 ms each, so a few seconds at most

def available_algorithms() -> dict[str, Algorithm]:
    """Equal split plus every optional algorithm that can be imported."""
    algorithms: dict[str, Algorithm] = {"equal split": equal_split}
    for label, module, function in _OPTIONAL:
        try:
            algorithms[label] = getattr(importlib.import_module(module), function)
        except (ImportError, AttributeError):
            continue
    return algorithms

def brute_force_evaluations(problem: Problem) -> int:
    """Number of allocations where every app gets >= 1 unit of cache and of
    bandwidth and the budgets are used exactly."""
    return comb(problem.C - 1, problem.n - 1) * comb(problem.B - 1, problem.n - 1)

def run_all(
    problem: Problem,
    algorithms: Mapping[str, Algorithm] | None = None,
    names: Sequence[str] | None = None,
) -> tuple[dict[str, Result], list[str]]:
    """Run the chosen algorithms on `problem`.
    Returns (results by label, labels skipped because brute force is too big).
    """
    algorithms = available_algorithms() if algorithms is None else algorithms
    selected = list(algorithms) if names is None else list(names)
    results: dict[str, Result] = {}
    skipped: list[str] = []
    for label in selected:
        if label == BRUTE_FORCE_LABEL and brute_force_evaluations(problem) > BRUTE_FORCE_MAX_EVALUATIONS:
            skipped.append(label)
            continue
        results[label] = algorithms[label](problem)
    return results, skipped

def summary_frame(results: Mapping[str, Result]) -> pd.DataFrame:
    """One row per algorithm. `gap` is relative to the best feasible score;
    it is NaN for methods that break QoS (never averaged in)."""
    rows = [
        {
            "algorithm": label,
            "score": r.score,
            "total": r.total,
            "feasible": r.feasible,
            "evaluated": r.evaluated,
            "seconds": r.seconds,
        }
        for label, r in results.items()
    ]
    df = pd.DataFrame(rows, columns=["algorithm", "score", "total", "feasible", "evaluated", "seconds"])
    feasible_scores = df.loc[df["feasible"], "score"]
    best = feasible_scores.max() if len(feasible_scores) else float("nan")
    if best == best and best > 0:  # best is not NaN
        df["gap"] = (best - df["score"]) / best
        df.loc[~df["feasible"], "gap"] = float("nan")
    else:
        df["gap"] = float("nan")
    return df

def allocation_frame(problem: Problem, results: Mapping[str, Result]) -> pd.DataFrame:
    """Long format: one row per (algorithm, app) with its cache, bandwidth and performance."""
    rows = []
    for label, r in results.items():
        for w, (c, b), p in zip(problem.workloads, r.allocation, r.perfs):
            rows.append({"algorithm": label, "app": w.name, "cache": c, "bandwidth": b, "perf": p})
    return pd.DataFrame(rows, columns=["algorithm", "app", "cache", "bandwidth", "perf"])