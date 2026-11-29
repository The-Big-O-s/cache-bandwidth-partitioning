from __future__ import annotations

from time import perf_counter

from cbp.model.performance import _TOL, max_perf, perf
from cbp.model.problem import Problem, Result

__all__ = [
    "greedy",
    "greedy_marginal_utility",
    "greedy_allocation",
]

_RESOURCES = ("cache", "bandwidth")


def _score(perfs: list[float], objective: str) -> float:
    return sum(perfs) if objective == "sum" else min(perfs)


def _greedy_allocation(
    problem: Problem,
) -> tuple[tuple[int, ...], tuple[int, ...], int]:
    """Allocate both budgets one unit at a time (QoS phase, then objective phase)."""
    n = problem.n
    units = {"cache": [1] * n, "bandwidth": [1] * n}
    remaining = {"cache": problem.C - n, "bandwidth": problem.B - n}
    best = [max_perf(w, problem.params) for w in problem.workloads]
    qos = problem.qos if problem.qos is not None else (0.0,) * n
    evaluated = 0

    def perf_of(i: int, extra: str | None = None) -> float:
        c = units["cache"][i] + (extra == "cache")
        b = units["bandwidth"][i] + (extra == "bandwidth")
        return perf(problem.workloads[i], c, b, problem.params)

    perfs = [perf_of(i) for i in range(n)]

    def below_qos(i: int) -> bool:
        # Same rule as evaluate(): normalized perf >= threshold - tolerance.
        return perfs[i] / best[i] < qos[i] - _TOL

    def give(i: int, resource: str) -> None:
        units[resource][i] += 1
        remaining[resource] -= 1
        perfs[i] = perf_of(i)

    # Phase 1: bring every app up to its QoS.
    while any(remaining.values()):
        lacking = [i for i in range(n) if below_qos(i)]
        if not lacking:
            break
        best_gain, choice = 0.0, None
        for i in lacking:
            for resource in _RESOURCES:
                if not remaining[resource]:
                    continue
                evaluated += 1
                # Progress toward the threshold (capped at it).
                after = min(perf_of(i, resource) / best[i], qos[i])
                gain = after - perfs[i] / best[i]
                if gain > best_gain:
                    best_gain, choice = gain, (i, resource)
        if choice is None:  # no unit helps any lacking app: QoS is out of reach
            break
        give(*choice)

    # Phase 2: spend what is left on the largest gain in the objective.
    while any(remaining.values()):
        current = _score(perfs, problem.objective)
        best_gain, choice = float("-inf"), None
        for i in range(n):
            for resource in _RESOURCES:
                if not remaining[resource]:
                    continue
                evaluated += 1
                candidate = perfs.copy()
                candidate[i] = perf_of(i, resource)
                gain = _score(candidate, problem.objective) - current
                if gain > best_gain:  # ties: first app, cache before bandwidth
                    best_gain, choice = gain, (i, resource)
        give(*choice)

    return tuple(units["cache"]), tuple(units["bandwidth"]), evaluated


def greedy_allocation(problem: Problem) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return the cache and bandwidth allocations selected by the heuristic."""
    cache, bandwidth, _ = _greedy_allocation(problem)
    return cache, bandwidth


def greedy(problem: Problem) -> Result:
    """Return the marginal-utility greedy allocation."""
    start = perf_counter()
    cache, bandwidth, evaluated = _greedy_allocation(problem)
    return problem.result(
        cache,
        bandwidth,
        evaluated=evaluated,
        seconds=perf_counter() - start,
        algorithm="greedy",
    )


greedy_marginal_utility = greedy
