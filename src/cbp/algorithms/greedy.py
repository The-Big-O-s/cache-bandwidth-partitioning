"""ALG-4: greedy marginal-utility heuristic."""
from __future__ import annotations

from time import perf_counter

from cbp.model.performance import perf
from cbp.model.problem import Problem, Result

__all__ = [
    "greedy",
    "greedy_marginal_utility",
    "greedy_allocation",
]


def _score(perfs: tuple[float, ...], objective: str) -> float:
    return sum(perfs) if objective == "sum" else min(perfs)


def _greedy_allocation(
    problem: Problem,
) -> tuple[tuple[int, ...], tuple[int, ...], int]:
    """Allocate both budgets one unit at a time using marginal objective gain."""
    cache = [1] * problem.n
    bandwidth = [1] * problem.n

    remaining_cache = problem.C - problem.n
    remaining_bandwidth = problem.B - problem.n

    current_perfs = tuple(
        perf(workload, cache[i], bandwidth[i], problem.params)
        for i, workload in enumerate(problem.workloads)
    )
    evaluated = 0

    while remaining_cache or remaining_bandwidth:
        current_score = _score(current_perfs, problem.objective)
        best_gain = float("-inf")
        best_app = -1
        best_resource: str | None = None

        for i, workload in enumerate(problem.workloads):
            if remaining_cache:
                evaluated += 1
                candidate_perfs = list(current_perfs)
                candidate_perfs[i] = perf(
                    workload,
                    cache[i] + 1,
                    bandwidth[i],
                    problem.params,
                )
                gain = _score(tuple(candidate_perfs), problem.objective) - current_score
                if gain > best_gain:
                    best_gain = gain
                    best_app = i
                    best_resource = "cache"

            if remaining_bandwidth:
                evaluated += 1
                candidate_perfs = list(current_perfs)
                candidate_perfs[i] = perf(
                    workload,
                    cache[i],
                    bandwidth[i] + 1,
                    problem.params,
                )
                gain = _score(tuple(candidate_perfs), problem.objective) - current_score
                if gain > best_gain:
                    best_gain = gain
                    best_app = i
                    best_resource = "bandwidth"

        if best_app < 0 or best_resource is None:
            break

        if best_resource == "cache":
            cache[best_app] += 1
            remaining_cache -= 1
        else:
            bandwidth[best_app] += 1
            remaining_bandwidth -= 1

        current_perfs = tuple(
            perf(workload, cache[i], bandwidth[i], problem.params)
            for i, workload in enumerate(problem.workloads)
        )

    return tuple(cache), tuple(bandwidth), evaluated


def greedy_allocation(problem: Problem) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return the cache and bandwidth allocations selected by the heuristic."""
    cache, bandwidth, _ = _greedy_allocation(problem)
    return cache, bandwidth


def greedy(problem: Problem) -> Result:
    """Return the marginal-utility greedy allocation.

    The final allocation is scored normally.  Therefore ``Result.feasible`` is
    False, rather than raising an exception, when the greedy result cannot meet
    one or more QoS thresholds.
    """
    start = perf_counter()
    cache, bandwidth, evaluated = _greedy_allocation(problem)
    ev = problem.evaluate(cache, bandwidth)
    return Result(
        allocation=tuple(zip(cache, bandwidth)),
        total=ev.total,
        perfs=tuple(float(value) for value in ev.per_app),
        feasible=ev.qos_met,
        evaluated=evaluated,
        seconds=perf_counter() - start,
        score=ev.score,
        algorithm="greedy",
    )


greedy_marginal_utility = greedy
