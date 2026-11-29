from itertools import product
from math import comb

import pytest

from cbp.algorithms.equal_split import equal_split
from cbp.algorithms.exact import brute_force, exact, exact_optimum
from cbp.model.problem import Problem
from cbp.model.workload import make_mix


def test_exact_optimum_uses_evaluate_and_is_compatible_alias():
    mix = make_mix(2, seed=7)
    problem = Problem(mix, C=4, B=4, objective="sum", qos=0.1)

    result = exact(problem)

    assert result.algorithm == "exact"
    expected_count = comb(problem.C - 1, problem.n - 1) * comb(
        problem.B - 1, problem.n - 1
    )
    assert result.evaluated == expected_count
    assert brute_force(problem).allocation == result.allocation
    assert exact_optimum(problem).allocation == result.allocation

    independent = []
    for cache in _independent_allocations(problem.C, problem.n):
        for bandwidth in _independent_allocations(problem.B, problem.n):
            ev = problem.evaluate(cache, bandwidth)
            if ev.qos_met:
                independent.append((ev.score, cache, bandwidth, ev))
    best = max(independent, key=lambda item: item[0])
    assert result.score == pytest.approx(best[0])
    assert result.cache == best[1]
    assert result.bandwidth == best[2]
    assert result.feasible is True


def test_exact_reports_infeasible_qos_and_counts_evaluations():
    mix = make_mix(1, seed=3)
    problem = Problem(mix, C=1, B=1, qos=1.0)

    result = exact(problem)

    assert result.evaluated == 1
    assert result.feasible is False
    assert result.allocation == ((1, 1),)


@pytest.mark.parametrize("seed", range(5))
def test_exact_is_at_least_as_good_as_equal_split(seed):
    problem = Problem(make_mix(3, seed=seed), C=6, B=6)

    assert exact(problem).total >= equal_split(problem).total


@pytest.mark.parametrize(
    ("budget", "n", "expected"),
    [(4, 2, 3), (6, 3, 10), (8, 4, 35), (5, 5, 1)],
)
def test_allocations_count_matches_positive_compositions(budget, n, expected):
    allocations = tuple(_cache_or_bandwidth_allocations(budget, n))

    assert len(allocations) == expected
    assert len(allocations) == comb(budget - 1, n - 1)
    assert all(sum(allocation) == budget for allocation in allocations)
    assert len(set(allocations)) == expected


def _independent_allocations(budget: int, n: int):
    return (
        allocation
        for allocation in product(range(1, budget + 1), repeat=n)
        if sum(allocation) == budget
    )


def _cache_or_bandwidth_allocations(budget: int, n: int):
    from cbp.algorithms.exact import _allocations

    return tuple(_allocations(budget, n))
