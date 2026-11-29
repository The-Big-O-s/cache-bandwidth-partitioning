import pytest

from cbp.algorithms import dp, greedy, greedy_marginal_utility
from cbp.model.problem import Problem
from cbp.model.workload import make_mix


def _problem(n=3, seed=0, C=5, B=5, **kwargs):
    return Problem(make_mix(n, seed=seed), C=C, B=B, **kwargs)


def test_starts_at_minimum_and_uses_exact_budgets():
    problem = _problem(n=4, seed=3, C=16, B=12)
    result = greedy(problem)

    assert sum(result.cache) == problem.C
    assert sum(result.bandwidth) == problem.B
    assert min(result.cache) >= 1
    assert min(result.bandwidth) >= 1
    assert result.algorithm == "greedy"


def test_result_matches_problem_evaluation():
    problem = _problem(n=3, seed=4, C=8, B=7, objective="worst")
    result = greedy(problem)
    ev = problem.evaluate(result.cache, result.bandwidth)

    assert result.total == pytest.approx(ev.total)
    assert result.score == pytest.approx(ev.score)
    assert result.perfs == pytest.approx(tuple(ev.per_app))
    assert result.feasible == ev.qos_met


def test_alias_is_compatible():
    problem = _problem(n=2, seed=1, C=6, B=6)
    assert greedy_marginal_utility(problem).allocation == greedy(problem).allocation


def test_reports_impossible_qos():
    problem = _problem(n=3, C=9, B=9, qos=1.0)
    result = greedy(problem)

    assert result.feasible is False
    assert sum(result.cache) == problem.C
    assert sum(result.bandwidth) == problem.B


def test_meets_qos_when_it_is_reachable():
    # Maximizing the objective alone leaves an app below QoS on this mix;
    # the QoS phase must bring it up first.
    problem = _problem(n=3, seed=30, C=22, B=18, qos=0.3)
    result = greedy(problem)

    assert dp(problem).feasible
    assert result.feasible is True


@pytest.mark.parametrize("objective", ["sum", "worst"])
@pytest.mark.parametrize("seed", range(3))
def test_never_above_dp(objective, seed):
    problem = _problem(n=4, seed=seed, C=12, B=12, qos=0.3, objective=objective)
    result, optimum = greedy(problem), dp(problem)

    if result.feasible:
        assert result.score <= optimum.score + 1e-9


def test_single_app_gets_everything():
    problem = _problem(n=1, C=7, B=3)
    result = greedy(problem)

    assert result.allocation == ((7, 3),)
