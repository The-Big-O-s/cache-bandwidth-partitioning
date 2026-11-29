import pytest

from cbp.algorithms.dp import dp, dp_table
from cbp.algorithms.exact import exact
from cbp.model.problem import Problem
from cbp.model.workload import make_mix


def _problem(n=3, seed=0, C=5, B=5, **kwargs):
    return Problem(make_mix(n, seed=seed), C=C, B=B, **kwargs)


@pytest.mark.parametrize("objective", ["sum", "worst"])
@pytest.mark.parametrize("seed", range(3))
def test_dp_matches_brute_force(objective, seed):
    problem = _problem(seed=seed, qos=0.3, objective=objective)

    expected, result = exact(problem), dp(problem)

    assert result.score == pytest.approx(expected.score)
    assert result.feasible == expected.feasible


def test_allocation_is_rebuilt_from_the_table_and_uses_the_whole_budget():
    problem = _problem(n=4, C=12, B=10)

    table, result = dp_table(problem), dp(problem)

    assert table.value.shape == (problem.n + 1, problem.C + 1, problem.B + 1)
    assert (result.cache, result.bandwidth) == table.allocation()
    assert result.score == pytest.approx(table.best)
    assert sum(result.cache) == problem.C and sum(result.bandwidth) == problem.B
    assert min(result.cache) >= 1 and min(result.bandwidth) >= 1


def test_feasible_result_meets_qos():
    problem = _problem(n=4, seed=5, C=16, B=16, qos=0.4)

    result = dp(problem)

    assert result.feasible
    assert all(problem.evaluate(result.cache, result.bandwidth).qos_ok)


def test_impossible_qos_returns_best_allocation_marked_infeasible():
    problem = _problem(qos=1.0)

    result = dp(problem)

    assert not result.feasible
    assert result.score == pytest.approx(exact(problem).score)


def test_single_app_gets_everything():
    assert dp(_problem(n=1, C=7, B=3)).allocation == ((7, 3),)
