import numpy as np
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


def test_dp_matches_exact_on_seeded_random_mixes():
    rng = np.random.default_rng(20261129)
    feasible_cases = 0
    infeasible_cases = 0

    for case in range(250):
        n = int(rng.integers(1, 5))
        C = int(rng.integers(n, n + 6))
        B = int(rng.integers(n, n + 6))
        objective = str(rng.choice(("sum", "worst")))
        qos_mode = case % 3
        if qos_mode == 0:
            qos = None
        elif qos_mode == 1:
            qos = tuple(float(value) for value in rng.uniform(0.0, 0.9, n))
        else:
            qos = 1.0
        problem = Problem(
            make_mix(n, seed=case),
            C=C,
            B=B,
            objective=objective,
            qos=qos,
        )

        expected, result = exact(problem), dp(problem)

        assert result.score == pytest.approx(expected.score, rel=1e-10, abs=1e-12), (
            f"score mismatch for random case {case}"
        )
        assert result.feasible is expected.feasible, (
            f"feasibility mismatch for random case {case}"
        )
        if expected.feasible:
            feasible_cases += 1
        else:
            infeasible_cases += 1

    assert feasible_cases > 0
    assert infeasible_cases > 0


def test_single_app_gets_everything():
    assert dp(_problem(n=1, C=7, B=3)).allocation == ((7, 3),)
