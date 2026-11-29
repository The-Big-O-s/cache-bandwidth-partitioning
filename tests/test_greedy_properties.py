"""TST-4: properties every greedy allocation must satisfy.
Targets cbp.algorithms.greedy.greedy. Tests skip until ALG-4 is on main.
The optimum for the "never beats exact" check comes from cbp.algorithms.exact.
"""
import importlib
import pytest
from cbp.model.problem import Problem
from cbp.model.workload import make_mix

GREEDY_MODULE, GREEDY_FUNC = "cbp.algorithms.greedy", "greedy"
EXACT_MODULE, EXACT_FUNC = "cbp.algorithms.exact", "exact"

# Small enough that exhaustive search stays fast.
CASES = [
    (n, seed, C, B, objective, qos)
    for n in (1, 2, 3)
    for seed in range(4)
    for (C, B) in ((8, 8), (12, 10))
    for objective in ("sum", "worst")
    for qos in (None, 0.5)
]

def _load(module_name, func_name):
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        pytest.skip(f"{module_name} not on main yet")
    return getattr(module, func_name)

@pytest.fixture(scope="module")
def greedy():
    return _load(GREEDY_MODULE, GREEDY_FUNC)

@pytest.fixture(scope="module")
def exact():
    return _load(EXACT_MODULE, EXACT_FUNC)

def _problem(n, seed, C, B, objective, qos):
    return Problem(make_mix(n, seed=seed), C=C, B=B, objective=objective, qos=qos)

@pytest.mark.parametrize("n,seed,C,B,objective,qos", CASES)
def test_allocation_is_valid(greedy, n, seed, C, B, objective, qos):
    p = _problem(n, seed, C, B, objective, qos)
    r = greedy(p)
    # check_allocation raises if any app has < 1 unit or budgets are exceeded.
    cache, bandwidth = p.check_allocation(r.cache, r.bandwidth)
    assert len(r.allocation) == n
    assert sum(cache) <= C
    assert sum(bandwidth) <= B

@pytest.mark.parametrize("n,seed,C,B,objective,qos", CASES)
def test_result_matches_its_own_evaluation(greedy, n, seed, C, B, objective, qos):
    p = _problem(n, seed, C, B, objective, qos)
    r = greedy(p)
    ev = p.evaluate(r.cache, r.bandwidth)
    assert r.score == pytest.approx(ev.score)
    assert r.total == pytest.approx(ev.total)
    assert r.feasible is ev.qos_met
    assert r.evaluated >= 1
    assert r.seconds >= 0

@pytest.mark.parametrize("n,seed,C,B,objective,qos", CASES)
def test_is_deterministic(greedy, n, seed, C, B, objective, qos):
    p = _problem(n, seed, C, B, objective, qos)
    a, b = greedy(p), greedy(p)
    assert a.allocation == b.allocation
    assert a.score == b.score

@pytest.mark.parametrize("n,seed,C,B,objective,qos", CASES)
def test_never_beats_exact_when_feasible(greedy, exact, n, seed, C, B, objective, qos):
    p = _problem(n, seed, C, B, objective, qos)
    r = greedy(p)
    if not r.feasible:
        pytest.skip("greedy breaks QoS on this case; nothing to compare")
    opt = exact(p)
    assert opt.feasible  # if greedy is feasible, the optimum must be too
    assert r.score <= opt.score + 1e-9

@pytest.mark.parametrize("seed", range(5))
def test_single_app_gets_the_whole_budget(greedy, seed):
    p = _problem(1, seed, 10, 7, "sum", None)
    r = greedy(p)
    assert r.cache == (10,)
    assert r.bandwidth == (7,)