from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from cbp.model.performance import _TOL, max_perf, perf
from cbp.model.problem import Problem, Result

__all__ = ["DPTable", "dp_table", "dp", "dynamic_programming"]


@dataclass(frozen=True)
class DPTable:
    """The filled table, exposed so it can be inspected and plotted."""
    value: np.ndarray             # shape (n + 1, C + 1, B + 1)
    cache_choice: np.ndarray      # shape (n + 1, C + 1, B + 1), int
    bandwidth_choice: np.ndarray  # shape (n + 1, C + 1, B + 1), int
    objective: str
    enforce_qos: bool
    transitions: int              # (state, choice) pairs examined

    @property
    def best(self) -> float:
        return float(self.value[-1, -1, -1])

    @property
    def feasible(self) -> bool:
        return bool(np.isfinite(self.value[-1, -1, -1]))

    def allocation(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Walk the choices back from (n, C, B) to rebuild the allocation."""
        if not self.feasible:
            raise ValueError("no allocation reaches the final state")
        n = self.value.shape[0] - 1
        c = self.value.shape[1] - 1
        b = self.value.shape[2] - 1
        cache = [0] * n
        bandwidth = [0] * n
        for i in range(n, 0, -1):
            ci = int(self.cache_choice[i, c, b])
            bi = int(self.bandwidth_choice[i, c, b])
            cache[i - 1] = ci
            bandwidth[i - 1] = bi
            c -= ci
            b -= bi
        assert c == 0 and b == 0
        return tuple(cache), tuple(bandwidth)


# perf_i(ci, bi) for every app and every ci in 0..C, bi in 0..B.
# Index 0 is -inf: every app needs at least one unit of each resource.
def _option_values(problem: Problem, enforce_qos: bool) -> np.ndarray:
    n, C, B = problem.n, problem.C, problem.B
    qos = problem.qos if problem.qos is not None else (0.0,) * n
    options = np.full((n, C + 1, B + 1), -np.inf)
    for i, w in enumerate(problem.workloads):
        best = max_perf(w, problem.params)
        for c in range(1, C + 1):
            for b in range(1, B + 1):
                p = perf(w, c, b, problem.params)
                # Same rule as evaluate(): normalized perf >= threshold - tolerance.
                if enforce_qos and p / best < qos[i] - _TOL:
                    continue
                options[i, c, b] = p
    return options


def dp_table(problem: Problem, enforce_qos: bool = True) -> DPTable:
    """Fill the DP table for `problem`. With enforce_qos=False every option
    is allowed (used as a fallback when no allocation meets QoS)."""
    n, C, B = problem.n, problem.C, problem.B
    options = _option_values(problem, enforce_qos)
    combine = np.add if problem.objective == "sum" else np.minimum
    identity = 0.0 if problem.objective == "sum" else np.inf

    value = np.full((n + 1, C + 1, B + 1), -np.inf)
    cache_choice = np.zeros((n + 1, C + 1, B + 1), dtype=int)
    bandwidth_choice = np.zeros((n + 1, C + 1, B + 1), dtype=int)
    value[0, 0, 0] = identity
    transitions = 0

    for i in range(1, n + 1):
        prev = value[i - 1]
        opt = options[i - 1]
        # The first i apps need at least i units of each resource, and the
        # remaining n - i apps need at least one unit each.
        for c in range(i, C - (n - i) + 1):
            for b in range(i, B - (n - i) + 1):
                # cand[ci-1, bi-1] = combine(prev[c-ci, b-bi], opt[ci, bi])
                # for ci in 1..c, bi in 1..b, all at once.
                cand = combine(prev[c - 1::-1, b - 1::-1], opt[1 : c + 1, 1 : b + 1])
                transitions += cand.size
                k = int(np.argmax(cand))  # first maximum: deterministic ties
                ci, bi = divmod(k, b)
                if cand[ci, bi] == -np.inf:
                    continue
                value[i, c, b] = cand[ci, bi]
                cache_choice[i, c, b] = ci + 1
                bandwidth_choice[i, c, b] = bi + 1

    return DPTable(
        value=value,
        cache_choice=cache_choice,
        bandwidth_choice=bandwidth_choice,
        objective=problem.objective,
        enforce_qos=enforce_qos,
        transitions=transitions,
    )


def dp(problem: Problem) -> Result:
    """Exact joint optimum by dynamic programming."""
    start = perf_counter()
    table = dp_table(problem, enforce_qos=True)
    evaluated = table.transitions
    if not table.feasible:
        table = dp_table(problem, enforce_qos=False)
        evaluated += table.transitions
    cache, bandwidth = table.allocation()
    return problem.result(
        cache,
        bandwidth,
        evaluated=evaluated,
        seconds=perf_counter() - start,
        algorithm="dp",
    )


dynamic_programming = dp
