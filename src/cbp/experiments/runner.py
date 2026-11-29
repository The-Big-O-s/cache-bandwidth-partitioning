"""EXP-1: experiment runner to CSV.

One command runs every method over a list of mixes and writes one CSV row per
(mix, method):

    python -m cbp.experiments.runner --mixes mixes.json --out data/results.csv

A "mix" is a MixSpec: the seed that generates the workloads, how many apps,
the cache/bandwidth budgets (C, B), the QoS, the objective and the model
parameters. The same MixSpec always gives the same Problem, so a CSV row can be
reproduced from its columns:

    make_mix(n, seed=seed, kinds=<kinds_spec>)   # kinds_spec "random" -> None

Columns: see CSV_COLUMNS. `score` is the value of the objective (what the
algorithms maximize); `total` is the sum of per-app performance; `feasible` says
whether every app met its QoS; `seconds` is the algorithm's own running time.
A method that was not run (exact is skipped when the problem is too big) still
gets a row, with status "skipped" and empty result columns.
"""
from __future__ import annotations

import argparse
import csv
import json
import numbers
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import comb
from pathlib import Path

from cbp.algorithms import dp, exact, greedy
from cbp.algorithms.equal_split import equal_split
from cbp.model.performance import DEFAULT_PARAMS, PerfParams
from cbp.model.problem import Problem, Result
from cbp.model.workload import make_mix

__all__ = [
    "ALGORITHMS",
    "CSV_COLUMNS",
    "DEFAULT_EXACT_LIMIT",
    "MixSpec",
    "default_mixes",
    "exact_evaluations",
    "load_mixes",
    "main",
    "run_experiments",
    "run_mix",
    "write_csv",
]

Algorithm = Callable[[Problem], Result]

# Every method, in the order they appear in the CSV for each mix.
ALGORITHMS: dict[str, Algorithm] = {
    "equal_split": equal_split,
    "greedy": greedy,
    "dp": dp,
    "exact": exact,
}

EXACT_LABEL = "exact"
# Brute force tries every (cache, bandwidth) split. Above this many allocations
# it is skipped instead of running for minutes.
DEFAULT_EXACT_LIMIT = 20_000

CSV_COLUMNS: tuple[str, ...] = (
    "mix_id", "seed", "n", "kinds_spec", "kinds", "C", "B", "qos", "objective",
    "miss_penalty", "bytes_per_miss", "bw_unit",
    "algorithm", "status", "score", "total", "feasible", "evaluated", "seconds",
    "cache", "bandwidth",
)
_RESULT_COLUMNS = ("score", "total", "feasible", "evaluated", "seconds", "cache", "bandwidth")


# One experiment: everything needed to rebuild a Problem.
@dataclass(frozen=True)
class MixSpec:
    seed: int
    n: int
    C: int
    B: int
    qos: float | Sequence[float] | None = None
    objective: str = "sum"
    # None = random profiles; a list = profiles in order; a dict = counts per profile.
    kinds: Sequence[str] | Mapping[str, int] | None = None
    params: PerfParams = DEFAULT_PARAMS
    mix_id: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, numbers.Integral):
            raise ValueError(f"seed must be an integer, got {self.seed!r}")
        object.__setattr__(self, "seed", int(self.seed))
        # Fail on a bad mix now, not halfway through a sweep.
        self.problem()

    def problem(self) -> Problem:
        workloads = make_mix(self.n, seed=self.seed, kinds=self.kinds)
        return Problem(
            workloads, C=self.C, B=self.B, qos=self.qos,
            objective=self.objective, params=self.params,
        )

    # Builds a MixSpec from a plain dict (one entry of the JSON file).
    @classmethod
    def from_dict(cls, data: Mapping) -> MixSpec:
        allowed = {"seed", "n", "C", "B", "qos", "objective", "kinds", "params", "mix_id"}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"unknown mix keys: {sorted(unknown)}")
        missing = {"seed", "n", "C", "B"} - set(data)
        if missing:
            raise ValueError(f"mix is missing keys: {sorted(missing)}")
        values = dict(data)
        if "params" in values:
            try:
                values["params"] = PerfParams(**values["params"])
            except TypeError as e:
                raise ValueError(f"invalid params: {e}") from None
        return cls(**values)


def _join(values) -> str:
    return "|".join(str(v) for v in values)


def _kinds_spec_text(kinds) -> str:
    if kinds is None:
        return "random"
    if isinstance(kinds, Mapping):
        return "|".join(f"{kind}:{count}" for kind, count in kinds.items())
    return _join(kinds)


# Number of allocations the brute force would try for this problem.
def exact_evaluations(problem: Problem) -> int:
    return comb(problem.C - 1, problem.n - 1) * comb(problem.B - 1, problem.n - 1)


# Runs the chosen methods on one mix; returns one row (dict) per method.
def run_mix(
    spec: MixSpec,
    mix_id: str | None = None,
    algorithms: Mapping[str, Algorithm] | None = None,
    exact_limit: int = DEFAULT_EXACT_LIMIT,
) -> list[dict]:
    problem = spec.problem()
    algorithms = ALGORITHMS if algorithms is None else algorithms
    base = {
        "mix_id": mix_id if mix_id is not None else spec.mix_id,
        "seed": spec.seed,
        "n": problem.n,
        "kinds_spec": _kinds_spec_text(spec.kinds),
        "kinds": _join(w.kind for w in problem.workloads),
        "C": problem.C,
        "B": problem.B,
        "qos": "" if problem.qos is None else _join(problem.qos),
        "objective": problem.objective,
        "miss_penalty": problem.params.miss_penalty,
        "bytes_per_miss": problem.params.bytes_per_miss,
        "bw_unit": problem.params.bw_unit,
    }
    rows = []
    for name, algorithm in algorithms.items():
        row = dict(base, algorithm=name)
        if name == EXACT_LABEL and exact_evaluations(problem) > exact_limit:
            row.update(status="skipped", **{col: "" for col in _RESULT_COLUMNS})
        else:
            r = algorithm(problem)
            row.update(
                status="ok",
                score=r.score,
                total=r.total,
                feasible=r.feasible,
                evaluated=r.evaluated,
                seconds=r.seconds,
                cache=_join(r.cache),
                bandwidth=_join(r.bandwidth),
            )
        rows.append(row)
    return rows


# Runs every method over a list of mixes.
def run_experiments(
    mixes: Sequence[MixSpec],
    algorithms: Mapping[str, Algorithm] | None = None,
    exact_limit: int = DEFAULT_EXACT_LIMIT,
) -> list[dict]:
    rows: list[dict] = []
    for i, spec in enumerate(mixes):
        rows.extend(run_mix(spec, spec.mix_id or f"mix{i}", algorithms, exact_limit))
    return rows


# Writes the rows to a CSV file (creating the folder if needed).
def write_csv(rows: Sequence[Mapping], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


# Reads a JSON file with a list of mixes (see MixSpec.from_dict for the keys).
def load_mixes(path: str | Path) -> list[MixSpec]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("the mixes file must contain a JSON list")
    return [MixSpec.from_dict(item) for item in data]


# Small list used when no file is given (a smoke test, not the real sweeps).
def default_mixes() -> list[MixSpec]:
    return [MixSpec(seed=seed, n=4, C=16, B=8) for seed in range(5)]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run every method over a list of mixes and write a CSV.")
    parser.add_argument("--mixes", help="JSON file with a list of mixes (default: a small built-in list)")
    parser.add_argument("--out", default="data/results.csv", help="output CSV path (default: data/results.csv)")
    parser.add_argument("--algorithms", nargs="+", choices=list(ALGORITHMS),
                        help="run only these methods (default: all)")
    parser.add_argument("--exact-limit", type=int, default=DEFAULT_EXACT_LIMIT,
                        help="skip brute force above this many allocations")
    args = parser.parse_args(argv)

    mixes = load_mixes(args.mixes) if args.mixes else default_mixes()
    algorithms = ALGORITHMS if args.algorithms is None else {k: ALGORITHMS[k] for k in args.algorithms}
    rows = run_experiments(mixes, algorithms, args.exact_limit)
    path = write_csv(rows, args.out)
    skipped = sum(1 for row in rows if row["status"] == "skipped")
    print(f"{len(mixes)} mixes, {len(rows)} rows ({skipped} skipped) -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
