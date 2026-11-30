"""EXP-3: runtime scaling experiment.

Measures how the running time of every method grows with the number of apps
(n), the cache budget (C) and the bandwidth budget (B), stops the brute force
at a time limit, and compares the measured growth with the theoretical one.

    python -m cbp.experiments.scaling --out data/scaling.csv --figures figures/

One sweep per variable: the sweep changes only that variable and keeps the other
two fixed (see default_sweeps). For every point it builds `seeds` different
mixes and writes one CSV row per (point, seed, method); the analysis uses the
median over seeds.

Time limit. Brute force is run in a separate process and terminated when it
passes the limit (exact() has no limit of its own). The limit counts only the
algorithm's running time, not the start-up of the process. The first timeout of
a sweep stops the brute force for the rest of that sweep (larger points would
only take longer): those rows get status "skipped". Statuses:

    ok        the method finished; seconds/evaluated/score are filled
    timeout   brute force passed the time limit
    skipped   brute force was not tried (earlier timeout, or too many allocations
              to hold in memory)

Theory. THEORY_OPS gives the number of basic operations of each method. The
comparison is the log-log slope of the measured median time against the slope of
the theoretical operations over the same points (columns slope_measured and
slope_theory of the fit table). ratio_spread is max/min of time / operations:
close to 1 means the measured time follows the theory up to a constant.

    equal_split  O(n)                     one pass over the apps
    greedy       O(n^2 (C + B - 2n))      per step: n apps x 2 resources x O(n) score
    dp           Theta(n C^2 B^2)         exactly dp_transitions(n, C, B) pairs
    exact        O(n C(C-1,n-1) C(B-1,n-1))  every allocation, evaluated in O(n)

For dp and exact the number of evaluations is known exactly, so the fit table
also checks that the `evaluated` column equals it (evaluated_matches_theory).

Reading the dp time. dp.py vectorises the inner (c, b) choice with numpy, so at
these sizes the wall time is dominated by per-state and per-perf-call overhead
(about n*C*B Python steps), not by the n*C^2*B^2 element work. The measured
slope of dp can therefore be lower than the theoretical one even though the
operation count follows the formula exactly; the gap closes only for much
larger C and B.
"""
from __future__ import annotations

import argparse
import csv
import multiprocessing
from collections.abc import Callable, Mapping, Sequence
from math import comb
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cbp.experiments.runner import ALGORITHMS, MixSpec  # noqa: E402
from cbp.model.problem import Problem, Result  # noqa: E402

__all__ = [
    "DEFAULT_TIME_LIMIT",
    "FIT_COLUMNS",
    "SCALING_COLUMNS",
    "build_figures",
    "default_sweeps",
    "dp_transitions",
    "expected_evaluated",
    "fit_table",
    "load_scaling",
    "main",
    "median_times",
    "plot_sweep",
    "run_scaling",
    "run_with_time_limit",
    "theory_ops",
    "write_csv",
]

Algorithm = Callable[[Problem], Result]
Point = tuple[int, int, int]  # (n, C, B)

EXACT = "exact"
DEFAULT_TIME_LIMIT = 5.0   # seconds for one brute-force run
DEFAULT_SEEDS = 3          # different mixes per point
DEFAULT_REPEATS = 5        # timings per fast method; the median is kept
# Brute force builds every per-resource allocation in memory before it starts.
MAX_ALLOCATIONS = 2_000_000
STARTUP_GRACE = 60.0       # seconds to wait for the worker process to start

SCALING_COLUMNS: tuple[str, ...] = (
    "sweep", "n", "C", "B", "seed", "algorithm", "status",
    "seconds", "evaluated", "score", "time_limit",
)
FIT_COLUMNS: tuple[str, ...] = (
    "sweep", "algorithm", "points", "slope_measured", "slope_theory",
    "ratio_spread", "timeouts", "first_timeout", "evaluated_matches_theory",
)
_LABELS = {"n": "number of apps (n)", "C": "cache units (C)", "B": "bandwidth units (B)"}


# ---------- Sweeps ----------

def default_sweeps() -> dict[str, list[Point]]:
    """Each sweep changes one variable and keeps the other two fixed."""
    return {
        "n": [(n, 12, 12) for n in range(2, 9)],
        "C": [(4, C, 8) for C in (8, 12, 16, 20, 24, 32, 48)],
        "B": [(4, 16, B) for B in (4, 6, 8, 12, 16, 24, 32)],
    }


# ---------- Theory ----------

def dp_transitions(n: int, C: int, B: int) -> int:
    """(state, choice) pairs that dp() examines when no QoS fallback is needed.

    Stage i visits the states c in [i, C-n+i], b in [i, B-n+i] and, for each,
    c*b choices, so the total is sum_i S(i, C) * S(i, B) with
    S(i, X) = sum of c for c in [i, X-n+i]. It is Theta(n C^2 B^2) for n << C, B.
    """
    def span(i: int, X: int) -> int:
        return sum(range(i, X - n + i + 1))

    return sum(span(i, C) * span(i, B) for i in range(1, n + 1))


def expected_evaluated(algorithm: str, n: int, C: int, B: int) -> int | None:
    """Exact value of the `evaluated` column, when the theory gives one."""
    if algorithm == EXACT:
        return comb(C - 1, n - 1) * comb(B - 1, n - 1)
    if algorithm == "dp":
        return dp_transitions(n, C, B)
    return None


def theory_ops(algorithm: str, n: int, C: int, B: int) -> float:
    """Theoretical number of basic operations (up to a constant factor)."""
    if algorithm == "equal_split":
        return float(n)
    if algorithm == "greedy":
        return float(n * (n * max(C + B - 2 * n, 0) + 1))
    if algorithm == "dp":
        return float(dp_transitions(n, C, B))
    if algorithm == EXACT:
        return float(n * comb(C - 1, n - 1) * comb(B - 1, n - 1))
    raise ValueError(f"no theoretical model for method {algorithm!r}")


# ---------- Running ----------

def _child(conn, algorithm: Algorithm, problem: Problem) -> None:
    conn.send("ready")  # the time limit starts here, after the imports
    r = algorithm(problem)
    conn.send({"seconds": r.seconds, "evaluated": r.evaluated, "score": r.score})
    conn.close()


def run_with_time_limit(algorithm: Algorithm, problem: Problem, limit: float) -> dict | None:
    """Run algorithm(problem) in a new process.

    Returns {"seconds", "evaluated", "score"}, or None if it did not finish
    within `limit` seconds (the process is terminated).
    """
    ctx = multiprocessing.get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child, args=(writer, algorithm, problem), daemon=True)
    proc.start()
    writer.close()
    try:
        if not reader.poll(STARTUP_GRACE):
            raise RuntimeError("the worker process did not start")
        reader.recv()  # "ready"
        if not reader.poll(limit):
            return None
        return reader.recv()
    except EOFError:
        raise RuntimeError("the worker process stopped before returning a result") from None
    finally:
        if proc.is_alive():
            proc.terminate()
        proc.join()
        reader.close()


def _too_big(problem: Problem) -> bool:
    n = problem.n
    return max(comb(problem.C - 1, n - 1), comb(problem.B - 1, n - 1)) > MAX_ALLOCATIONS


def run_scaling(
    sweeps: Mapping[str, Sequence[Point]],
    algorithms: Mapping[str, Algorithm] | None = None,
    seeds: int = DEFAULT_SEEDS,
    repeats: int = DEFAULT_REPEATS,
    time_limit: float = DEFAULT_TIME_LIMIT,
    verbose: bool = False,
) -> list[dict]:
    """One row per (sweep, point, seed, method)."""
    if seeds < 1 or repeats < 1:
        raise ValueError("seeds and repeats must be at least 1")
    algorithms = ALGORITHMS if algorithms is None else algorithms
    rows: list[dict] = []
    for sweep, points in sweeps.items():
        exact_stopped = False
        for n, C, B in points:
            if verbose:
                print(f"[scaling] sweep {sweep}: n={n} C={C} B={B}", flush=True)
            for seed in range(seeds):
                problem = MixSpec(seed=seed, n=n, C=C, B=B).problem()
                base = {"sweep": sweep, "n": n, "C": C, "B": B, "seed": seed, "time_limit": time_limit}
                for name, algorithm in algorithms.items():
                    row = dict(base, algorithm=name)
                    if name == EXACT:
                        if exact_stopped or _too_big(problem):
                            row.update(status="skipped")
                        else:
                            data = run_with_time_limit(algorithm, problem, time_limit)
                            if data is None:
                                exact_stopped = True
                                row.update(status="timeout")
                            else:
                                row.update(status="ok", **data)
                    else:
                        runs = [algorithm(problem) for _ in range(repeats)]
                        row.update(
                            status="ok",
                            seconds=median(r.seconds for r in runs),
                            evaluated=runs[0].evaluated,
                            score=runs[0].score,
                        )
                    rows.append(row)
    return rows


def write_csv(rows: Sequence[Mapping], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SCALING_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


# ---------- Analysis ----------

def load_scaling(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"sweep": str, "algorithm": str, "status": str})
    missing = [c for c in SCALING_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in CSV: {missing}")
    for col in ("seconds", "evaluated", "score"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def median_times(df: pd.DataFrame) -> pd.DataFrame:
    """Median time and evaluations over seeds for every (sweep, method, point)."""
    ok = df[df["status"] == "ok"]
    return (
        ok.groupby(["sweep", "algorithm", "n", "C", "B"], sort=False)
        .agg(seconds=("seconds", "median"), evaluated=("evaluated", "median"))
        .reset_index()
    )


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def _theory(name: str, group: pd.DataFrame) -> np.ndarray:
    return np.array([theory_ops(name, int(r.n), int(r.C), int(r.B)) for r in group.itertuples()])


def fit_table(df: pd.DataFrame) -> pd.DataFrame:
    """Measured growth vs theoretical growth, per sweep and method."""
    points = median_times(df)
    rows = []
    for (sweep, name), group in points.groupby(["sweep", "algorithm"], sort=False):
        group = group.sort_values(sweep)
        x = group[sweep].to_numpy(dtype=float)
        t = group["seconds"].to_numpy(dtype=float)
        ops = _theory(name, group)
        slope_measured = slope_theory = spread = float("nan")
        if len(group) >= 3 and (t > 0).all():
            slope_measured, slope_theory = _slope(x, t), _slope(x, ops)
            ratio = t / ops
            spread = float(ratio.max() / ratio.min())
        stopped = df[(df["sweep"] == sweep) & (df["algorithm"] == name) & (df["status"] == "timeout")]
        matches = pd.NA
        expected = [expected_evaluated(name, int(r.n), int(r.C), int(r.B)) for r in group.itertuples()]
        if expected and expected[0] is not None:
            matches = bool(np.array_equal(group["evaluated"].to_numpy(dtype=float), np.array(expected, dtype=float)))
        rows.append({
            "sweep": sweep,
            "algorithm": name,
            "points": len(group),
            "slope_measured": slope_measured,
            "slope_theory": slope_theory,
            "ratio_spread": spread,
            "timeouts": int(stopped[sweep].nunique()),
            "first_timeout": float(stopped[sweep].min()) if len(stopped) else float("nan"),
            "evaluated_matches_theory": matches,
        })
    return pd.DataFrame(rows, columns=list(FIT_COLUMNS))


# ---------- Figures ----------

def plot_sweep(df: pd.DataFrame, sweep: str, out_dir: Path) -> Path | None:
    """Measured median time per method (solid) and the theory scaled to the first
    point (dashed). Red crosses mark where brute force hit the time limit."""
    points = median_times(df)
    points = points[points["sweep"] == sweep]
    if points.empty:
        return None
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, group in points.groupby("algorithm", sort=False):
        group = group.sort_values(sweep)
        x = group[sweep].to_numpy(dtype=float)
        t = group["seconds"].to_numpy(dtype=float)
        ops = _theory(name, group)
        (line,) = ax.plot(x, t, marker="o", label=name)
        ax.plot(x, ops * t[0] / ops[0], "--", color=line.get_color(), alpha=0.6)
    stopped = df[(df["sweep"] == sweep) & (df["status"] == "timeout")]
    if len(stopped):
        ax.scatter(stopped[sweep], stopped["time_limit"], marker="x", color="red", zorder=5,
                   label="brute force stopped at time limit")
    ax.plot([], [], "k--", alpha=0.6, label="theory (scaled to first point)")
    ax.set_yscale("log")
    if sweep != "n":
        ax.set_xscale("log")
    ax.set_xlabel(_LABELS.get(sweep, sweep))
    ax.set_ylabel("median time (s)")
    ax.set_title(f"Runtime vs {sweep}")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    path = out_dir / f"scaling_{sweep}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def build_figures(df: pd.DataFrame, out_dir: str | Path) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [plot_sweep(df, sweep, out_dir) for sweep in df["sweep"].unique()]
    return [p for p in paths if p is not None]


# ---------- Command line ----------

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Runtime scaling experiment (EXP-3).")
    parser.add_argument("--out", default="data/scaling.csv", help="raw measurements CSV")
    parser.add_argument("--fit", default="data/scaling_fit.csv", help="measured vs theory table CSV")
    parser.add_argument("--figures", default="figures", help="folder for the figures")
    parser.add_argument("--sweeps", nargs="+", choices=list(default_sweeps()), help="default: n C B")
    parser.add_argument("--algorithms", nargs="+", choices=list(ALGORITHMS), help="default: all")
    parser.add_argument("--seeds", type=int, default=DEFAULT_SEEDS, help="mixes per point")
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS, help="timings per fast method")
    parser.add_argument("--time-limit", type=float, default=DEFAULT_TIME_LIMIT,
                        help="seconds before brute force is stopped")
    parser.add_argument("--no-run", action="store_true", help="skip the runs; analyse the existing --out CSV")
    args = parser.parse_args(argv)

    if not args.no_run:
        defaults = default_sweeps()
        sweeps = {name: defaults[name] for name in (args.sweeps or defaults)}
        algorithms = ALGORITHMS if args.algorithms is None else {k: ALGORITHMS[k] for k in args.algorithms}
        rows = run_scaling(sweeps, algorithms, args.seeds, args.repeats, args.time_limit, verbose=True)
        print(f"{len(rows)} rows -> {write_csv(rows, args.out)}")

    df = load_scaling(args.out)
    fit = fit_table(df)
    Path(args.fit).parent.mkdir(parents=True, exist_ok=True)
    fit.to_csv(args.fit, index=False)
    with pd.option_context("display.width", 140, "display.max_columns", None):
        print(fit.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    for path in build_figures(df, args.figures):
        print("generated:", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())