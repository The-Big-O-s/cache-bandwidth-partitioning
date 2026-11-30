"""EXP-5: full experiment run. Executes every EXP-4 sweep point with the EXP-1
runner and writes the results CSV read by the charts (EXP-7), metrics and the app.

    python -m cbp.experiments.full_run                 # -> data/results.csv
    python -m cbp.experiments.full_run --quick         # tiny sweep, a few seconds
    python -m cbp.experiments.full_run --out other.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Sequence

from cbp.experiments.runner import run_mix, write_csv
from cbp.experiments.sweeps import (
    SweepPoint,
    sweep_points,
    to_mix_spec,
)

__all__ = ["FULL_SWEEP", "QUICK_SWEEP", "run_full", "config_record", "main"]

FULL_SWEEP = dict(n_values=(2, 3, 4), seeds=tuple(range(10)))
QUICK_SWEEP = dict(n_values=(2,), seeds=(0,))

PROGRESS_EVERY = 25


def run_full(points: Iterable[SweepPoint] | None = None, progress: bool = False) -> list[dict]:
    """Run every point through the EXP-1 runner and return all rows.

    Rows the runner marks "skipped" are kept. Consumers filter on "status".
    """
    points = list(sweep_points(**FULL_SWEEP) if points is None else points)
    rows: list[dict] = []
    for i, point in enumerate(points, start=1):
        rows.extend(run_mix(to_mix_spec(point)))
        if progress and (i % PROGRESS_EVERY == 0 or i == len(points)):
            print(f"[full_run] {i}/{len(points)} points", file=sys.stderr, flush=True)
    return rows

def config_record(points: Sequence[SweepPoint], sweep: str) -> dict:
    """Provenance: the levels actually present in these points, written next to the CSV."""
    return {
        "sweep": sweep,
        "points": len(points),
        "n_values": sorted({p.n for p in points}),
        "seeds": sorted({p.seed for p in points}),
        "contention": sorted({p.contention for p in points}),
        "qos_levels": sorted({p.qos for p in points}, key=lambda q: (q is not None, q or 0.0)),
        "mixes": sorted({p.mix for p in points}),
        "objectives": sorted({p.objective for p in points}),
    }

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the full experiment sweep.")
    parser.add_argument("--out", default="data/results.csv", help="CSV output path")
    parser.add_argument("--quick", action="store_true", help="tiny sweep for a fast check")
    parser.add_argument("--quiet", action="store_true", help="no progress output")
    args = parser.parse_args(argv)

    name, sweep = ("quick", QUICK_SWEEP) if args.quick else ("full", FULL_SWEEP)
    points = list(sweep_points(**sweep))
    rows = run_full(points, progress=not args.quiet)

    out = write_csv(rows, args.out)
    out.with_suffix(".config.json").write_text(
        json.dumps(config_record(points, name), indent=2), encoding="utf-8"
    )
    skipped = sum(1 for r in rows if r["status"] == "skipped")
    print(f"{len(rows)} rows ({skipped} skipped) from {len(points)} sweep points -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())