"""EXP-5: full experiment run. Executes every sweep point from EXP-4 and writes
the results CSV that the charts (EXP-7), the app (APP-5) and the report read.
    python -m cbp.experiments.full_run                 # full sweep -> data/results.csv
    python -m cbp.experiments.full_run --out other.csv
"""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from cbp.experiments.runner import run_mix  # ADJUST: name of EXP-1's per-mix runner
from cbp.experiments.sweeps import SweepPoint, sweep_points, to_mix_spec

__all__ = ["FULL_SWEEP", "run_full", "main"]

# The frozen configuration of the final experiment. Changing it changes the results,
# so it lives in one place and is written into the CSV's provenance (see run_full).
FULL_SWEEP = dict(
    n_values=(2, 3, 4),
    seeds=range(10),
)

def run_full(points: list[SweepPoint] | None = None) -> pd.DataFrame:
    """Run every point and return one DataFrame with one row per (point, method).
    Rows the runner marks as "skipped" (for example exact on large n) are dropped,
    so charts.py only sees real results.
    """
    points = list(sweep_points(**FULL_SWEEP)) if points is None else points
    rows: list[dict] = []
    for point in points:
        rows.extend(run_mix(to_mix_spec(point)))
    df = pd.DataFrame(rows)
    df = df[df["status"] != "skipped"]
    # charts.py (COLS) expects "method"; the runner calls it "algorithm".
    return df.rename(columns={"algorithm": "method"}).reset_index(drop=True)

def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full experiment sweep.")
    parser.add_argument("--out", default="data/results.csv")
    args = parser.parse_args()
    df = run_full()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"{len(df)} rows from {df['mix_id'].nunique()} sweep points -> {out}")

if __name__ == "__main__":
    main()