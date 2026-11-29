"""EXP-2: gap and QoS-feasibility metrics.

Reads the CSV written by the runner (EXP-1) and, for every (mix, method) row,
compares the method's score with the optimum of the same mix:

    gap = (optimum - score) / optimum

The optimum is the score of the first reference method (OPTIMUM_ORDER) that ran
on the mix. Both DP and brute force are exact; DP is preferred because it always
runs, brute force is the fallback when DP is not in the CSV.

A gap is only computed when it means something. Every row gets an `outcome`:

    ok              the method met QoS and the mix has a feasible optimum -> gap
    qos_violated    the method broke QoS although a feasible allocation exists
    qos_impossible  no allocation meets QoS (the optimum itself is infeasible)
    skipped         the method was not run (status "skipped" in the CSV)
    no_reference    no reference method ran on the mix, or its score is <= 0

Rows that are not "ok" have gap NaN and are counted separately in the summary,
never averaged in.

    python -m cbp.experiments.metrics data/results.csv --out data/metrics.csv \
        --summary data/summary.csv
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "OPTIMUM_ORDER",
    "OUTCOMES",
    "SUMMARY_COLUMNS",
    "add_gap",
    "load_results",
    "main",
    "summarize",
]

# Reference methods for the optimum, in order of preference.
OPTIMUM_ORDER: tuple[str, ...] = ("dp", "exact")

OUTCOMES: tuple[str, ...] = ("ok", "qos_violated", "qos_impossible", "skipped", "no_reference")

SUMMARY_COLUMNS: tuple[str, ...] = (
    "algorithm", "mixes", *OUTCOMES, "gap_mean", "gap_median", "gap_max",
)

_REQUIRED = ("mix_id", "algorithm", "status", "score", "feasible")
_BOOL = {"True": True, "False": False, "true": True, "false": False, True: True, False: False}


def _parse_feasible(values: pd.Series) -> pd.Series:
    # Empty cells (skipped rows) stay missing instead of becoming True.
    def parse(v):
        if pd.isna(v):
            return pd.NA
        if v not in _BOOL:
            raise ValueError(f"feasible must be True/False, got {v!r}")
        return _BOOL[v]

    return values.map(parse).astype("boolean")


# Reads the runner's CSV. mix_id stays text so "1" and "01" are not merged.
def load_results(path: str | Path) -> pd.DataFrame:
    return _normalize(pd.read_csv(path, dtype={"mix_id": str, "status": str}))


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in _REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in CSV: {missing}")
    df = df.copy()
    df["feasible"] = _parse_feasible(df["feasible"])
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    ran = df["status"] == "ok"
    if df.loc[ran, ["score", "feasible"]].isna().any().any():
        raise ValueError("rows with status 'ok' must have score and feasible")
    return df


# Score of the reference method of each mix and whether it met QoS.
def _references(df: pd.DataFrame, order: Sequence[str]) -> pd.DataFrame:
    ran = df[df["status"] == "ok"]
    refs = []
    for mix, rows in ran.groupby("mix_id", sort=False):
        for name in order:
            hit = rows[rows["algorithm"] == name]
            if len(hit):
                row = hit.iloc[0]
                refs.append((mix, name, float(row["score"]), bool(row["feasible"])))
                break
    return pd.DataFrame(
        refs, columns=["mix_id", "reference", "optimum", "optimum_feasible"]
    ).set_index("mix_id")


def add_gap(df: pd.DataFrame, order: Sequence[str] = OPTIMUM_ORDER) -> pd.DataFrame:
    """Adds reference, optimum, optimum_feasible, outcome and gap columns."""
    df = _normalize(df)
    out = df.join(_references(df, order), on="mix_id")

    skipped = out["status"] != "ok"
    no_ref = out["reference"].isna() | ~(out["optimum"] > 0)
    impossible = out["optimum_feasible"].eq(False)
    violated = out["feasible"].eq(False)
    conditions = [c.fillna(False).to_numpy(dtype=bool) for c in (skipped, no_ref, impossible, violated)]

    out["outcome"] = np.select(
        conditions,
        ["skipped", "no_reference", "qos_impossible", "qos_violated"],
        default="ok",
    )
    optimum = out["optimum"].astype(float)
    gap = (optimum - out["score"]) / optimum
    out["gap"] = gap.where(out["outcome"] == "ok")
    return out


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """One row per method: how many mixes fall in each outcome, and gap
    statistics over the "ok" mixes only."""
    if "outcome" not in df.columns:
        df = add_gap(df)
    rows = []
    for name, sub in df.groupby("algorithm", sort=False):
        gaps = sub.loc[sub["outcome"] == "ok", "gap"]
        counts = sub["outcome"].value_counts()
        rows.append({
            "algorithm": name,
            "mixes": sub["mix_id"].nunique(),
            **{o: int(counts.get(o, 0)) for o in OUTCOMES},
            "gap_mean": gaps.mean(),
            "gap_median": gaps.median(),
            "gap_max": gaps.max(),
        })
    return pd.DataFrame(rows, columns=list(SUMMARY_COLUMNS))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gap and QoS-feasibility metrics from the results CSV.")
    parser.add_argument("results", help="CSV written by cbp.experiments.runner")
    parser.add_argument("--out", help="write every row with its gap and outcome to this CSV")
    parser.add_argument("--summary", help="write the per-method summary to this CSV")
    args = parser.parse_args(argv)

    df = add_gap(load_results(args.results))
    summary = summarize(df)
    for path, table in ((args.out, df), (args.summary, summary)):
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            table.to_csv(path, index=False)
    with pd.option_context("display.width", 120, "display.max_columns", None):
        print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
