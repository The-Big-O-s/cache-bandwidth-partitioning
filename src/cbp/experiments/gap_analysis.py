from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from cbp.experiments import metrics
from cbp.experiments.runner import FEATURE_COLUMNS
from cbp.experiments.sweeps import CONTENTION, MIX_GROUPS, mix_kinds

__all__ = [
    "HEURISTICS",
    "SCENARIO_DIMS",
    "TERCILES",
    "add_scenario",
    "correlations",
    "groups",
    "load",
    "main",
    "win_rates",
    "winners",
]

HEURISTICS: tuple[str, ...] = ("greedy", "equal_split")
SCENARIO_DIMS: tuple[str, ...] = ("contention", "qos_level", "mix", "objective", "n")
TERCILES: tuple[str, ...] = ("low", "mid", "high")
_TIE_TOL = 1e-9
_CONTENTION_BY_UNITS = {units: name for name, units in CONTENTION.items()}


# ---------- loading ----------

def load(path: str | Path) -> pd.DataFrame:
    """Results CSV with gap, outcome and scenario columns."""
    df = metrics.add_gap(metrics.load_results(path))
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing MOD-4 columns {missing}: rerun the experiments "
            "(python -m cbp.experiments.full_run) to get them in the CSV"
        )
    return add_scenario(df)


def _contention(C: int, B: int, n: int) -> str:
    if C == B and C % n == 0 and C // n in _CONTENTION_BY_UNITS:
        return _CONTENTION_BY_UNITS[C // n]
    return f"C/n={C / n:g},B/n={B / n:g}"


def _qos_level(qos) -> str:
    if pd.isna(qos) or str(qos) in ("", "none"):
        return "none"
    values = {float(q) for q in str(qos).split("|")}
    return f"{values.pop():g}" if len(values) == 1 else "mixed"


def _mix_name(kinds_spec: str, n: int) -> str:
    if kinds_spec == "random":
        return "random"
    for name in MIX_GROUPS:
        if kinds_spec == "|".join(mix_kinds(name, n)):
            return name
    return "custom"


def add_scenario(df: pd.DataFrame) -> pd.DataFrame:
    """Adds contention, qos_level and mix (the EXP-4 names when they apply)."""
    out = df.copy()
    out["contention"] = [_contention(int(C), int(B), int(n)) for C, B, n in zip(out["C"], out["B"], out["n"])]
    out["qos_level"] = out["qos"].map(_qos_level)
    out["mix"] = [_mix_name(str(k), int(n)) for k, n in zip(out["kinds_spec"], out["n"])]
    return out


def _heuristic_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Heuristic rows that ran on a mix whose optimum meets QoS."""
    keep = (
        df["algorithm"].isin(HEURISTICS)
        & (df["status"] == "ok")
        & df["optimum_feasible"].eq(True)
        & df["outcome"].isin(("ok", "qos_violated"))
    )
    return df[keep]


# ---------- gap vs characteristics ----------

def _spearman(x: pd.Series, y: pd.Series) -> float:
    if len(x) < 3 or x.nunique() < 2 or y.nunique() < 2:
        return float("nan")
    return float(x.rank().corr(y.rank()))


def correlations(df: pd.DataFrame, features: Sequence[str] = FEATURE_COLUMNS) -> pd.DataFrame:
    """Spearman correlation between gap and each metric, per heuristic (ok rows only).
    Positive: the heuristic falls further from the optimum as the metric grows."""
    rows = []
    ok = _heuristic_rows(df)
    ok = ok[ok["outcome"] == "ok"]
    for name in HEURISTICS:
        sub = ok[ok["algorithm"] == name]
        for feature in features:
            rows.append({
                "algorithm": name,
                "feature": feature,
                "mixes": len(sub),
                "spearman": _spearman(sub[feature], sub["gap"]),
            })
    return pd.DataFrame(rows, columns=["algorithm", "feature", "mixes", "spearman"])


def _terciles(values: pd.Series) -> pd.Series:
    # Ranking first keeps three equal-size bins even when values repeat.
    if len(values) < len(TERCILES):
        return pd.Series(pd.NA, index=values.index, dtype="object")
    return pd.qcut(values.rank(method="first"), len(TERCILES), labels=list(TERCILES)).astype(str)


def groups(df: pd.DataFrame, features: Sequence[str] = FEATURE_COLUMNS) -> pd.DataFrame:
    """Per metric tercile and heuristic: mean/median gap and share of QoS violations."""
    rows = []
    sub_all = _heuristic_rows(df)
    for name in HEURISTICS:
        sub = sub_all[sub_all["algorithm"] == name]
        for feature in features:
            levels = _terciles(sub[feature])
            for level in TERCILES:
                part = sub[levels == level]
                if part.empty:
                    continue
                gaps = part.loc[part["outcome"] == "ok", "gap"]
                rows.append({
                    "algorithm": name,
                    "feature": feature,
                    "level": level,
                    "feature_min": part[feature].min(),
                    "feature_max": part[feature].max(),
                    "mixes": len(part),
                    "gap_mean": gaps.mean(),
                    "gap_median": gaps.median(),
                    "qos_violated": float((part["outcome"] == "qos_violated").mean()),
                })
    return pd.DataFrame(rows, columns=[
        "algorithm", "feature", "level", "feature_min", "feature_max",
        "mixes", "gap_mean", "gap_median", "qos_violated",
    ])


# ---------- which method wins where ----------

def _winner(rows: pd.DataFrame) -> str:
    # Meeting QoS beats breaking it; then the higher objective score wins.
    feasible = rows[rows["feasible"].eq(True)]
    if feasible.empty:
        return "none"
    ranked = feasible.sort_values("score", ascending=False)
    best = ranked.iloc[0]
    if len(ranked) > 1:
        second = ranked.iloc[1]["score"]
        if best["score"] - second <= _TIE_TOL * max(1.0, abs(best["score"])):
            return "tie"
    return str(best["algorithm"])


def winners(df: pd.DataFrame) -> pd.DataFrame:
    """One row per mix with a feasible optimum: its scenario, features and best heuristic.
    winner is a heuristic name, "tie", or "none" (every heuristic broke QoS)."""
    sub = _heuristic_rows(df)
    info_cols = ["mix_id", *SCENARIO_DIMS, *FEATURE_COLUMNS]
    rows = []
    for mix, part in sub.groupby("mix_id", sort=False):
        info = part.iloc[0][info_cols].to_dict()
        info["winner"] = _winner(part)
        for name in HEURISTICS:
            hit = part.loc[part["algorithm"] == name, "gap"]
            info[f"gap_{name}"] = hit.iloc[0] if len(hit) else np.nan
        rows.append(info)
    columns = [*info_cols, "winner", *(f"gap_{h}" for h in HEURISTICS)]
    return pd.DataFrame(rows, columns=columns)


def win_rates(table: pd.DataFrame, dims: Sequence[str] = SCENARIO_DIMS) -> pd.DataFrame:
    """Share of mixes each outcome wins, per level of every scenario dimension."""
    outcomes = [*HEURISTICS, "tie", "none"]
    parts = []
    for dim in dims:
        if table.empty:
            break
        counts = pd.crosstab(table[dim], table["winner"]).reindex(columns=outcomes, fill_value=0)
        total = counts.sum(axis=1)
        share = counts.div(total, axis=0)
        part = share.add_prefix("share_")
        part.insert(0, "mixes", total)
        part.insert(0, "level", part.index.astype(str))
        part.insert(0, "dimension", dim)
        parts.append(part.reset_index(drop=True))
    columns = ["dimension", "level", "mixes", *(f"share_{o}" for o in outcomes)]
    if not parts:
        return pd.DataFrame(columns=columns)
    return pd.concat(parts, ignore_index=True)[columns]


# ---------- command line ----------

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EXP-6: gap vs program characteristics.")
    parser.add_argument("results", help="CSV written by cbp.experiments.runner / full_run")
    parser.add_argument("--out-dir", default="data", help="folder for the exp6_*.csv tables")
    args = parser.parse_args(argv)

    df = load(args.results)
    table = winners(df)
    tables = {
        "correlations": correlations(df),
        "groups": groups(df),
        "winners": table,
        "win_rates": win_rates(table),
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(out_dir / f"exp6_{name}.csv", index=False)

    with pd.option_context("display.width", 140, "display.max_columns", None,
                           "display.float_format", "{:.3f}".format):
        print("Spearman(gap, metric):")
        print(tables["correlations"].pivot(index="feature", columns="algorithm", values="spearman"))
        print("\nWin rates by scenario:")
        print(tables["win_rates"].to_string(index=False))
    print(f"\n{len(table)} mixes with a feasible optimum -> {out_dir}/exp6_*.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
