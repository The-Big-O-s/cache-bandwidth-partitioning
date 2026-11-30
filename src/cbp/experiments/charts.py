"""EXP-7: charts module. One script builds every figure from the results CSV.
Usage:  python -m cbp.experiments.charts data/results.csv figures/

Loading and the gap come from cbp.experiments.metrics (EXP-2), so there is a
single definition of both. Only rows of methods that ran (status "ok") are drawn.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from cbp.experiments import metrics  # noqa: E402

# Column names of the EXP-1 CSV live only here.
COLS = {
    "mix": "mix_id",          # identifies the mix (same value for every method)
    "method": "algorithm",
    "n": "n",                 # number of apps
    "score": "score",         # value of the problem's objective (what the gap uses)
    "total": "total",
    "feasible": "feasible",   # True if QoS is met
    "seconds": "seconds",
}
HEURISTICS = ["greedy", "equal_split"]               # algorithm names compared with the optimum
CHARACTERISTICS = ["cache_sensitivity", "memory_intensity", "nonlinearity"]  # MOD-4


def only_ran(df: pd.DataFrame) -> pd.DataFrame:
    """Rows of methods that ran (status "ok"), with feasible as a plain bool."""
    out = df[df["status"] == "ok"].copy()
    out[COLS["feasible"]] = out[COLS["feasible"]].astype(bool)
    return out


def load_results(path) -> pd.DataFrame:
    """Read the runner's CSV and keep the rows that ran (skipped rows are dropped)."""
    df = metrics.load_results(path)
    missing = [c for c in COLS.values() if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in CSV: {missing}")
    return only_ran(df)


def plot_gap_distribution(df: pd.DataFrame, out_dir: Path) -> Path:
    me, f = COLS["method"], COLS["feasible"]
    methods = [h for h in HEURISTICS if h in set(df[me])]
    data, labels = [], []
    for h in methods:
        sub = df[df[me] == h]
        data.append(sub["gap"].dropna().to_numpy())
        labels.append(f"{h}\n(QoS violated: {int((~sub[f]).sum())})")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot(data, tick_labels=labels)
    ax.set_ylabel("gap = (optimum - heuristic) / optimum")
    ax.set_title("Gap distribution (feasible mixes only)")
    ax.grid(axis="y", alpha=0.3)
    path = out_dir / "gap_distribution.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_runtime(df: pd.DataFrame, out_dir: Path) -> Path:
    me, n, s = COLS["method"], COLS["n"], COLS["seconds"]
    fig, ax = plt.subplots(figsize=(6, 4))
    for method, sub in df.groupby(me):
        g = sub.groupby(n)[s].median().sort_index()
        ax.plot(g.index, g.values, marker="o", label=str(method))
    ax.set_xlabel("number of apps (n)")
    ax.set_ylabel("median time (s)")
    ax.set_yscale("log")
    ax.set_title("Runtime vs n")
    ax.legend()
    ax.grid(alpha=0.3)
    path = out_dir / "runtime.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_feasibility(df: pd.DataFrame, out_dir: Path) -> Path:
    """Share of mixes where each method meets QoS."""
    me, f = COLS["method"], COLS["feasible"]
    rate = df.groupby(me)[f].mean().astype(float).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(rate.index.astype(str), rate.to_numpy())
    ax.set_ylim(0, 1)
    ax.set_ylabel("share of mixes meeting QoS")
    ax.set_title("QoS feasibility by method")
    ax.grid(axis="y", alpha=0.3)
    path = out_dir / "feasibility.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_gap_vs_characteristic(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """One figure per MOD-4 characteristic present in the CSV."""
    me = COLS["method"]
    paths = []
    for trait in CHARACTERISTICS:
        if trait not in df.columns:
            print(f"[charts] no '{trait}' column: figure skipped")
            continue
        fig, ax = plt.subplots(figsize=(6, 4))
        for h in HEURISTICS:
            sub = df[(df[me] == h)].dropna(subset=["gap", trait])
            if len(sub):
                ax.scatter(sub[trait], sub["gap"], s=10, alpha=0.5, label=h)
        ax.set_xlabel(trait)
        ax.set_ylabel("gap")
        ax.set_title(f"Gap vs {trait}")
        ax.legend()
        ax.grid(alpha=0.3)
        path = out_dir / f"gap_vs_{trait}.png"
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
    return paths


def build_all(csv_path, out_dir) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = metrics.add_gap(load_results(csv_path))
    return [
        plot_gap_distribution(df, out_dir),
        plot_runtime(df, out_dir),
        plot_feasibility(df, out_dir),
        *plot_gap_vs_characteristic(df, out_dir),
    ]


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python -m cbp.experiments.charts <results.csv> <output_dir>")
    for p in build_all(sys.argv[1], sys.argv[2]):
        print("generated:", p)