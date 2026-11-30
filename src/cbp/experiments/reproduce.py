"""EXP-8: one command reproduces every result: CSV, config, figures and a manifest.

    python -m cbp.experiments.reproduce            # full sweep -> data/, figures/
    python -m cbp.experiments.reproduce --quick    # tiny sweep, a few seconds
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from cbp.experiments.charts import build_all
from cbp.experiments.full_run import main as run_sweep

__all__ = ["content_hash", "reproduce", "main"]

# Timing is wall-clock and changes every run, so it is excluded from the hash.
TIMING_COLUMNS = ("seconds",)


def content_hash(csv_path: str | Path) -> str:
    """SHA-256 of the CSV content without timing columns. Equal across runs of the same configuration."""
    df = pd.read_csv(csv_path).drop(columns=list(TIMING_COLUMNS), errors="ignore")
    payload = df.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def reproduce(out_dir: str | Path = "data", fig_dir: str | Path = "figures", quick: bool = False) -> dict:
    out_dir = Path(out_dir)
    args = ["--out", str(out_dir / "results.csv"), "--quiet"]
    if quick:
        args.append("--quick")
    if run_sweep(args) != 0:
        raise RuntimeError("the experiment sweep failed")

    csv_path = out_dir / "results.csv"
    figures = build_all(csv_path, fig_dir)
    manifest = {
        "sweep": "quick" if quick else "full",
        "csv": csv_path.name,
        "content_sha256": content_hash(csv_path),
        "config": json.loads(csv_path.with_suffix(".config.json").read_text(encoding="utf-8")),
        "figures": sorted(p.name for p in figures),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce all experiment results.")
    parser.add_argument("--quick", action="store_true", help="tiny sweep for a fast check")
    parser.add_argument("--data", default="data", help="output folder for CSV, config and manifest")
    parser.add_argument("--figures", default="figures", help="output folder for figures")
    args = parser.parse_args(argv)

    manifest = reproduce(args.data, args.figures, quick=args.quick)
    print(
        f"{manifest['sweep']} sweep reproduced: {len(manifest['figures'])} figures, "
        f"content {manifest['content_sha256'][:12]} -> {args.data}/manifest.json"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())