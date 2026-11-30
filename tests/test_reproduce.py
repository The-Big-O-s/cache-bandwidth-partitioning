import json
import shutil

import pandas as pd
import pytest

from cbp.experiments import metrics
from cbp.experiments.reproduce import content_hash, environment, main, reproduce


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """One quick reproduction shared by the tests that only read it."""
    root = tmp_path_factory.mktemp("repro")
    manifest = reproduce(root / "data", root / "figs", quick=True)
    return root, manifest


def _copy_csv(run, tmp_path):
    root, _ = run
    csv = tmp_path / "results.csv"
    shutil.copy(root / "data" / "results.csv", csv)
    return csv


def test_quick_reproduction_writes_every_artifact(run):
    root, manifest = run
    for name in ("results.csv", "results.config.json", "summary.csv", "manifest.json"):
        assert (root / "data" / name).exists(), name
    assert "gap_distribution.png" in manifest["figures"]
    assert all((root / "figs" / name).exists() for name in manifest["figures"])


def test_manifest_on_disk_matches_the_returned_one(run):
    root, manifest = run
    on_disk = json.loads((root / "data" / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk == manifest


def test_summary_is_the_metrics_summary_of_the_csv(run):
    root, _ = run
    summary = pd.read_csv(root / "data" / "summary.csv")
    assert list(summary.columns) == list(metrics.SUMMARY_COLUMNS)
    expected = metrics.summarize(metrics.add_gap(metrics.load_results(root / "data" / "results.csv")))
    assert list(summary["algorithm"]) == list(expected["algorithm"])


def test_manifest_records_the_environment(run):
    _, manifest = run
    env = manifest["environment"]
    now = environment()
    for key in ("git_commit", "python", "numpy", "pandas", "matplotlib"):
        assert env[key] == now[key], key
    assert env["python"] and env["numpy"] and env["pandas"]
    # Inside the repository the commit is a 40-character hash.
    if env["git_commit"] is not None:
        assert len(env["git_commit"]) == 40


def test_two_runs_give_the_same_content_hash(run, tmp_path):
    _, first = run
    second = reproduce(tmp_path / "data", tmp_path / "figs", quick=True)
    assert first["content_sha256"] == second["content_sha256"]


def test_content_hash_ignores_timing(run, tmp_path):
    csv = _copy_csv(run, tmp_path)
    original = content_hash(csv)
    df = pd.read_csv(csv)
    df["seconds"] = df["seconds"] * 2 + 1
    df.to_csv(csv, index=False)
    assert content_hash(csv) == original


def test_content_hash_detects_a_changed_result(run, tmp_path):
    csv = _copy_csv(run, tmp_path)
    original = content_hash(csv)
    df = pd.read_csv(csv)
    df.loc[0, "score"] = df.loc[0, "score"] + 1.0
    df.to_csv(csv, index=False)
    assert content_hash(csv) != original


def test_main_returns_zero_and_prints_the_summary(tmp_path, capsys):
    code = main(["--quick", "--data", str(tmp_path / "d"), "--figures", str(tmp_path / "f")])
    assert code == 0
    assert "quick sweep reproduced" in capsys.readouterr().out
