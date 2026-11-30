import json

import pandas as pd

from cbp.experiments.reproduce import content_hash, main, reproduce


def test_quick_reproduction_writes_every_artifact(tmp_path):
    manifest = reproduce(tmp_path / "data", tmp_path / "figs", quick=True)
    assert (tmp_path / "data" / "results.csv").exists()
    assert (tmp_path / "data" / "results.config.json").exists()
    assert (tmp_path / "data" / "manifest.json").exists()
    assert "gap_distribution.png" in manifest["figures"]
    assert (tmp_path / "figs" / "gap_distribution.png").exists()


def test_manifest_on_disk_matches_the_returned_one(tmp_path):
    manifest = reproduce(tmp_path / "data", tmp_path / "figs", quick=True)
    on_disk = json.loads((tmp_path / "data" / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk == manifest


def test_two_runs_give_the_same_content_hash(tmp_path):
    a = reproduce(tmp_path / "a", tmp_path / "fa", quick=True)
    b = reproduce(tmp_path / "b", tmp_path / "fb", quick=True)
    assert a["content_sha256"] == b["content_sha256"]


def test_content_hash_ignores_timing(tmp_path):
    reproduce(tmp_path / "data", tmp_path / "figs", quick=True)
    csv = tmp_path / "data" / "results.csv"
    original = content_hash(csv)

    df = pd.read_csv(csv)
    df["seconds"] = df["seconds"] * 2 + 1
    df.to_csv(csv, index=False)
    assert content_hash(csv) == original


def test_content_hash_detects_a_changed_result(tmp_path):
    reproduce(tmp_path / "data", tmp_path / "figs", quick=True)
    csv = tmp_path / "data" / "results.csv"
    original = content_hash(csv)

    df = pd.read_csv(csv)
    df.loc[0, "score"] = df.loc[0, "score"] + 1.0
    df.to_csv(csv, index=False)
    assert content_hash(csv) != original


def test_main_returns_zero_and_prints_the_summary(tmp_path, capsys):
    code = main(["--quick", "--data", str(tmp_path / "d"), "--figures", str(tmp_path / "f")])
    assert code == 0
    assert "quick sweep reproduced" in capsys.readouterr().out