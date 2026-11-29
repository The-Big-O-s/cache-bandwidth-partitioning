"""Tests for EXP-1: experiment runner to CSV."""
import csv
import json

import numpy as np
import pytest

from cbp.experiments.runner import (
    ALGORITHMS,
    CSV_COLUMNS,
    MixSpec,
    default_mixes,
    exact_evaluations,
    load_mixes,
    main,
    run_experiments,
    run_mix,
    write_csv,
)
from cbp.model.performance import DEFAULT_PARAMS, PerfParams

TOL = 1e-9
# Small enough that brute force takes a few milliseconds.
SMALL = dict(n=3, C=6, B=5)


def _spec(**overrides):
    values = dict(seed=1, **SMALL)
    values.update(overrides)
    return MixSpec(**values)


def _rows_without_time(rows):
    return [{k: v for k, v in row.items() if k != "seconds"} for row in rows]


# ---------- one mix, every method ----------

def test_run_mix_gives_one_row_per_method_with_every_column():
    rows = run_mix(_spec(), "m0")
    assert [r["algorithm"] for r in rows] == list(ALGORITHMS)
    for row in rows:
        assert set(row) == set(CSV_COLUMNS)
        assert row["status"] == "ok"
        assert row["mix_id"] == "m0"


def test_rows_record_parameters_and_seed():
    row = run_mix(_spec(seed=7, objective="worst", qos=0.3))[0]
    assert row["seed"] == 7
    assert (row["n"], row["C"], row["B"]) == (3, 6, 5)
    assert row["objective"] == "worst"
    assert row["qos"] == "0.3|0.3|0.3"
    assert row["miss_penalty"] == DEFAULT_PARAMS.miss_penalty
    assert row["bytes_per_miss"] == DEFAULT_PARAMS.bytes_per_miss
    assert row["bw_unit"] == DEFAULT_PARAMS.bw_unit
    assert len(row["kinds"].split("|")) == 3


def test_no_qos_is_an_empty_cell():
    assert run_mix(_spec())[0]["qos"] == ""


def test_custom_model_params_are_recorded():
    row = run_mix(_spec(params=PerfParams(miss_penalty=150.0)))[0]
    assert row["miss_penalty"] == 150.0


def test_kinds_spec_text():
    assert run_mix(_spec())[0]["kinds_spec"] == "random"
    assert run_mix(_spec(kinds=["cliff", "streaming", "cliff"]))[0]["kinds_spec"] == "cliff|streaming|cliff"
    row = run_mix(_spec(kinds={"cliff": 2, "streaming": 1}))[0]
    assert row["kinds_spec"] == "cliff:2|streaming:1"
    assert sorted(row["kinds"].split("|")) == ["cliff", "cliff", "streaming"]


def test_result_columns_are_filled_and_consistent():
    for row in run_mix(_spec(qos=0.2)):
        assert isinstance(row["feasible"], bool)
        assert row["seconds"] >= 0
        assert row["evaluated"] >= 1
        caches = [int(x) for x in row["cache"].split("|")]
        bands = [int(x) for x in row["bandwidth"].split("|")]
        assert len(caches) == len(bands) == 3
        assert sum(caches) <= 6 and sum(bands) <= 5


def test_exact_is_at_least_as_good_as_every_other_method():
    rows = {r["algorithm"]: r for r in run_mix(_spec(seed=4))}  # no QoS: all feasible
    for name, row in rows.items():
        assert rows["exact"]["score"] >= row["score"] - TOL, name


def test_exact_evaluation_count_matches_the_brute_force():
    spec = _spec()
    rows = {r["algorithm"]: r for r in run_mix(spec)}
    assert rows["exact"]["evaluated"] == exact_evaluations(spec.problem()) == 60


# ---------- skipping the brute force ----------

def test_exact_is_skipped_above_the_limit():
    rows = {r["algorithm"]: r for r in run_mix(_spec(), exact_limit=1)}
    skipped = rows["exact"]
    assert skipped["status"] == "skipped"
    assert all(skipped[col] == "" for col in ("score", "total", "feasible", "evaluated", "seconds", "cache", "bandwidth"))
    assert skipped["seed"] == 1 and skipped["algorithm"] == "exact"
    assert all(rows[name]["status"] == "ok" for name in rows if name != "exact")


# ---------- many mixes ----------

def test_run_experiments_covers_every_mix_and_method():
    mixes = [_spec(seed=s) for s in range(3)]
    rows = run_experiments(mixes)
    assert len(rows) == 3 * len(ALGORITHMS)
    assert [r["mix_id"] for r in rows[:: len(ALGORITHMS)]] == ["mix0", "mix1", "mix2"]
    assert [r["seed"] for r in rows[:: len(ALGORITHMS)]] == [0, 1, 2]


def test_mix_id_from_spec_is_kept():
    rows = run_experiments([_spec(mix_id="contention-low")])
    assert {r["mix_id"] for r in rows} == {"contention-low"}


def test_same_specs_give_the_same_rows():
    mixes = [_spec(seed=s, qos=0.2) for s in range(2)]
    assert _rows_without_time(run_experiments(mixes)) == _rows_without_time(run_experiments(mixes))


def test_different_seeds_give_different_problems():
    a = run_mix(_spec(seed=1))[0]
    b = run_mix(_spec(seed=2))[0]
    assert (a["kinds"], a["score"]) != (b["kinds"], b["score"])


def test_a_subset_of_methods_can_be_run():
    subset = {k: ALGORITHMS[k] for k in ("equal_split", "greedy")}
    rows = run_experiments([_spec()], subset)
    assert [r["algorithm"] for r in rows] == ["equal_split", "greedy"]


def test_default_mixes_are_valid_problems():
    mixes = default_mixes()
    assert len(mixes) >= 1
    for spec in mixes:
        assert spec.problem().n == spec.n


# ---------- MixSpec ----------

def test_mixspec_from_dict_and_validation():
    spec = MixSpec.from_dict({"seed": 3, "n": 3, "C": 6, "B": 5, "params": {"miss_penalty": 120.0}})
    assert spec.params.miss_penalty == 120.0
    with pytest.raises(ValueError):
        MixSpec.from_dict({"seed": 3, "n": 3, "C": 6})  # missing B
    with pytest.raises(ValueError):
        MixSpec.from_dict({"seed": 3, "n": 3, "C": 6, "B": 5, "colour": "red"})
    with pytest.raises(ValueError):
        MixSpec(seed=1.5, n=3, C=6, B=5)
    with pytest.raises(ValueError):
        MixSpec(seed=True, n=3, C=6, B=5)
    assert MixSpec(seed=np.int64(3), n=3, C=6, B=5).seed == 3
    # Invalid mixes fail when loaded, not halfway through a sweep.
    with pytest.raises(ValueError):
        MixSpec.from_dict({"seed": 3, "n": 5, "C": 3, "B": 5})  # C < n
    with pytest.raises(ValueError):
        MixSpec.from_dict({"seed": 3, "n": 3, "C": 6, "B": 5, "objective": "max"})
    with pytest.raises(ValueError):
        MixSpec.from_dict({"seed": 3, "n": 3, "C": 6, "B": 5, "params": {"nope": 1}})


# ---------- CSV and command line ----------

def test_write_csv_round_trip(tmp_path):
    rows = run_experiments([_spec(seed=s) for s in range(2)])
    path = write_csv(rows, tmp_path / "nested" / "results.csv")
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        read = list(reader)
        assert tuple(reader.fieldnames) == CSV_COLUMNS
    assert len(read) == len(rows) == 2 * len(ALGORITHMS)
    assert read[0]["algorithm"] == "equal_split"
    assert float(read[0]["score"]) == pytest.approx(rows[0]["score"])
    assert read[0]["feasible"] in ("True", "False")


def test_load_mixes_reads_a_json_list(tmp_path):
    path = tmp_path / "mixes.json"
    path.write_text(json.dumps([
        {"seed": 1, "n": 3, "C": 6, "B": 5},
        {"seed": 2, "n": 3, "C": 6, "B": 5, "qos": 0.2, "objective": "worst",
         "kinds": {"cliff": 2, "streaming": 1}, "mix_id": "second"},
    ]))
    mixes = load_mixes(path)
    assert [m.seed for m in mixes] == [1, 2]
    assert mixes[1].objective == "worst" and mixes[1].mix_id == "second"
    path.write_text(json.dumps({"seed": 1}))
    with pytest.raises(ValueError):
        load_mixes(path)


def test_one_command_runs_everything(tmp_path):
    mixes = tmp_path / "mixes.json"
    mixes.write_text(json.dumps([
        {"seed": 1, "n": 3, "C": 6, "B": 5},
        {"seed": 2, "n": 3, "C": 6, "B": 5, "qos": 0.2},
    ]))
    out = tmp_path / "out" / "results.csv"
    assert main(["--mixes", str(mixes), "--out", str(out)]) == 0
    with out.open(newline="", encoding="utf-8") as f:
        read = list(csv.DictReader(f))
    assert len(read) == 2 * len(ALGORITHMS)
    assert {r["algorithm"] for r in read} == set(ALGORITHMS)


def test_command_line_options(tmp_path):
    mixes = tmp_path / "mixes.json"
    mixes.write_text(json.dumps([{"seed": 1, "n": 3, "C": 6, "B": 5}]))
    out = tmp_path / "results.csv"
    assert main(["--mixes", str(mixes), "--out", str(out), "--algorithms", "equal_split", "dp"]) == 0
    with out.open(newline="", encoding="utf-8") as f:
        assert [r["algorithm"] for r in csv.DictReader(f)] == ["equal_split", "dp"]

    assert main(["--mixes", str(mixes), "--out", str(out), "--exact-limit", "1"]) == 0
    with out.open(newline="", encoding="utf-8") as f:
        statuses = {r["algorithm"]: r["status"] for r in csv.DictReader(f)}
    assert statuses["exact"] == "skipped" and statuses["dp"] == "ok"

    with pytest.raises(SystemExit):
        main(["--algorithms", "nope"])
