# CBP: Cache & Bandwidth Partitioning

**Live app:** https://cbpartitioning.streamlit.app

Several programs share a processor's last-level cache and its memory bandwidth.
CBP models how each program's performance depends on how much of each resource
it gets. It then compares algorithms that split a fixed budget of cache units (`C`)
and bandwidth units (`B`) among `n` programs. The goal is to maximize total
throughput or worst-case (fair) performance, optionally with a minimum
quality-of-service (QoS) level for every program.

The project includes:

- a synthetic **workload and performance model**,
- four **allocation algorithms**: exact, dynamic programming, greedy and equal split,
- an **experiment pipeline** that measures how far each heuristic is from the optimum and how long each one takes,
- a **Streamlit app** for exploring single problems and viewing the experiment results.

## The model

**Workloads** (`cbp.model.workload`). Each program has a miss-rate curve: a
sigmoid that falls from 1.0 (no cache) toward a `floor`. It also has a memory
intensity (accesses per thousand instructions) and a base CPI. There are four
profiles, and each one's parameters are drawn at random within fixed ranges:

| Profile       | Behaviour                                                   |
|---------------|-------------------------------------------------------------|
| `cliff`       | no gain until the working set fits, then a sharp drop       |
| `diminishing` | nearly all of the benefit comes from the first few units    |
| `gradual`     | improves slowly, close to linearly                          |
| `streaming`   | barely benefits from cache and uses a lot of bandwidth      |

`make_mix(n, seed, kinds)` builds a reproducible group of programs: the same seed
always gives the same mix.

**Performance** (`cbp.model.performance`). A program's IPC is the lower of two
limits. The compute limit is `1 / (base_cpi + misses_per_instr * miss_penalty)`.
The bandwidth limit is `b * bw_unit / (misses_per_instr * bytes_per_miss)`.
Normalized performance is IPC divided by the program's best possible IPC.

**Problem** (`cbp.model.problem`). A `Problem` holds the workloads, `C`, `B`, an
objective (`"sum"` or `"worst"`) and optional per-program QoS thresholds in
`[0, 1]`. Every program must get at least one unit of each resource, and both
budgets must be used in full.

**Characterization** (`cbp.model.characterization`). Four per-workload metrics
are used to explain where heuristics fail: cache sensitivity, memory intensity,
nonlinearity and nonconvexity.

## Algorithms

| Name          | Module                         | Optimal | Cost                              |
|---------------|--------------------------------|---------|-----------------------------------|
| `exact`       | `cbp.algorithms.exact`         | yes     | `O(n · C(C-1,n-1) · C(B-1,n-1))`  |
| `dp`          | `cbp.algorithms.dp`            | yes     | `Θ(n · C² · B²)`                  |
| `greedy`      | `cbp.algorithms.greedy`        | no      | `O(n² · (C + B − 2n))`            |
| `equal_split` | `cbp.algorithms.equal_split`   | no      | `O(n)`                            |

- **exact**: brute force over every allocation; only practical for small instances.
- **dp**: a dynamic program over `(app, cache used, bandwidth used)`. It is the reference optimum in the experiments.
- **greedy**: hands out one unit at a time by marginal utility, in two phases. Phase 1 raises every program to its QoS threshold; phase 2 spends what is left on the objective.
- **equal_split**: the baseline, which gives every program the same share.

Every algorithm takes a `Problem` and returns a `Result`. The result holds the
allocation, the per-program performance, the score, QoS feasibility, the number
of evaluations and the runtime.

```python
from cbp.model.problem import Problem
from cbp.model.workload import make_mix
from cbp.algorithms import dp, greedy

problem = Problem(workloads=make_mix(4, seed=0), C=16, B=16, qos=(0.3,) * 4)
best = dp(problem)
approx = greedy(problem)
print(best.allocation, best.score)
print(approx.allocation, approx.score, approx.feasible)
```

## Getting started

Developed and tested on Python 3.14. `requirements.txt` pins the exact library
versions the project was finished with, so the deployed app keeps working.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

The package is not installed, so `src/` has to be on the import path. `pytest`
adds it automatically. For `python -m` commands, set `PYTHONPATH`:

```bash
export PYTHONPATH=src          # PowerShell: $env:PYTHONPATH = "src"
```

### Tests

```bash
pytest
```

## Experiments

All experiment code lives in `cbp.experiments`. Outputs go to `data/` and
`figures/`. `data/results.csv` is committed so the app's results page has data
to show; every other generated file (`figures/`, `data/manifest.json`,
`data/*.config.json`) is git-ignored because it is regenerated.

### One-command reproduction

```bash
python -m cbp.experiments.reproduce           # full sweep
python -m cbp.experiments.reproduce --quick   # tiny sweep, a few seconds
```

This runs the full sweep and writes:

- `data/results.csv`: one row per (mix, algorithm)
- `data/results.config.json`: the sweep levels actually used
- `data/summary.csv`: the gap and feasibility summary for each method
- `data/manifest.json`: a SHA-256 hash of the results (timing columns excluded), plus the git commit and library versions
- `figures/*.png`: the gap distribution, runtime, feasibility, and gap vs. each characteristic

If a later run gives a different hash, the `environment` block in the manifest
shows whether the code or the libraries changed.

### Individual steps

| Step | Command | What it does |
|------|---------|--------------|
| EXP-1 | `python -m cbp.experiments.runner --out data/results.csv` | Runs every method on a list of mixes (`--mixes file.json`) |
| EXP-2 | `python -m cbp.experiments.metrics data/results.csv --summary data/summary.csv` | Gap to the optimum, `(opt − score) / opt`, and QoS outcomes |
| EXP-3 | `python -m cbp.experiments.scaling` | Runtime vs. `n`, `C` and `B`, compared with the theoretical growth (brute force has a time limit) |
| EXP-4 | `cbp.experiments.sweeps` | Sweep definitions: contention (`high`/`medium`/`low`), QoS levels (`none`/`0.3`/`0.5`), objectives and mix groups |
| EXP-5 | `python -m cbp.experiments.full_run [--quick]` | Runs every sweep point |
| EXP-6 | `python -m cbp.experiments.gap_analysis data/results.csv` | Gap vs. program characteristics, and win rates by scenario (`data/exp6_*.csv`) |
| EXP-7 | `python -m cbp.experiments.charts data/results.csv figures` | Builds the figures from the results CSV |
| EXP-8 | `python -m cbp.experiments.reproduce` | Runs EXP-5, the EXP-2 summary and EXP-7 in one command (EXP-3 and EXP-6 are run separately) |

A gap is only reported when it is meaningful. Each row gets an `outcome`: `ok`,
`qos_violated`, `qos_impossible`, `skipped` or `no_reference`. Only `ok` rows are
averaged.

## Interactive app

```bash
streamlit run app/streamlit_app.py
```

- **Main page**: choose `n`, the seed, `C`, `B`, QoS and the program types. It shows the miss-rate curves and compares the algorithms side by side. Brute force is only run when the instance is small.
- **Results page**: loads `data/results.csv` (or an uploaded CSV) and shows the experiment charts and tables, which can be filtered by scenario.

## Project layout

```
app/                    Streamlit app (main page + pages/results.py)
src/cbp/model/          workloads, performance model, problem, characterization
src/cbp/algorithms/     exact, dp, greedy, equal_split, registry
src/cbp/experiments/    runner, metrics, sweeps, full_run, scaling,
                        gap_analysis, charts, reproduce
tests/                  pytest suite
data/                   results.csv (committed) and other generated outputs
figures/                generated figures (git-ignored)
```

## License

MIT. See [LICENSE](LICENSE).
