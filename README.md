# Does Learned Rewiring Help Relational Deep Learning?

Code, protocols, per-seed results and report for an equal-budget, pre-registered test of learned graph rewiring on
[RelBench](https://relbench.stanford.edu) (rel-f1 and rel-trial, five tasks).

**Result.** Learned filtering, edge templates and atomic routes together do not significantly beat the plain schema-graph
baseline on any task, and are significantly worse on study-outcome (-0.034 AUROC, 10 of 10 seeds). The full report is
[`rewiring/paper/final_report/main.pdf`](rewiring/paper/final_report/main.pdf).

## Install

Python 3.12. Run from the repository root:

```bash
python -m venv .venv
.venv/bin/pip install "torch>=2.9" -r requirements.txt
.venv/bin/pip install -e rewiring/
```

On Windows use `.venv\Scripts\python.exe`. For an AMD GPU on Windows, install the ROCm wheels listed at the top of
`requirements.txt` instead of the PyPI `torch`. The PDF step needs [tectonic](https://tectonic-typesetting.github.io);
without it, only the tables and plots are rebuilt.

## Reproduce every result table and plot (one command, no GPU, under a minute)

```bash
cd rewiring
../.venv/bin/python scripts/reproduce_report.py
```

The script recomputes all statistics from the per-seed JSON files in `results/`, checks that they match the frozen reports,
writes the tables and plots to `paper/final_report/generated/`, and builds the PDF. It exits with an error if a statistic
differs. The numbers of the effective-resistance study are quoted in the text from `results/diagnostic/er/`
(`scripts/er_diagnostic.py`).

## Check the data layer against DuckDB

```bash
cd rewiring
../.venv/bin/python scripts/verify_duckdb.py --dataset rel-f1 --tasks driver-top3 driver-dnf driver-position
../.venv/bin/python scripts/verify_duckdb.py --dataset rel-trial --tasks study-outcome study-adverse
```

This regenerates the task labels with their SQL queries and compares the graph's edge counts with PK-FK joins. The data is
downloaded on first use.

## Repeat the training runs (GPU, days)

```bash
cd rewiring
../.venv/bin/python scripts/run_chain.py                                     # main experiment and edge scorer
../.venv/bin/python scripts/run_chain.py --config configs/chain/long_budget.yaml   # long-budget follow-up
```

On Windows, `rewiring\windows_run_all.bat` starts the first chain. Finished runs are skipped, so an interrupted chain resumes
with the same command. To repeat runs that are already in the repository, first move their result folders away. The chain
commits finished results locally. GPU results can differ slightly between hardware.

## Tests

```bash
cd rewiring && ../.venv/bin/python -m pytest tests
```

## Layout

| Path | Content |
|---|---|
| `rewiring/src/rewiring/` | package: sampler, gates and VIB, templates, routes, backbones, statistics |
| `rewiring/scripts/` | experiment drivers and analyses |
| `rewiring/configs/` | locked configurations |
| `rewiring/docs/` | pre-registered protocols (`structure_protocol.md`, `stage_b_protocol.md`, ...) and notes, in Turkish |
| `rewiring/results/` | per-seed results and generated reports |
| `rewiring/paper/final_report/` | report source and PDF |
| `legacy/` | earlier, closed experiment; not used in the report |
