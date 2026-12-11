# Agent guide

Important. Place experiments and intermediate versions in /dev, and use scripts/test once you find a decent solution to compare it with the best version.

## Setup and checks

Run commands from the repository root. Target the judge's **Python 3.12** and
**NumPy 2.2.6**; the current solver uses only NumPy and the standard library.
There is no package manifest, build step, configured linter, or CI workflow.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.2.6
```

`.venv/` is not currently ignored; keep it untracked. On Linux, the benchmark
uses `taskset` and `prlimit` (util-linux) for CPU affinity and memory limits.

```bash
# Syntax check (not a linter)
python -m py_compile solution.py scripts/*.py
# Infrastructure tests: corpus, scoring, subprocess/output protocol (10 tests)
python scripts/selftest.py
# Verify saved dataset hashes, witnesses and exact edge-case optima
python scripts/generate_datasets.py --check
# End-to-end smoke test; use -m because check_solver imports scripts.validate
QUBO_SEED=48400 python -m scripts.check_solver cloud/small.json solution.py
# Validate one saved JSON answer (not an entire JSON-lines stream)
python scripts/validate.py cloud/small.json cloud/small.solution.json
```

For solver changes, also run the benchmark (each subprocess gets up to 10 s):

```bash
python scripts/test.py DEV solution.py --suite edges --n 1 --m 1 --seed-start 48400
python scripts/test.py BASE08 base/BASE08_solution.py DEV solution.py --suite train --n 1 --m 1 --seed-start 48400
```

`--suite quick` is a smaller smoke suite; `--suite train` includes the three
public cloud cases. Increase `--n` only with spare CPU cores; `--m` adds seed
batches and `--repeats 3` matches judge-style repeats. Reports are JSON/Markdown
in ignored `results/`. Inspect validity, missing answers and stderr, not just
process exit status or score. Do not edit solver files during a benchmark.

## Layout

- `solution.py`: submission entry point, `PopulationCloudSolver`; instance
  preparation, greedy construction, QUBO/delta caches, local search and
  population annealing. Reads one JSON object from stdin.
- `rules.txt`: authoritative problem, submission and judge constraints.
  `README.md`: mathematical derivation and algorithm/version history (mostly
  Russian). Its introductory benchmark still uses an old baseline filename;
  use the actual `base/BASE*_solution.py` names.
- `base/`: historical `BASE*`/`POP*` solver snapshots with paired
  `*_description.txt` submission explanations; preserve existing versions.
- `scripts/test.py`: primary paired benchmark; `selftest.py`: unittest suite;
  `generate_datasets.py`: deterministic corpus generator; `validate.py`:
  independent feasibility/cost oracle; `check_solver.py`: one-instance runner.
  `test_solver.py` is the older public-cloud benchmark.
- `cloud/`: public inputs and a sample answer. `datasets/`: train, holdout,
  exact edges, manifest, witnesses and trap certificates; see its README.
- `dev/`: ignored experiments, profiling and diagnostic scripts; not required
  for the submitted solver. `results/` and `__pycache__/` are also ignored.

## Rules for changes

- Keep `solution.py` self-contained: one UTF-8 `.py` file, at most 128 KiB;
  no imports from this repository, network access, saved answers or witnesses.
  Judge limits: one CPU core, 512 MiB, 10 s including startup/model building.
  Keep BLAS thread limits set before importing NumPy and preserve time headroom.
- QUBO energy or its delta **must drive search**, not merely score an answer
  afterward. Keep the model explanation consistent with algorithm changes.
- Stdout is only complete `{"placement": {service_id: node_id, ...}}` JSON
  objects, one per line; flush improvements promptly. Diagnostics go to stderr.
  Limits: 256 lines, 128 KiB per line, 2 MiB total. Emit feasible placements only:
  allowed nodes, CPU/RAM capacities, distinct zones within each replica group.
- Use IDs from input, never positional assumptions. Count all repeated/reverse
  flows; self-loops and same-node traffic cost zero. Cost is used-node activation
  plus inter-node traffic. Check cached costs/deltas against full recomputation
  when changing move operators; proposals must not mutate state before commit.
- Preserve seed control (`QUBO_SEED`, with `SOLVER_SEED` fallback). Compare
  candidates on identical seeds and budgets; judge quality uses 1/3/10 s cuts,
  not just the final cost. Profiled runs are not clean performance comparisons.
- Tune on train; consult holdout only after selecting a candidate. Never feed
  `witnesses.json`/`traps.json` to the solver, alter public inputs, or regenerate
  holdout to improve results. Generator `--force` overwrites the corpus.
- Follow nearby Python style (four-space indentation, snake_case; existing
  Russian comments and phase tags). Avoid wholesale reformatting of hot loops,
  archived snapshots or compact scripts; keep unrelated local changes intact.
