#!/usr/bin/env python3
"""Benchmark cloud solvers with paired seeds, checkpoint metrics and CPU affinity.

Usage:
    python test_solver.py BASE solution.py GLM solution_glm.py
    python test_solver.py --n 8 --m 4 BASE solution.py GLM solution_glm.py

Each solver is launched N times concurrently. For medium and large, this batch is
repeated M times. The small dataset is run once (M=1) and used only as a validity
smoke test. The same seed schedule is used for every solver.

For paired stochastic runs, each solver receives its unique QUBO_SEED environment variable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import queue
import re
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

# The validator package is expected to be available from the project root.
_project_cwd = str(Path.cwd())
if _project_cwd not in sys.path:
    sys.path.insert(0, _project_cwd)

# Imported inside main after argument parsing so --help works outside the project.
VALIDATORS: dict[str, Any]
read_json: Any
unique_keys: Any

DATASETS = ("small", "medium", "large")
CHECKPOINTS = (0.25, 0.5, 1.0, 3.0, 10.0)
DEFAULT_N = 8
DEFAULT_M = 4
DEFAULT_TIME_LIMIT = 10.0
DEFAULT_CPU_RESERVE = 4
MAX_OUTPUT_BYTES = 2 * 1024 * 1024
MAX_OUTPUT_LINES = 256
MAX_LINE_BYTES = 128 * 1024
VALIDATION_ERRORS = (ValueError, KeyError, TypeError, RecursionError, UnicodeError)


def checkpoint_name(value: float) -> str:
    if value.is_integer():
        return f"Q{int(value)}"
    return f"Q{value:g}"


@dataclass
class RunResult:
    solver_id: str
    dataset: str
    batch: int
    replica: int
    seed: int
    cpu: int | None = None
    first_cost: int | float | None = None
    first_feasible_s: float | None = None
    best_at: dict[str, int | float | None] = field(
        default_factory=lambda: {checkpoint_name(q): None for q in CHECKPOINTS}
    )
    final_best: int | float | None = None
    improvements: int = 0
    improvements_per_s: float | None = None
    runtime_s: float = 0.0
    valid_candidates: int = 0
    invalid_candidates: int = 0
    timed_out: bool = False
    return_code: int | None = None
    first_problem: str | None = None
    launch_error: str | None = None


@dataclass
class ActiveRun:
    result: RunResult
    process: subprocess.Popen[bytes]
    start_at: float
    eof: bool = False
    finished: bool = False
    terminate_at: float | None = None
    ended_at: float | None = None


def _read_stdout(
    process: subprocess.Popen[bytes],
    run_index: int,
    events: queue.Queue[tuple[str, int, float, bytes | None]],
) -> None:
    """Drain stdout and forward only bytes accepted by the reference checker."""
    assert process.stdout is not None
    total_bytes = 0
    line_count = 0
    stop_parsing = False
    while True:
        line = process.stdout.readline()
        if not line:
            break
        arrived_at = time.monotonic()
        if stop_parsing:
            continue
        line_count += 1
        if line_count > MAX_OUTPUT_LINES or len(line) > MAX_LINE_BYTES:
            stop_parsing = True
            continue
        remaining = MAX_OUTPUT_BYTES - total_bytes
        if remaining <= 0:
            stop_parsing = True
            continue
        if len(line) > remaining:
            line = line[:remaining]
            stop_parsing = True
        total_bytes += len(line)
        events.put(("line", run_index, arrived_at, line))
    events.put(("eof", run_index, time.monotonic(), None))


def _write_stdin(process: subprocess.Popen[bytes], data: bytes) -> None:
    if process.stdin is None:
        return
    try:
        process.stdin.write(data)
        process.stdin.flush()
    except (BrokenPipeError, OSError):
        pass
    finally:
        try:
            process.stdin.close()
        except OSError:
            pass


def _available_cpus() -> list[int]:
    if hasattr(os, "sched_getaffinity"):
        try:
            return sorted(os.sched_getaffinity(0))
        except OSError:
            pass
    return []


def _parse_cpu_list(text: str) -> list[int]:
    values: list[int] = []
    for item in text.strip().split(","):
        if not item:
            continue
        if "-" in item:
            start, end = item.split("-", 1)
            values.extend(range(int(start), int(end) + 1))
        else:
            values.append(int(item))
    return values


def _prefer_distinct_cores(cpus: list[int]) -> list[int]:
    """Prefer one logical CPU per physical core before using SMT siblings."""
    allowed = set(cpus)
    groups: list[list[int]] = []
    seen: set[int] = set()
    for cpu in cpus:
        if cpu in seen:
            continue
        siblings = [cpu]
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        try:
            siblings = [x for x in _parse_cpu_list(topology.read_text()) if x in allowed]
        except (OSError, ValueError):
            pass
        group = sorted(set(siblings))
        if not group:
            group = [cpu]
        groups.append(group)
        seen.update(group)
    first_threads = [group[0] for group in groups]
    remaining = [cpu for group in groups for cpu in group[1:]]
    return first_threads + remaining


def _cpu_assignment(n: int, reserve: int, use_affinity: bool) -> list[int | None]:
    if not use_affinity or not hasattr(os, "sched_setaffinity"):
        return [None] * n
    cpus = _prefer_distinct_cores(_available_cpus())
    if not cpus or len(cpus) < n:
        # Let the OS balance processes when there are not enough distinct CPUs.
        return [None] * n
    # With 12 logical CPUs and reserve=4, the solver replicas use 8 CPUs.
    pool_size = max(1, len(cpus) - reserve) if len(cpus) > reserve else len(cpus)
    pool = cpus[:pool_size]
    if len(pool) < n:
        # Not enough CPUs after reserving the requested number: use all CPUs
        # rather than making several replicas contend for a tiny subset.
        pool = cpus
    return pool[:n]


def _pin_process(process: subprocess.Popen[bytes], cpu: int | None) -> bool:
    if cpu is None or not hasattr(os, "sched_setaffinity"):
        return False
    try:
        os.sched_setaffinity(process.pid, {cpu})
        return True
    except OSError:
        return False


def _parse_cost(line: bytes, instance: dict[str, Any], validator: Any) -> int | float:
    candidate = json.loads(line, object_pairs_hook=unique_keys)
    parts = validator(instance, candidate)
    cost = sum(parts.values())
    if not isinstance(cost, (int, float)) or not math.isfinite(cost):
        raise ValueError("validator returned a non-finite or non-numeric cost")
    return cost


def run_batch(
    *,
    solver_id: str,
    solver: Path,
    dataset: str,
    batch: int,
    n: int,
    seed_start: int,
    time_limit: float,
    instance: dict[str, Any],
    instance_bytes: bytes,
    validator: Any,
    cpus: list[int | None],
) -> list[RunResult]:
    """Run N replicas concurrently and return one record per seed."""
    events: queue.Queue[tuple[str, int, float, bytes | None]] = queue.Queue()
    active: list[ActiveRun] = []
    readers: list[threading.Thread] = []
    writers: list[threading.Thread] = []

    for replica in range(n):
        seed = seed_start + batch * n + replica
        env = os.environ.copy()
        env["QUBO_SEED"] = str(seed)
        # Also stabilizes hash-dependent iteration where relevant; it does not
        # seed random.Random() or NumPy unless the solver reads QUBO_SEED.
        env["PYTHONHASHSEED"] = str(seed)
        start_at = time.monotonic()
        result = RunResult(
            solver_id=solver_id,
            dataset=dataset,
            batch=batch,
            replica=replica,
            seed=seed,
            cpu=cpus[replica],
        )
        try:
            process = subprocess.Popen(
                [sys.executable, "-u", str(solver)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=None,
                bufsize=0,
                env=env,
            )
        except OSError as error:
            result.launch_error = str(error)
            result.runtime_s = max(0.0, time.monotonic() - start_at)
            active.append(ActiveRun(result, _dead_process(), start_at, eof=True, finished=True))
            continue

        if cpus[replica] is not None and not _pin_process(process, cpus[replica]):
            result.cpu = None
        item = ActiveRun(result=result, process=process, start_at=start_at)
        active.append(item)
        reader = threading.Thread(target=_read_stdout, args=(process, replica, events), daemon=True)
        writer = threading.Thread(target=_write_stdin, args=(process, instance_bytes), daemon=True)
        reader.start()
        writer.start()
        readers.append(reader)
        writers.append(writer)

    kill_after = 0.25
    while not all(item.finished for item in active):
        now = time.monotonic()
        for item in active:
            if item.finished:
                continue
            code = item.process.poll()
            if now >= item.start_at + time_limit and code is None and not item.result.timed_out:
                item.result.timed_out = True
                item.terminate_at = now
                try:
                    item.process.terminate()
                except OSError:
                    pass
            elif (
                item.result.timed_out
                and item.terminate_at is not None
                and now >= item.terminate_at + kill_after
                and code is None
            ):
                try:
                    item.process.kill()
                except OSError:
                    pass
            if item.eof and item.process.poll() is not None:
                item.finished = True
                item.ended_at = time.monotonic()

        if all(item.finished for item in active):
            break
        deadlines = [
            (item.terminate_at + kill_after if item.result.timed_out and item.terminate_at is not None
             else item.start_at + time_limit)
            for item in active if not item.finished
        ]
        wait_for = max(0.001, min(0.03, min(deadlines) - time.monotonic()))
        try:
            kind, run_index, arrived_at, line = events.get(timeout=wait_for)
        except queue.Empty:
            continue

        item = active[run_index]
        if kind == "eof":
            item.eof = True
            continue
        assert line is not None
        elapsed = arrived_at - item.start_at
        if elapsed < 0 or elapsed > time_limit:
            continue
        try:
            cost = _parse_cost(line, instance, validator)
            result = item.result
            result.valid_candidates += 1
            if result.first_cost is None:
                result.first_cost = cost
                result.first_feasible_s = elapsed
            if result.final_best is None or cost < result.final_best:
                if result.final_best is not None:
                    result.improvements += 1
                result.final_best = cost
            for checkpoint in CHECKPOINTS:
                if elapsed <= checkpoint:
                    name = checkpoint_name(checkpoint)
                    old = result.best_at[name]
                    if old is None or cost < old:
                        result.best_at[name] = cost
        except VALIDATION_ERRORS as error:
            item.result.invalid_candidates += 1
            if item.result.first_problem is None:
                item.result.first_problem = str(error)

    now = time.monotonic()
    for item in active:
        try:
            item.process.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            item.process.kill()
            item.process.wait()
        item.result.return_code = item.process.returncode
        ended_at = item.ended_at if item.ended_at is not None else time.monotonic()
        item.result.runtime_s = min(time_limit, max(0.0, ended_at - item.start_at))
        if item.result.runtime_s > 0:
            item.result.improvements_per_s = item.result.improvements / item.result.runtime_s

    for thread in readers + writers:
        thread.join(timeout=0.5)
    return [item.result for item in active]


def _dead_process() -> subprocess.Popen[bytes]:
    """Return a harmless already-exited placeholder for launch failures."""
    class DeadProcess:
        returncode = 127
        stdout = None
        stdin = None

        def poll(self) -> int:
            return 127

        def wait(self, timeout: float | None = None) -> int:
            return 127

    return DeadProcess()  # type: ignore[return-value]


def _stats(values: list[int | float | None]) -> tuple[float | None, float | None, float | None, int]:
    present = [float(v) for v in values if v is not None]
    if not present:
        return None, None, None, 0
    mean = statistics.mean(present)
    median = statistics.median(present)
    sd = statistics.stdev(present) if len(present) > 1 else 0.0
    return mean, median, sd, len(present)


def _fmt(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f}"


def _cost_stats(runs: list[RunResult], getter: Any) -> tuple[str, str, str]:
    mean, median, sd, count = _stats([getter(run) for run in runs])
    if not count:
        return "—", "—", "—"
    suffix = f" [{count}/{len(runs)}]"
    return _fmt(mean) + suffix, _fmt(median), _fmt(sd)


def _paired_wins(
    baseline: list[RunResult], candidate: list[RunResult], checkpoint: str
) -> tuple[int, int, int, int]:
    base_by_seed = {run.seed: run.best_at[checkpoint] for run in baseline}
    cand_by_seed = {run.seed: run.best_at[checkpoint] for run in candidate}
    wins = ties = losses = 0
    for seed in sorted(set(base_by_seed) & set(cand_by_seed)):
        a, b = base_by_seed[seed], cand_by_seed[seed]
        if a is None or b is None:
            continue
        if b < a:
            wins += 1
        elif b > a:
            losses += 1
        else:
            ties += 1
    return wins, ties, losses, wins + ties + losses


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def _small_validation_table(
    solver_ids: list[str], runs_by_solver: dict[str, list[RunResult]], n: int
) -> str:
    rows: list[list[str]] = []
    for metric, getter in (
        ("Valid runs", lambda rs: f"{sum(r.final_best is not None for r in rs)}/{n}"),
        ("Best cost", lambda rs: _fmt(min((float(r.final_best) for r in rs if r.final_best is not None), default=None))),
        ("Mean final cost", lambda rs: _fmt(_stats([r.final_best for r in rs])[0])),
    ):
        rows.append([metric] + [getter(runs_by_solver[sid]) for sid in solver_ids])
    return _md_table(["Validation metric", *solver_ids], rows)


def _dataset_table(
    solver_ids: list[str], runs_by_solver: dict[str, list[RunResult]], baseline_id: str
) -> str:
    rows: list[list[str]] = []

    def add_stats(metric: str, getter: Any) -> None:
        mean_row: list[str] = [f"{metric} mean"]
        median_row: list[str] = [f"{metric} median"]
        sd_row: list[str] = [f"{metric} SD"]
        for sid in solver_ids:
            mean, median, sd, count = _stats([getter(run) for run in runs_by_solver[sid]])
            suffix = f" [{count}/{len(runs_by_solver[sid])}]" if count else ""
            mean_row.append(_fmt(mean) + suffix)
            median_row.append(_fmt(median))
            sd_row.append(_fmt(sd))
        rows.extend([mean_row, median_row, sd_row])

    rows.append(["Valid runs"] + [
        f"{sum(run.final_best is not None for run in runs_by_solver[sid])}/{len(runs_by_solver[sid])}"
        for sid in solver_ids
    ])
    add_stats("Initial cost", lambda run: run.first_cost)
    add_stats("First feasible (s)", lambda run: run.first_feasible_s)
    for q in CHECKPOINTS:
        qname = checkpoint_name(q)
        add_stats(qname, lambda run, key=qname: run.best_at[key])
    add_stats("Improvements/s", lambda run: run.improvements_per_s)
    add_stats("Valid candidates/run", lambda run: run.valid_candidates)
    rows.append(["Overall best final cost"] + [
        _fmt(min((float(r.final_best) for r in runs_by_solver[sid] if r.final_best is not None), default=None))
        for sid in solver_ids
    ])
    rows.append(["Timeout runs"] + [
        str(sum(run.timed_out for run in runs_by_solver[sid])) for sid in solver_ids
    ])

    baseline = runs_by_solver[baseline_id]
    for q in CHECKPOINTS:
        qname = checkpoint_name(q)
        row = [f"{qname} wins/ties/losses vs {baseline_id}"]
        for sid in solver_ids:
            if sid == baseline_id:
                row.append("baseline")
            else:
                w, t, l, paired = _paired_wins(baseline, runs_by_solver[sid], qname)
                row.append(f"{w}/{t}/{l} ({paired} paired)")
        rows.append(row)

    return _md_table(["Metric", *solver_ids], rows)


def _load_cloud_instance(path: Path) -> tuple[dict[str, Any], bytes, Any]:
    instance = read_json(path)
    task = instance.get("task")
    if task != "cloud":
        raise ValueError(f"{path}: expected task='cloud', got {task!r}")
    if task not in VALIDATORS:
        raise ValueError(f"No validator registered for task {task!r}")
    data = path.read_bytes().removeprefix(b"\xef\xbb\xbf")
    return instance, data, VALIDATORS[task]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_id(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
        raise ValueError(f"invalid solver ID {value!r}; use letters, digits, '_' or '-'")
    return value


def _serialize_run(run: RunResult) -> dict[str, Any]:
    return asdict(run)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "solver_specs", nargs="+",
        help="alternating ID PATH pairs, e.g. BASE solution.py GLM solution_glm.py",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("cloud"))
    parser.add_argument("--n", type=int, default=DEFAULT_N,
                        help=f"parallel replicas per batch (default: {DEFAULT_N})")
    parser.add_argument("--m", type=int, default=DEFAULT_M,
                        help=f"sequential batches for medium/large (default: {DEFAULT_M})")
    parser.add_argument("--time-limit", type=float, default=DEFAULT_TIME_LIMIT)
    parser.add_argument("--seed-start", type=int, default=41000)
    parser.add_argument("--cpu-reserve", type=int, default=DEFAULT_CPU_RESERVE,
                        help=f"logical CPUs left for OS/other work (default: {DEFAULT_CPU_RESERVE})")
    parser.add_argument("--no-affinity", action="store_true")
    parser.add_argument("--result-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    try:
        from scripts.validate import VALIDATORS as _VALIDATORS, read_json as _read_json, unique_keys as _unique_keys
    except ImportError as error:
        parser.error(f"cannot import scripts.validate; run from the project root: {error}")
    globals()["VALIDATORS"] = _VALIDATORS
    globals()["read_json"] = _read_json
    globals()["unique_keys"] = _unique_keys

    if len(args.solver_specs) % 2:
        parser.error("provide ID PATH pairs: ID1 path1 ID2 path2 ...")
    if args.n < 1 or args.m < 1:
        parser.error("--n and --m must both be at least 1")
    if args.time_limit < max(CHECKPOINTS):
        parser.error("--time-limit must be at least 10 seconds to include Q10")
    if args.cpu_reserve < 0:
        parser.error("--cpu-reserve cannot be negative")

    solver_ids: list[str] = []
    solvers: dict[str, Path] = {}
    for i in range(0, len(args.solver_specs), 2):
        try:
            solver_id = _safe_id(args.solver_specs[i])
        except ValueError as error:
            parser.error(str(error))
        solver_path = Path(args.solver_specs[i + 1]).expanduser().resolve()
        if solver_id in solvers:
            parser.error(f"duplicate solver ID: {solver_id}")
        if not solver_path.is_file():
            parser.error(f"solver not found: {solver_path}")
        solver_ids.append(solver_id)
        solvers[solver_id] = solver_path

    result_dir: Path = args.result_dir
    result_dir.mkdir(parents=True, exist_ok=True)
    stem = "test_" + "_".join(solver_ids)
    report_path = result_dir / f"{stem}.md"
    raw_path = result_dir / f"{stem}.json"
    if report_path.exists() or raw_path.exists():
        suffix = datetime.now().strftime("%Y%m%d_%H%M%S")
        stem = f"{stem}_{suffix}"
        report_path = result_dir / f"{stem}.md"
        raw_path = result_dir / f"{stem}.json"

    available = _available_cpus()
    affinity_enabled = not args.no_affinity and bool(available) and hasattr(os, "sched_setaffinity")
    cpus = _cpu_assignment(args.n, args.cpu_reserve, affinity_enabled)
    if affinity_enabled and all(cpu is None for cpu in cpus):
        affinity_enabled = False

    print("Benchmark configuration")
    print(f"  N={args.n} parallel replicas; M={args.m} sequential batches for medium/large")
    print(f"  time limit={args.time_limit:g}s; seeds={args.seed_start}..{args.seed_start + args.m * args.n - 1}")
    print(f"  small: one batch (M=1), validation only")
    if affinity_enabled:
        assigned = [cpu for cpu in cpus if cpu is not None]
        print(f"  CPU affinity: pinned to {len(set(assigned))} distinct logical CPUs: {assigned}")
        if len(available) > len(set(assigned)):
            print(f"  CPUs left outside solver affinity: {len(available) - len(set(assigned))}")
    else:
        print("  CPU affinity: unavailable/disabled; replicas share the OS-allowed CPU set")
    print(f"  baseline for paired wins: {solver_ids[0]}")
    print("  Note: paired seeds are effective because every solver receives QUBO_SEED.")

    # Load all inputs before starting long benchmark runs.
    loaded: dict[str, tuple[dict[str, Any], bytes, Any]] = {}
    for dataset in DATASETS:
        path = args.data_dir / f"{dataset}.json"
        try:
            loaded[dataset] = _load_cloud_instance(path)
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"ERROR: {error}", file=sys.stderr)
            return 2

    results: dict[str, dict[str, list[RunResult]]] = {
        ds: {sid: [] for sid in solver_ids} for ds in DATASETS
    }

    # Small is intentionally one batch only and used as a validity check.
    print("\n[SMALL] validation batch (one batch only)", flush=True)
    instance, instance_bytes, validator = loaded["small"]
    for solver_id in solver_ids:
        print(f"  {solver_id}: launching {args.n} replicas", flush=True)
        batch_runs = run_batch(
            solver_id=solver_id, solver=solvers[solver_id], dataset="small", batch=0,
            n=args.n, seed_start=args.seed_start, time_limit=args.time_limit,
            instance=instance, instance_bytes=instance_bytes, validator=validator,
            cpus=cpus,
        )
        results["small"][solver_id].extend(batch_runs)

    # Medium and large use M batches. Rotate solver order each batch to reduce
    # systematic bias from machine warm-up, temperature and background load.
    for dataset in ("medium", "large"):
        instance, instance_bytes, validator = loaded[dataset]
        for batch in range(args.m):
            offset = batch % len(solver_ids)
            order = solver_ids[offset:] + solver_ids[:offset]
            print(f"\n[{dataset.upper()}] batch {batch + 1}/{args.m}", flush=True)
            for solver_id in order:
                seed_lo = args.seed_start + batch * args.n
                seed_hi = seed_lo + args.n - 1
                print(f"  {solver_id}: {args.n} replicas, seeds {seed_lo}..{seed_hi}", flush=True)
                batch_runs = run_batch(
                    solver_id=solver_id, solver=solvers[solver_id], dataset=dataset,
                    batch=batch, n=args.n, seed_start=args.seed_start,
                    time_limit=args.time_limit, instance=instance,
                    instance_bytes=instance_bytes, validator=validator,
                    cpus=cpus,
                )
                results[dataset][solver_id].extend(batch_runs)

    lines: list[str] = []
    lines.append("# Cloud solver benchmark")
    lines.append("")
    lines.append(f"- Generated: {datetime.now().astimezone().isoformat(timespec='seconds')}")
    lines.append(f"- N: {args.n} parallel replicas per batch")
    lines.append(f"- M: {args.m} sequential batches for medium/large; small uses M=1")
    lines.append(f"- Time limit: {args.time_limit:g}s per run")
    lines.append(f"- Seed schedule: {args.seed_start} + batch × N + replica; seed env: `QUBO_SEED`")
    lines.append(f"- Baseline for paired wins: `{solver_ids[0]}`")
    if affinity_enabled:
        lines.append(f"- CPU affinity: replicas pinned to distinct logical CPUs {cpus}")
        lines.append(f"- CPU reserve target: {args.cpu_reserve} logical CPUs when available")
    else:
        lines.append("- CPU affinity: disabled or unavailable")
    lines.append("")
    lines.append("Metric definitions: Initial cost is the first valid candidate emitted by the solver, not necessarily its private in-memory initial placement. First feasible time is the arrival time of that first valid candidate. Q checkpoints are best valid costs emitted up to the checkpoint. Improvements/s counts strict new-best updates after the first valid candidate divided by run duration. SD is sample standard deviation. Paired W/T/L compares identical seeds against the first solver listed.")
    lines.append("")

    lines.append("## SMALL — validation only (one batch)")
    lines.append("")
    lines.append(_small_validation_table(solver_ids, results["small"], args.n))
    lines.append("")

    for dataset in ("medium", "large"):
        lines.append(f"## {dataset.upper()} — {args.m} batches × {args.n} replicas")
        lines.append("")
        lines.append(_dataset_table(solver_ids, results[dataset], solver_ids[0]))
        lines.append("")

    # Include implementation identity so a report can be tied to exact source files.
    lines.append("## Solver files")
    lines.append("")
    lines.append(_md_table(
        ["ID", "Path", "SHA-256"],
        [[sid, str(solvers[sid]), _sha256(solvers[sid])] for sid in solver_ids],
    ))
    lines.append("")
    report_text = "\n".join(lines)
    report_path.write_text(report_text, encoding="utf-8")

    raw = {
        "configuration": {
            "n": args.n, "m": args.m, "time_limit_s": args.time_limit,
            "seed_start": args.seed_start, "seed_env": "QUBO_SEED",
            "cpu_reserve": args.cpu_reserve, "cpus": cpus,
            "baseline_id": solver_ids[0],
            "solvers": {sid: {"path": str(solvers[sid]), "sha256": _sha256(solvers[sid])}
                        for sid in solver_ids},
        },
        "results": {
            dataset: {sid: [_serialize_run(run) for run in runs]
                      for sid, runs in results[dataset].items()}
            for dataset in DATASETS
        },
    }
    raw_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + report_text)
    print(f"\nSaved report: {report_path}")
    print(f"Saved raw run data: {raw_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
