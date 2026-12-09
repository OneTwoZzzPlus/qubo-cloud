#!/usr/bin/env python3
"""Compare solver files on the synthetic stress suite.

Usage:
    python stress.py BASE04 path/to/base04.py BASE05 path/to/base05.py
    python stress.py --seeds 41000 41001 --timeout 12 BASE04 a.py BASE05 b.py

Solver arguments are alternating ID/PATH pairs, just like test_solver.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

from stresslib import build_summary, run_solver_once, validate_dataset_tree

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "datasets"
DEFAULT_SEEDS = [41000]
DEFAULT_TIMEOUT = 11.5


def safe_id(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
        raise ValueError(f"invalid solver ID {value!r}; use letters, digits, '_' or '-'")
    return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    esc = lambda value: str(value).replace("|", "\\|").replace("\n", " ")
    lines = ["| " + " | ".join(map(esc, headers)) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    lines.extend("| " + " | ".join(esc(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def render_report(
    summary: dict[str, Any],
    rows: list[dict[str, Any]],
    cases: list[dict[str, Any]],
    solver_ids: list[str],
    solver_paths: dict[str, Path],
    seeds: list[int],
    timeout: float,
) -> str:
    feasible = [case for case in cases if case["expected_feasible"]]
    infeasible = [case for case in cases if not case["expected_feasible"]]
    lines = [
        "# Stress benchmark",
        "",
        f"- Generated: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"- Solvers: {', '.join(f'`{sid}`' for sid in solver_ids)}",
        f"- Seeds: {', '.join(map(str, seeds))}",
        f"- External time limit: {timeout:g}s per solver/case/seed",
        f"- Feasible cases: {len(feasible)}; infeasible diagnostics: {len(infeasible)}",
        "- Each feasible case has equal weight in the case-relative comparison.",
        "",
        "## Overall results",
        "",
    ]

    overall_rows: list[list[str]] = []
    for sid in solver_ids:
        metrics = summary["solvers"].get(sid, {})
        overall_rows.append([
            sid,
            f"{metrics.get('valid_solution_runs', 0)} / {len(feasible) * len(seeds)}",
            fmt(metrics.get("valid_solution_rate"), 1),
            fmt(metrics.get("mean_runtime_s")),
            fmt(metrics.get("mean_cost_successful_runs")),
            fmt(metrics.get("mean_case_relative_ratio_to_best_tested"), 5),
            fmt(metrics.get("worst_case_relative_ratio_to_best_tested"), 5),
        ])
    lines.append(md_table(
        ["Solver", "Valid runs", "Valid rate", "Mean runtime, s", "Mean cost on valid runs",
         "Mean case ratio", "Worst case ratio"],
        overall_rows,
    ))
    lines += [
        "",
        "`Mean case ratio` is computed per feasible case against the best mean cost among the solvers in this run, then averaged across cases. Values closer to 1 are better. It is not the hidden judge score.",
        "",
        "## Feasible cases",
        "",
    ]

    case_rows: list[list[str]] = []
    for case in feasible:
        name = case["name"]
        row = [name]
        for sid in solver_ids:
            subset = [r for r in rows if r["case"] == name and r["solver"] == sid]
            valid = [r for r in subset if r["best_cost"] is not None]
            runtime_mean = sum(r["runtime_s"] for r in subset) / len(subset) if subset else None
            cost_mean = sum(r["best_cost"] for r in valid) / len(valid) if valid else None
            row.extend([
                f"{len(valid)}/{len(subset)}",
                fmt(cost_mean),
                fmt(runtime_mean),
            ])
        case_rows.append(row)
    headers = ["Case"]
    for sid in solver_ids:
        headers += [f"{sid} valid", f"{sid} mean cost", f"{sid} mean s"]
    lines.append(md_table(headers, case_rows))

    if infeasible:
        lines += ["", "## Infeasible diagnostics", "",
                  "These cases are deliberately impossible and are excluded from the quality score.", ""]
        diag_rows: list[list[str]] = []
        for case in infeasible:
            row = [case["name"]]
            for sid in solver_ids:
                subset = [r for r in rows if r["case"] == case["name"] and r["solver"] == sid]
                unexpected = sum(r["status"] == "UNEXPECTED_VALID" for r in subset)
                row.append(f"{unexpected} unexpected valid / {len(subset)} runs")
            diag_rows.append(row)
        lines.append(md_table(["Diagnostic case", *solver_ids], diag_rows))

    lines += ["", "## Solver files", ""]
    lines.append(md_table(
        ["ID", "Path", "SHA-256"],
        [[sid, str(solver_paths[sid]), sha256(solver_paths[sid])] for sid in solver_ids],
    ))
    lines += [
        "",
        "## Interpretation",
        "",
        "- `Valid runs` and `Valid rate` are the primary robustness measures: a cost is counted only when the independent validator accepts the placement.",
        "- `Mean cost on valid runs` averages successful runs only; inspect the valid rate alongside it.",
        "- Infeasible diagnostics are separate from feasible-case ranking. `UNEXPECTED_VALID` indicates a potentially serious validator/model inconsistency.",
        "- This is a synthetic robustness suite, not a reconstruction of the hidden final tests.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "solver_specs", nargs="*",
        help="alternating solver ID and Python file path pairs, e.g. BASE04 a.py BASE05 b.py",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS,
                        help=f"paired random seeds (default: {DEFAULT_SEEDS})")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT,
                        help=f"external time limit per run in seconds (default: {DEFAULT_TIMEOUT})")
    parser.add_argument("--include-infeasible", action="store_true",
                        help="also run the five impossible diagnostic cases")
    parser.add_argument("--case", nargs="+", help="run only these named cases")
    parser.add_argument("--quick", action="store_true", help="run only 00_smoke_feasible")
    parser.add_argument("--list", action="store_true", help="list selected cases without running solvers")
    parser.add_argument("--selfcheck", action="store_true", help="validate all feasibility witnesses and impossibility certificates")
    parser.add_argument("--result-dir", type=Path, default=ROOT / "results",
                        help="directory for the Markdown and JSON reports")
    args = parser.parse_args()

    if args.selfcheck:
        problems = validate_dataset_tree(ROOT)
        if problems:
            print("SELF-CHECK FAILED:", file=sys.stderr)
            for problem in problems:
                print(f" - {problem}", file=sys.stderr)
            return 1
        manifest_data = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
        feasible_count = sum(case["expected_feasible"] for case in manifest_data["cases"])
        infeasible_count = len(manifest_data["cases"]) - feasible_count
        print(f"SELF-CHECK PASS: {feasible_count} feasible witnesses + {infeasible_count} infeasibility certificates verified.")
        return 0

    try:
        manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        print(f"ERROR: cannot load datasets/manifest.json: {error}", file=sys.stderr)
        return 2

    cases = list(manifest["cases"])
    if not args.include_infeasible:
        cases = [case for case in cases if case["expected_feasible"]]
    if args.quick:
        cases = [case for case in cases if case["name"] == "00_smoke_feasible"]
    if args.case:
        requested = set(args.case)
        cases = [case for case in cases if case["name"] in requested]
        missing = requested - {case["name"] for case in cases}
        if missing:
            parser.error(f"unknown or filtered cases: {sorted(missing)}")
    if args.list:
        for case in cases:
            kind = "FEASIBLE" if case["expected_feasible"] else "INFEASIBLE-DIAGNOSTIC"
            print(f"{kind:20s} {case['name']:38s} N={case['nodes']:3d} S={case['services']:3d} F={case['flows']:4d}  {case['label']}")
        return 0

    if not args.solver_specs or len(args.solver_specs) % 2:
        parser.error("provide ID/PATH pairs: ID1 path1 ID2 path2 ...")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must contain unique integer values")
    if not cases:
        parser.error("no cases selected")

    solver_ids: list[str] = []
    solver_paths: dict[str, Path] = {}
    for i in range(0, len(args.solver_specs), 2):
        try:
            sid = safe_id(args.solver_specs[i])
        except ValueError as error:
            parser.error(str(error))
        path = Path(args.solver_specs[i + 1]).expanduser().resolve()
        if sid in solver_paths:
            parser.error(f"duplicate solver ID: {sid}")
        if not path.is_file():
            parser.error(f"solver file not found: {path}")
        solver_ids.append(sid)
        solver_paths[sid] = path

    args.result_dir = args.result_dir.expanduser().resolve()
    args.result_dir.mkdir(parents=True, exist_ok=True)
    stem = "stress_" + "_".join(solver_ids)
    report_path = args.result_dir / f"{stem}.md"
    json_path = args.result_dir / f"{stem}.json"
    if report_path.exists() or json_path.exists():
        suffix = datetime.now().strftime("%Y%m%d_%H%M%S")
        stem = f"{stem}_{suffix}"
        report_path = args.result_dir / f"{stem}.md"
        json_path = args.result_dir / f"{stem}.json"

    print("Stress benchmark configuration")
    print(f"  Solvers: {', '.join(solver_ids)}")
    print(f"  Cases: {len(cases)} ({sum(c['expected_feasible'] for c in cases)} feasible)")
    print(f"  Seeds: {', '.join(map(str, args.seeds))}")
    print(f"  External timeout: {args.timeout:g}s per run")
    print(f"  Baseline for case-relative ratios: best result among solvers in this invocation")

    rows: list[dict[str, Any]] = []
    total = len(solver_ids) * len(args.seeds) * len(cases)
    index = 0
    # Rotate solver order per case/seed to reduce systematic order bias.
    with tempfile.TemporaryDirectory(prefix="stress_logs_") as temp_name:
        temp_dir = Path(temp_name)
        for seed_index, seed in enumerate(args.seeds):
            for case_index, case in enumerate(cases):
                offset = (seed_index + case_index) % len(solver_ids)
                order = solver_ids[offset:] + solver_ids[:offset]
                for sid in order:
                    index += 1
                    print(f"[{index}/{total}] {sid} seed={seed} case={case['name']} ...", flush=True)
                    result = run_solver_once(sid, solver_paths[sid], case, seed, args.timeout, temp_dir, ROOT)
                    rows.append(result)
                    cost = "—" if result["best_cost"] is None else f"{result['best_cost']:.3f}"
                    print(f"    {result['status']}  cost={cost}  time={result['runtime_s']:.2f}s  valid_emits={result['valid_emissions']}", flush=True)

    summary = build_summary(rows, cases, args.seeds)
    summary.update({
        "suite": "Synthetic solver stress benchmark",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "warning": "Synthetic robustness benchmark; not the hidden judge score.",
        "timeout_s": args.timeout,
        "solver_paths": {sid: str(solver_paths[sid]) for sid in solver_ids},
        "solver_sha256": {sid: sha256(solver_paths[sid]) for sid in solver_ids},
        "case_names": [case["name"] for case in cases],
        "runs": rows,
    })
    report = render_report(summary, rows, cases, solver_ids, solver_paths, args.seeds, args.timeout)
    report_path.write_text(report, encoding="utf-8")
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n=== OVERALL RESULTS ===")
    for sid in solver_ids:
        metrics = summary["solvers"].get(sid, {})
        rate = metrics.get("valid_solution_rate")
        ratio = metrics.get("mean_case_relative_ratio_to_best_tested")
        rate_text = "—" if rate is None else f"{rate:.1%}"
        ratio_text = "—" if ratio is None else f"{ratio:.5f}"
        print(f"{sid}: valid_rate={rate_text}  mean_case_ratio={ratio_text}  mean_runtime={fmt(metrics.get('mean_runtime_s'))}s")
    print(f"\nSaved report: {report_path}")
    print(f"Saved raw data: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
