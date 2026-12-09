#!/usr/bin/env python3
"""Shared dataset validation and objective helpers for the BASE04 stress suite."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_instance(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_placement(inst: dict[str, Any], placement: dict[str, str]) -> dict[str, Any]:
    """Independent validator/objective evaluator, following the uploaded notebook's model."""
    nodes = inst["nodes"]
    services = inst["services"]
    node_by_id = {n["id"]: n for n in nodes}
    service_ids = {s["id"] for s in services}
    violations: list[str] = []

    if not isinstance(placement, dict):
        return {"valid": False, "violations": ["placement is not an object"], "cost": None}

    got = set(placement)
    missing = sorted(service_ids - got)
    extra = sorted(got - service_ids)
    if missing:
        violations.append(f"missing service assignments: {missing[:5]}")
    if extra:
        violations.append(f"unknown service IDs: {extra[:5]}")
    if missing or extra:
        return {"valid": False, "violations": violations, "cost": None}

    loads_cpu = {n["id"]: 0 for n in nodes}
    loads_ram = {n["id"]: 0 for n in nodes}
    replicas: dict[str, set[str]] = {}

    for s in services:
        sid = s["id"]
        nid = placement[sid]
        if nid not in node_by_id:
            violations.append(f"service {sid} assigned to unknown node {nid}")
            continue
        if nid not in s["allowed_nodes"]:
            violations.append(f"service {sid} assigned outside allowed_nodes: {nid}")
        loads_cpu[nid] += s["cpu"]
        loads_ram[nid] += s["ram"]
        group = s.get("replica_group")
        if group is not None:
            zone = str(node_by_id[nid]["zone"])
            if group not in replicas:
                replicas[group] = set()
            if zone in replicas[group]:
                violations.append(f"replica group {group} repeats zone {zone}")
            replicas[group].add(zone)

    for n in nodes:
        nid = n["id"]
        if loads_cpu[nid] > n["cpu"]:
            violations.append(f"CPU overload on {nid}: {loads_cpu[nid]} > {n['cpu']}")
        if loads_ram[nid] > n["ram"]:
            violations.append(f"RAM overload on {nid}: {loads_ram[nid]} > {n['ram']}")

    if violations:
        return {"valid": False, "violations": violations, "cost": None,
                "loads_cpu": loads_cpu, "loads_ram": loads_ram}

    used = {placement[s["id"]] for s in services}
    cost = sum(node_by_id[nid]["activation_cost"] for nid in used)
    same = inst["same_zone_rate"]
    cross = inst["cross_zone_rate"]
    zone_by_id = {n["id"]: str(n["zone"]) for n in nodes}
    # The notebook and both solvers treat each input flow record as an additive term.
    for flow in inst["flows"]:
        a = placement[flow["from"]]
        b = placement[flow["to"]]
        if a == b:
            rate = 0
        elif zone_by_id[a] == zone_by_id[b]:
            rate = same
        else:
            rate = cross
        cost += flow["volume"] * rate

    return {"valid": True, "violations": [], "cost": cost,
            "used_nodes": len(used), "loads_cpu": loads_cpu, "loads_ram": loads_ram}


def infeasibility_certificate(inst: dict[str, Any], certificate: dict[str, Any]) -> tuple[bool, str]:
    """Verify one of the deliberately constructed, simple infeasibility certificates."""
    typ = certificate["type"]
    services = inst["services"]
    nodes = inst["nodes"]
    node_by_id = {n["id"]: n for n in nodes}

    if typ == "total_cpu":
        demand = sum(s["cpu"] for s in services)
        capacity = sum(n["cpu"] for n in nodes)
        return demand > capacity, f"total CPU demand {demand} {'>' if demand > capacity else '<='} capacity {capacity}"
    if typ == "total_ram":
        demand = sum(s["ram"] for s in services)
        capacity = sum(n["ram"] for n in nodes)
        return demand > capacity, f"total RAM demand {demand} {'>' if demand > capacity else '<='} capacity {capacity}"
    if typ == "service_no_fit":
        sid = certificate["service_id"]
        s = next(x for x in services if x["id"] == sid)
        allowed = [node_by_id[nid] for nid in s["allowed_nodes"] if nid in node_by_id]
        fit = any(s["cpu"] <= n["cpu"] and s["ram"] <= n["ram"] for n in allowed)
        return not fit, f"service {sid}: individually fitting allowed node exists={fit}"
    if typ == "replica_zone_shortage":
        group = certificate["group"]
        members = [s for s in services if s.get("replica_group") == group]
        zones = {str(node_by_id[nid]["zone"]) for s in members for nid in s["allowed_nodes"] if nid in node_by_id}
        ok = len(members) > len(zones)
        return ok, f"replica group {group}: {len(members)} replicas but only {len(zones)} allowed zones"
    if typ == "domain_cpu":
        sids = set(certificate["service_ids"])
        nids = set(certificate["node_ids"])
        members = [s for s in services if s["id"] in sids]
        demand = sum(s["cpu"] for s in members)
        # Every listed service must be restricted to the certified node subset.
        restricted = all(set(s["allowed_nodes"]).issubset(nids) for s in members)
        capacity = sum(node_by_id[nid]["cpu"] for nid in nids)
        ok = restricted and demand > capacity
        return ok, f"restricted-domain CPU: demand {demand}, subset capacity {capacity}, restricted={restricted}"

    return False, f"unknown certificate type: {typ}"


def validate_dataset_tree(root: str | Path) -> list[str]:
    root = Path(root)
    manifest_path = root / "datasets" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    problems: list[str] = []
    for item in manifest["cases"]:
        path = root / item["file"]
        inst = load_instance(path)
        if item["expected_feasible"]:
            witness = manifest.get("witnesses", {}).get(item["name"])
            if not witness:
                problems.append(f"{item['name']}: missing witness")
                continue
            res = evaluate_placement(inst, witness)
            if not res["valid"]:
                problems.append(f"{item['name']}: witness invalid: {res['violations']}")
            expected_cost = item.get("witness_cost")
            if expected_cost is not None and res["cost"] != expected_cost:
                problems.append(f"{item['name']}: witness cost mismatch {res['cost']} != {expected_cost}")
        else:
            ok, message = infeasibility_certificate(inst, item["certificate"])
            if not ok:
                problems.append(f"{item['name']}: invalid infeasibility certificate: {message}")
    return problems


def parse_emissions(stdout: str, inst: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
    """Validate every JSON output line; return valid candidates and invalid count."""
    good: list[dict[str, Any]] = []
    invalid = 0
    for line_no, line in enumerate(stdout.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            placement = obj.get("placement") if isinstance(obj, dict) else None
            result = evaluate_placement(inst, placement)
            if result["valid"]:
                good.append({
                    "line": line_no,
                    "placement": placement,
                    "cost": result["cost"],
                    "used_nodes": result.get("used_nodes"),
                })
            else:
                invalid += 1
        except Exception:  # malformed output is an invalid emission, not a harness crash
            invalid += 1
    return good, invalid


def run_solver_once(
    solver_id: str,
    solver_path: str | Path,
    case: dict[str, Any],
    seed: int,
    timeout_s: float,
    log_dir: str | Path,
    root: str | Path,
) -> dict[str, Any]:
    """Launch one solver, independently validate emitted placements, and record metrics."""
    import os
    import subprocess
    import sys
    import time

    root_path = Path(root)
    instance_path = root_path / case["file"]
    instance = load_instance(instance_path)
    payload = json.dumps(instance, separators=(",", ":")).encode("utf-8")
    env = os.environ.copy()
    env["QUBO_SEED"] = str(seed)
    env["SOLVER_SEED"] = str(seed)
    start = time.perf_counter()
    timed_out = False
    returncode = None
    stdout = ""
    stderr = ""
    error = None
    try:
        proc = subprocess.run(
            [sys.executable, "-u", str(Path(solver_path).resolve())],
            input=payload,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_s,
            env=env,
            cwd=str(root_path),
            check=False,
        )
        returncode = proc.returncode
        stdout = proc.stdout.decode("utf-8", errors="replace")
        stderr = proc.stderr.decode("utf-8", errors="replace")
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        raw_out = exc.stdout or b""
        raw_err = exc.stderr or b""
        stdout = raw_out.decode("utf-8", errors="replace") if isinstance(raw_out, bytes) else str(raw_out)
        stderr = raw_err.decode("utf-8", errors="replace") if isinstance(raw_err, bytes) else str(raw_err)
        error = f"external timeout after {timeout_s:.2f}s"
    except Exception as exc:  # keep one launch failure from aborting the whole benchmark
        error = f"runner exception: {type(exc).__name__}: {exc}"
    elapsed = time.perf_counter() - start
    if returncode not in (None, 0) and error is None:
        error = f"solver exited with return code {returncode}"

    valid, invalid_count = parse_emissions(stdout, instance)
    best = min(valid, key=lambda item: item["cost"]) if valid else None
    expected_feasible = case["expected_feasible"]
    if expected_feasible:
        status = "PASS" if best else ("TIMEOUT_NO_VALID" if timed_out else "FAIL_NO_VALID")
    else:
        status = "UNEXPECTED_VALID" if best else "EXPECTED_INFEASIBLE_NO_VALID"

    output_dir = Path(log_dir)
    prefix = f"{solver_id}__{case['name']}__seed{seed}"
    (output_dir / f"{prefix}.stdout.txt").write_text(stdout, encoding="utf-8")
    (output_dir / f"{prefix}.stderr.txt").write_text(stderr, encoding="utf-8")
    return {
        "solver": solver_id,
        "case": case["name"],
        "label": case["label"],
        "seed": seed,
        "expected_feasible": expected_feasible,
        "status": status,
        "runtime_s": round(elapsed, 4),
        "returncode": returncode,
        "timed_out": timed_out,
        "valid_emissions": len(valid),
        "invalid_emissions": invalid_count,
        "best_cost": best["cost"] if best else None,
        "best_line": best["line"] if best else None,
        "best_used_nodes": best["used_nodes"] if best else None,
        "error": error,
        "stderr_tail": stderr[-4000:] if stderr else None,
        "stdout_tail": stdout[-4000:] if not valid and stdout else None,
    }


def build_summary(
    rows: list[dict[str, Any]],
    cases: list[dict[str, Any]],
    seeds: list[int],
) -> dict[str, Any]:
    """Aggregate equal-weight feasible-case results and separate diagnostics."""
    feasible_names = [case["name"] for case in cases if case["expected_feasible"]]
    solver_names = sorted({row["solver"] for row in rows})
    summary: dict[str, Any] = {
        "seed_count": len(seeds),
        "seeds": seeds,
        "feasible_case_count": len(feasible_names),
        "infeasible_diagnostic_count": sum(not case["expected_feasible"] for case in cases),
        "solvers": {},
    }
    per_case_solver_means: dict[str, dict[str, float]] = {}
    for case_name in feasible_names:
        per_case_solver_means[case_name] = {}
        for solver in solver_names:
            subset = [row for row in rows if row["case"] == case_name and row["solver"] == solver]
            costs = [row["best_cost"] for row in subset if row["best_cost"] is not None]
            # Require all paired seeds to be valid before including this case in
            # the relative-quality metric. Validity rate is reported separately.
            if costs and len(costs) == len(seeds):
                per_case_solver_means[case_name][solver] = sum(costs) / len(costs)

    for solver in solver_names:
        subset = [row for row in rows if row["solver"] == solver]
        feasible_runs = [row for row in subset if row["expected_feasible"]]
        successes = [row for row in feasible_runs if row["best_cost"] is not None]
        ratios: list[float] = []
        case_rows: list[dict[str, Any]] = []
        for case_name in feasible_names:
            means = per_case_solver_means[case_name]
            if solver not in means or not means:
                continue
            best_mean = min(means.values())
            ratio = means[solver] / best_mean if best_mean else (1.0 if means[solver] == 0 else None)
            if ratio is not None:
                ratios.append(ratio)
            case_rows.append({
                "case": case_name,
                "mean_cost": means[solver],
                "best_mean_among_tested": best_mean,
                "relative_ratio": ratio,
            })
        diagnostic = [row for row in subset if not row["expected_feasible"]]
        summary["solvers"][solver] = {
            "feasible_runs": len(feasible_runs),
            "valid_solution_runs": len(successes),
            "valid_solution_rate": len(successes) / len(feasible_runs) if feasible_runs else None,
            "mean_runtime_s": sum(row["runtime_s"] for row in feasible_runs) / len(feasible_runs) if feasible_runs else None,
            "mean_cost_successful_runs": sum(row["best_cost"] for row in successes) / len(successes) if successes else None,
            "mean_case_relative_ratio_to_best_tested": sum(ratios) / len(ratios) if ratios else None,
            "worst_case_relative_ratio_to_best_tested": max(ratios) if ratios else None,
            "complete_cases_for_relative_comparison": len(case_rows),
            "infeasible_diagnostics": len(diagnostic),
            "unexpected_valid_on_infeasible": sum(row["status"] == "UNEXPECTED_VALID" for row in diagnostic),
            "cases": case_rows,
        }
    return summary
