#!/usr/bin/env python3
"""Compact QUBO + simulated annealing solver for the cloud placement task."""
import json
import math
import random
import sys
import time
from math import gcd

import dimod
import neal


# ----------------------------- small helpers -----------------------------

def resource_int(value):
    iv = int(value)
    if isinstance(value, bool) or iv < 0 or iv != value:
        raise ValueError("CPU/RAM must be nonnegative integers")
    return iv


def slack_weights(cap):
    """Truncated binary weights representing every integer in [0, cap]."""
    if cap <= 0:
        return []
    ws = [1 << k for k in range(cap.bit_length() - 1)]
    ws.append(cap - sum(ws))
    return ws


def placement_cost(data, placement, nodes):
    used = set(placement.values())
    cost = sum(nodes[n]["activation_cost"] for n in used)
    same, cross = data["same_zone_rate"], data["cross_zone_rate"]
    for f in data["flows"]:
        a, b = placement[f["from"]], placement[f["to"]]
        if a != b:
            rate = same if nodes[a]["zone"] == nodes[b]["zone"] else cross
            cost += f["volume"] * rate
    return cost


def feasible(data, p, nodes, services):
    if len(p) != len(services):
        return False
    cpu = {n: 0 for n in nodes}
    ram = {n: 0 for n in nodes}
    groups = {}
    for s, n in p.items():
        if n not in services[s]["allowed_nodes"]:
            return False
        cpu[n] += services[s]["cpu"]
        ram[n] += services[s]["ram"]
        g = services[s].get("replica_group")
        if g is not None:
            z = nodes[n]["zone"]
            if z in groups.setdefault(g, set()):
                return False
            groups[g].add(z)
    return all(cpu[n] <= nodes[n]["cpu"] and ram[n] <= nodes[n]["ram"] for n in nodes)


# ------------------------- greedy initial solutions -----------------------

def greedy_seeds(data, nodes, services, attempts=12, keep=6, seed=42):
    rng = random.Random(seed)
    ids = list(services)
    domains = {
        s: [n for n in services[s]["allowed_nodes"]
            if services[s]["cpu"] <= nodes[n]["cpu"]
            and services[s]["ram"] <= nodes[n]["ram"]]
        for s in ids
    }
    if any(not domains[s] for s in ids):
        return []

    group_size = {}
    for s in ids:
        g = services[s].get("replica_group")
        if g is not None:
            group_size[g] = group_size.get(g, 0) + 1

    incident = {s: [] for s in ids}
    for f in data["flows"]:
        a, b, v = f["from"], f["to"], f["volume"]
        if a != b:
            incident[a].append((b, v))
            incident[b].append((a, v))

    found = {}
    scale = max(
        [1.0] + [n["activation_cost"] for n in data["nodes"]]
        + [f["volume"] * max(data["same_zone_rate"], data["cross_zone_rate"])
           for f in data["flows"]]
    )

    for attempt in range(attempts):
        order = ids[:]
        rng.shuffle(order)
        order.sort(key=lambda s: (
            len(domains[s]),
            -group_size.get(services[s].get("replica_group"), 0),
            -max(services[s]["cpu"] / max(1, nodes[n]["cpu"])
                 + services[s]["ram"] / max(1, nodes[n]["ram"])
                 for n in domains[s]),
        ))

        p = {}
        cpu = {n: 0 for n in nodes}
        ram = {n: 0 for n in nodes}
        count = {n: 0 for n in nodes}
        used_zones = {}
        for s in order:
            svc = services[s]
            g = svc.get("replica_group")
            candidates = []
            for n in domains[s]:
                z = nodes[n]["zone"]
                if cpu[n] + svc["cpu"] > nodes[n]["cpu"]:
                    continue
                if ram[n] + svc["ram"] > nodes[n]["ram"]:
                    continue
                if g is not None and z in used_zones.get(g, set()):
                    continue

                delta = nodes[n]["activation_cost"] if count[n] == 0 else 0.0
                for other, vol in incident[s]:
                    if other not in p:
                        continue
                    on = p[other]
                    if n != on:
                        rate = data["same_zone_rate"] if z == nodes[on]["zone"] else data["cross_zone_rate"]
                        delta += vol * rate
                pressure = ((cpu[n] + svc["cpu"]) / max(1, nodes[n]["cpu"])) ** 2
                pressure += ((ram[n] + svc["ram"]) / max(1, nodes[n]["ram"])) ** 2
                candidates.append((delta + 0.01 * scale * pressure, rng.random(), n))

            if not candidates:
                break
            n = min(candidates)[2]
            p[s] = n
            cpu[n] += svc["cpu"]
            ram[n] += svc["ram"]
            count[n] += 1
            if g is not None:
                used_zones.setdefault(g, set()).add(nodes[n]["zone"])

        if len(p) == len(ids) and feasible(data, p, nodes, services):
            key = tuple(p[s] for s in ids)
            found[key] = (placement_cost(data, p, nodes), p.copy())

    return [p for _, p in sorted(found.values(), key=lambda item: item[0])[:keep]]


# ------------------------------- QUBO build -------------------------------

def build_bqm(data, nodes, services, U):
    # Strictly larger than the cost of a known feasible placement.
    base = U + max(0.05 * U, 1e-9)
    x, y, uc, ur = {}, {}, {}, {}
    v = 0

    for s in services:
        x[s] = {}
        for n in services[s]["allowed_nodes"]:
            x[s][n] = v
            v += 1
    for n in nodes:
        y[n] = v
        v += 1

    active_cpu, active_ram = {}, {}
    for n in nodes:
        poss_cpu = sum(services[s]["cpu"] for s in services if n in x[s])
        poss_ram = sum(services[s]["ram"] for s in services if n in x[s])
        active_cpu[n] = poss_cpu > nodes[n]["cpu"]
        active_ram[n] = poss_ram > nodes[n]["ram"]
        uc[n], ur[n] = [], []
        if active_cpu[n]:
            for _ in slack_weights(nodes[n]["cpu"]):
                uc[n].append(v); v += 1
        if active_ram[n]:
            for _ in slack_weights(nodes[n]["ram"]):
                ur[n].append(v); v += 1

    bqm = dimod.BinaryQuadraticModel({}, {}, 0.0, dimod.BINARY)
    for i in range(v):
        bqm.add_variable(i, 0.0)

    # Exactly one node per service.
    for s in services:
        vars_s = list(x[s].values())
        ps = base
        bqm.offset += ps
        for a in vars_s:
            bqm.add_linear(a, -ps)
        for i in range(len(vars_s)):
            for j in range(i + 1, len(vars_s)):
                bqm.add_quadratic(vars_s[i], vars_s[j], 2.0 * ps)

    # Node activation and x -> y link.
    for n in nodes:
        c = nodes[n]["activation_cost"]
        bqm.add_linear(y[n], c)
        margin = max(1e-12, 1e-3 * c)
        link = c + margin
        for s in services:
            if n in x[s]:
                bqm.add_linear(x[s][n], link)
                bqm.add_quadratic(x[s][n], y[n], -link)

    # Replicas of the same group must occupy different zones.
    service_ids = list(services)
    for i in range(len(service_ids)):
        si = service_ids[i]
        gi = services[si].get("replica_group")
        if gi is None:
            continue
        for sj in service_ids[i + 1:]:
            if services[sj].get("replica_group") != gi:
                continue
            for ni, vi in x[si].items():
                for nj, vj in x[sj].items():
                    if nodes[ni]["zone"] == nodes[nj]["zone"]:
                        bqm.add_quadratic(vi, vj, base)

    # Network flow costs.
    same, cross = data["same_zone_rate"], data["cross_zone_rate"]
    for f in data["flows"]:
        si, sj, volume = f["from"], f["to"], f["volume"]
        if si == sj:
            continue
        for ni, vi in x[si].items():
            for nj, vj in x[sj].items():
                if ni == nj:
                    continue
                rate = same if nodes[ni]["zone"] == nodes[nj]["zone"] else cross
                if rate and volume:
                    bqm.add_quadratic(vi, vj, volume * rate)

    # CPU and RAM capacity equalities with truncated binary slack.
    for n in nodes:
        for resource, capacity_key, slack_map, active in (
            ("cpu", "cpu", uc, active_cpu),
            ("ram", "ram", ur, active_ram),
        ):
            if not active[n]:
                continue
            cap = nodes[n][capacity_key]
            terms = [(x[s][n], services[s][resource]) for s in services if n in x[s] and services[s][resource]]
            terms += list(zip(slack_map[n], slack_weights(cap)))
            g = cap
            for s in services:
                if n in x[s]:
                    g = gcd(g, services[s][resource])
            g = max(1, g)
            penalty = base / (g * g)
            bqm.offset += penalty * cap * cap
            for var, w in terms:
                bqm.add_linear(var, penalty * (w * w - 2 * cap * w))
            for i in range(len(terms)):
                for j in range(i + 1, len(terms)):
                    vi, wi = terms[i]
                    vj, wj = terms[j]
                    bqm.add_quadratic(vi, vj, 2.0 * penalty * wi * wj)

    return bqm, x, y, uc, ur


# ------------------------------ sample decode ----------------------------

def decode_and_check(sample, data, nodes, services, x):
    p = {}
    for s in services:
        selected = [n for n, var in x[s].items() if sample[var] == 1]
        if len(selected) != 1:
            return None
        p[s] = selected[0]
    if not feasible(data, p, nodes, services):
        return None
    return p


def encode_seed(p, data, nodes, services, x, y, uc, ur, nvars):
    state = {i: 0 for i in range(nvars)}
    for s, n in p.items():
        state[x[s][n]] = 1
    used = set(p.values())
    for n in nodes:
        state[y[n]] = int(n in used)
        for resource, slack_map in (("cpu", uc), ("ram", ur)):
            if not slack_map[n]:
                continue
            load = sum(services[s][resource] for s in services if p[s] == n)
            rem = nodes[n][resource] - load
            weights = slack_weights(nodes[n][resource])
            for k in sorted(range(len(weights)), key=lambda k: weights[k], reverse=True):
                if weights[k] <= rem:
                    state[slack_map[n][k]] = 1
                    rem -= weights[k]
    return state


def solve(data):
    started = time.perf_counter()
    for obj in data["nodes"]:
        obj["cpu"] = resource_int(obj["cpu"])
        obj["ram"] = resource_int(obj["ram"])
    for obj in data["services"]:
        obj["cpu"] = resource_int(obj["cpu"])
        obj["ram"] = resource_int(obj["ram"])
    nodes = {n["id"]: n for n in data["nodes"]}
    services = {s["id"]: s for s in data["services"]}

    # Generate several feasible greedy seeds. They are never emitted directly.
    seeds_p = greedy_seeds(data, nodes, services)
    if seeds_p:
        U = placement_cost(data, seeds_p[0], nodes)
    else:
        # Conservative bound if greedy restarts fail: all nodes active and
        # every flow pays at most the larger inter-node rate.
        U = sum(n["activation_cost"] for n in nodes.values())
        U += sum(f["volume"] * max(data["same_zone_rate"], data["cross_zone_rate"])
                 for f in data["flows"])
        # A simple one-hot start is still a valid binary state (not necessarily feasible).
        seeds_p = [{s: services[s]["allowed_nodes"][0] for s in services}]

    bqm, x, y, uc, ur = build_bqm(data, nodes, services, U)
    initial_states = [
        encode_seed(p, data, nodes, services, x, y, uc, ur, bqm.num_variables)
        for p in seeds_p
    ]

    sampler = neal.SimulatedAnnealingSampler()
    best_cost = float("inf")
    best_placement = None
    out_lines = 0
    seen_placements = set()
    deadline = started + 9.2
    batch = 0
    states = initial_states
    nvars = max(1, bqm.num_variables)
    work = max(1, nvars + bqm.num_interactions)
    reads = 8 if work < 50_000 else (4 if work < 200_000 else 2)
    sweeps = max(5, min(300, int(5_000_000 / (reads * work))))

    while batch == 0 or (out_lines < 256 and time.perf_counter() < deadline):
        sampleset = sampler.sample(
            bqm,
            num_reads=reads,
            num_sweeps=sweeps,
            beta_range=None,
            beta_schedule_type="geometric",
            initial_states=states,
            initial_states_generator="tile",
            seed=(2026 + batch) % (2**31 - 1),
        )

        # Sample vectors and energies are read from the same record order.
        record = sampleset.record
        order = sorted(range(len(record)), key=lambda i: record.energy[i])
        new_states, seen = [], set()
        for idx in order:
            sample = dict(zip(sampleset.variables, record.sample[idx]))
            key = tuple(sample[i] for i in range(nvars))
            if key not in seen:
                seen.add(key)
                new_states.append(sample)

            p = decode_and_check(sample, data, nodes, services, x)
            if p is None:
                continue
            key_p = tuple(p[s] for s in services)
            if key_p not in seen_placements and out_lines < 256:
                seen_placements.add(key_p)
                print(json.dumps({"placement": p}, separators=(",", ":")), flush=True)
                out_lines += 1

            cost = placement_cost(data, p, nodes)
            if cost < best_cost - 1e-9:
                best_cost = cost
                best_placement = p

        # Continue from low-energy samples returned by the previous QUBO batch.
        states = new_states[:7] or states
        if best_placement is not None:
            # Canonical warm start from the best placement actually found by annealing.
            states.append(encode_seed(
                best_placement, data, nodes, services, x, y, uc, ur, bqm.num_variables
            ))
        batch += 1

    return best_placement


def main():
    data = json.load(sys.stdin)
    solve(data)


if __name__ == "__main__":
    main()
