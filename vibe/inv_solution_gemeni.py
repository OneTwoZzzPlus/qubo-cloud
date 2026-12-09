#!/usr/bin/env python3
import json
import os
import sys
import time
from collections import defaultdict

import dimod
import neal
import numpy as np


def out_placement(placement: dict) -> None:
    print(json.dumps({"placement": placement}, separators=(",", ":")), flush=True)


def slack_weights(capacity: int) -> list[int]:
    """Бинарные веса для точного представления любого целого в [0, capacity]."""
    if capacity <= 0:
        return []
    weights: list[int] = []
    covered = 0
    step = 1
    while covered + step <= capacity:
        weights.append(step)
        covered += step
        step <<= 1
    rem = capacity - covered
    if rem > 0:
        weights.append(rem)
    return weights


def flow_rate(node_a: dict, node_b: dict, same_zone_rate: float, cross_zone_rate: float) -> float:
    if node_a["id"] == node_b["id"]:
        return 0.0
    if node_a["zone"] == node_b["zone"]:
        return same_zone_rate
    return cross_zone_rate


def evaluate_solution(
    placement: dict,
    nodes_by_id: dict,
    services_by_id: dict,
    flows: list,
    same_zone_rate: float,
    cross_zone_rate: float,
) -> tuple[bool, float]:
    """Проверяет допустимость размещения и возвращает (is_valid, cost)."""
    node_cpu = defaultdict(int)
    node_ram = defaultdict(int)
    zone_group_counts = defaultdict(int)
    used_nodes = set()

    for s_id, s in services_by_id.items():
        if s_id not in placement:
            return False, float("inf")
        n_id = placement[s_id]
        if n_id not in s["allowed_nodes"] or n_id not in nodes_by_id:
            return False, float("inf")

        n = nodes_by_id[n_id]
        used_nodes.add(n_id)
        node_cpu[n_id] += s["cpu"]
        node_ram[n_id] += s["ram"]

        rg = s.get("replica_group")
        if rg is not None:
            key = (n["zone"], rg)
            zone_group_counts[key] += 1
            if zone_group_counts[key] > 1:
                return False, float("inf")

    for n_id in used_nodes:
        n = nodes_by_id[n_id]
        if node_cpu[n_id] > n["cpu"] or node_ram[n_id] > n["ram"]:
            return False, float("inf")

    activation_sum = sum(nodes_by_id[n_id]["activation_cost"] for n_id in used_nodes)

    flow_sum = 0.0
    for fl in flows:
        src_s = fl["from"]
        dst_s = fl["to"]
        vol = fl["volume"]
        n_src = nodes_by_id[placement[src_s]]
        n_dst = nodes_by_id[placement[dst_s]]
        flow_sum += vol * flow_rate(n_src, n_dst, same_zone_rate, cross_zone_rate)

    return True, float(activation_sum) + float(flow_sum)


def build_qubo(data: dict) -> tuple[dimod.BinaryQuadraticModel, dict, dict]:
    """Строит QUBO-модель и возвращает (bqm, x_vars, y_vars)."""
    nodes = data["nodes"]
    services = data["services"]
    flows = data["flows"]
    same_zone_rate = data["same_zone_rate"]
    cross_zone_rate = data["cross_zone_rate"]

    nodes_by_id = {n["id"]: n for n in nodes}
    services_by_id = {s["id"]: s for s in services}

    max_act = max((n["activation_cost"] for n in nodes), default=1.0)
    max_flow_unit = max(
        [0.0, float(same_zone_rate), float(cross_zone_rate)]
    )
    max_vol = max((fl["volume"] for fl in flows), default=0.0)
    cost_scale = max(10.0, float(max_act), float(max_vol) * max_flow_unit)

    # Штрафы с запасом относительно масштаба стоимостей
    p_assign = 20.0 * cost_scale
    p_rep = 25.0 * cost_scale
    p_cpu = 15.0 * cost_scale
    p_ram = 15.0 * cost_scale

    bqm = dimod.BinaryQuadraticModel("BINARY")

    x_vars: dict[tuple[str, str], str] = {}
    y_vars: dict[str, str] = {}

    # 1. Активация узлов y_n
    for n in nodes:
        n_id = n["id"]
        yv = f"y_{n_id}"
        y_vars[n_id] = yv
        bqm.add_variable(yv, float(n["activation_cost"]))

    # 2. Назначение сервисов x_{s,n} и связь с y_n (E_assign + E_link)
    for s in services:
        s_id = s["id"]
        allowed = [nid for nid in s["allowed_nodes"] if nid in nodes_by_id]
        s_x = []
        for n_id in allowed:
            xv = f"x_{s_id}__{n_id}"
            x_vars[(s_id, n_id)] = xv
            s_x.append(xv)

            n = nodes_by_id[n_id]
            p_link = float(n["activation_cost"]) + 5.0 * cost_scale + 1.0

            # Из E_assign: P_assign * (sum x - 1)^2 => линейный член -P_assign
            # Из E_link: P_link * x * (1 - y) => линейный член +P_link, квадратичный -P_link * x * y
            bqm.add_variable(xv, -p_assign + p_link)
            bqm.add_interaction(xv, y_vars[n_id], -p_link)

        # Квадратичные члены E_assign: +2 * P_assign * x_{s,n} * x_{s,m} для n < m
        for i in range(len(s_x)):
            for j in range(i + 1, len(s_x)):
                bqm.add_interaction(s_x[i], s_x[j], 2.0 * p_assign)

    # 3. Ограничения CPU и RAM через слак-переменные
    # (sum w_k z_k - Cap)^2 = Cap^2 + sum (w_k^2 - 2*Cap*w_k) z_k + 2 sum_{k<l} w_k w_l z_k z_l
    for n in nodes:
        n_id = n["id"]
        yv = y_vars[n_id]

        # CPU
        cap_cpu = int(n["cpu"])
        cpu_terms: list[tuple[str, float]] = []
        for s in services:
            if (s["id"], n_id) in x_vars:
                cpu_terms.append((x_vars[(s["id"], n_id)], float(s["cpu"])))
        for idx, w in enumerate(slack_weights(cap_cpu)):
            uv = f"u_cpu_{n_id}_{idx}"
            bqm.add_variable(uv, 0.0)
            cpu_terms.append((uv, float(w)))

        bqm.offset += p_cpu * (cap_cpu ** 2)
        for v, w in cpu_terms:
            bqm.add_variable(v, p_cpu * (w * w - 2.0 * cap_cpu * w))
        for i in range(len(cpu_terms)):
            vi, wi = cpu_terms[i]
            for j in range(i + 1, len(cpu_terms)):
                vj, wj = cpu_terms[j]
                bqm.add_interaction(vi, vj, 2.0 * p_cpu * wi * wj)

        # RAM
        cap_ram = int(n["ram"])
        ram_terms: list[tuple[str, float]] = []
        for s in services:
            if (s["id"], n_id) in x_vars:
                ram_terms.append((x_vars[(s["id"], n_id)], float(s["ram"])))
        for idx, w in enumerate(slack_weights(cap_ram)):
            uv = f"u_ram_{n_id}_{idx}"
            bqm.add_variable(uv, 0.0)
            ram_terms.append((uv, float(w)))

        bqm.offset += p_ram * (cap_ram ** 2)
        for v, w in ram_terms:
            bqm.add_variable(v, p_ram * (w * w - 2.0 * cap_ram * w))
        for i in range(len(ram_terms)):
            vi, wi = ram_terms[i]
            for j in range(i + 1, len(ram_terms)):
                vj, wj = ram_terms[j]
                bqm.add_interaction(vi, vj, 2.0 * p_ram * wi * wj)

        # Мягкая подсказка выключать пустой узел, если активация > 0
        if n["activation_cost"] > 0:
            bqm.add_variable(yv, bqm.get_linear(yv))

    # 4. Ограничение реплик по зонам (E_replicas)
    n_srv = len(services)
    for i in range(n_srv):
        si = services[i]
        gi = si.get("replica_group")
        if gi is None:
            continue
        for j in range(i + 1, n_srv):
            sj = services[j]
            if sj.get("replica_group") != gi:
                continue
            for ni in si["allowed_nodes"]:
                if (si["id"], ni) not in x_vars:
                    continue
                zi = nodes_by_id[ni]["zone"]
                for nj in sj["allowed_nodes"]:
                    if (sj["id"], nj) not in x_vars:
                        continue
                    if nodes_by_id[nj]["zone"] == zi:
                        bqm.add_interaction(
                            x_vars[(si["id"], ni)],
                            x_vars[(sj["id"], nj)],
                            p_rep,
                        )

    # 5. Потоки данных (E_flows)
    for fl in flows:
        s_from = fl["from"]
        s_to = fl["to"]
        vol = float(fl["volume"])
        if vol == 0.0:
            continue
        for n_from in services_by_id[s_from]["allowed_nodes"]:
            if (s_from, n_from) not in x_vars:
                continue
            for n_to in services_by_id[s_to]["allowed_nodes"]:
                if (s_to, n_to) not in x_vars:
                    continue
                rate = flow_rate(
                    nodes_by_id[n_from],
                    nodes_by_id[n_to],
                    same_zone_rate,
                    cross_zone_rate,
                )
                if rate != 0.0:
                    bqm.add_interaction(
                        x_vars[(s_from, n_from)],
                        x_vars[(s_to, n_to)],
                        vol * rate,
                    )

    return bqm, x_vars, y_vars


def sample_to_placement(
    sample: dict,
    services: list,
    nodes_by_id: dict,
    x_vars: dict,
    bqm: dimod.BinaryQuadraticModel,
) -> dict:
    """Декодирует бинарный сэмпл QUBO в размещение, опираясь на значения x_{s,n} и энергию QUBO."""
    placement = {}
    for s in services:
        s_id = s["id"]
        allowed = [nid for nid in s["allowed_nodes"] if (s_id, nid) in x_vars]
        if not allowed:
            allowed = s["allowed_nodes"]

        best_nid = allowed[0]
        best_score = (-1, float("inf"))

        for nid in allowed:
            xv = x_vars.get((s_id, nid))
            val = int(sample.get(xv, 0)) if xv else 0
            # Пробуем локально посмотреть энергию сэмплов с выбранным узлом
            trial = dict(sample)
            for other_nid in allowed:
                other_xv = x_vars.get((s_id, other_nid))
                if other_xv:
                    trial[other_xv] = 1 if other_nid == nid else 0
            e = float(bqm.energy(trial))
            score = (val, -e)
            if score > best_score:
                best_score = score
                best_nid = nid

        placement[s_id] = best_nid
    return placement


def qubo_local_search(
    start_sample: dict,
    bqm: dimod.BinaryQuadraticModel,
    services: list,
    nodes_by_id: dict,
    x_vars: dict,
    deadline: float,
    max_steps: int = 400,
) -> tuple[dict, dict]:
    """Локальный поиск по энергии QUBO: перенос сервиса между допустимыми узлами."""
    cur_sample = dict(start_sample)
    cur_energy = float(bqm.energy(cur_sample))
    best_sample = dict(cur_sample)
    best_energy = cur_energy

    for _ in range(max_steps):
        if time.monotonic() >= deadline:
            break
        improved = False
        for s in services:
            if time.monotonic() >= deadline:
                break
            s_id = s["id"]
            allowed = [nid for nid in s["allowed_nodes"] if (s_id, nid) in x_vars]
            if len(allowed) <= 1:
                continue

            current_active = [nid for nid in allowed if cur_sample.get(x_vars[(s_id, nid)], 0) == 1]
            for target_nid in allowed:
                if current_active == [target_nid]:
                    continue
                trial = dict(cur_sample)
                for nid in allowed:
                    trial[x_vars[(s_id, nid)]] = 1 if nid == target_nid else 0
                e = float(bqm.energy(trial))
                if e < cur_energy - 1e-9:
                    cur_sample = trial
                    cur_energy = e
                    improved = True
                    if e < best_energy:
                        best_energy = e
                        best_sample = dict(trial)
                    break
        if not improved:
            break

    return best_sample, best_energy


def main(data: dict) -> None:
    start_time = time.monotonic()
    deadline = start_time + 8.5

    seed_env = os.environ.get("QUBO_SEED")
    seed = int(seed_env) if seed_env is not None else 42
    rng = np.random.default_rng(seed)

    nodes = data["nodes"]
    services = data["services"]
    flows = data["flows"]
    same_zone_rate = data["same_zone_rate"]
    cross_zone_rate = data["cross_zone_rate"]

    nodes_by_id = {n["id"]: n for n in nodes}
    services_by_id = {s["id"]: s for s in services}

    bqm, x_vars, _ = build_qubo(data)
    sampler = neal.SimulatedAnnealingSampler()

    best_cost = float("inf")
    best_placement: dict | None = None

    # Несколько волн отжига + локальный поиск по энергии QUBO в рамках бюджета времени
    wave = 0
    while time.monotonic() < deadline:
        wave += 1
        sub_seed = int(rng.integers(0, 2**31 - 1))
        num_reads = 32 if len(services) <= 24 else 16
        num_sweeps = 250 if len(services) <= 48 else 150

        sampleset = sampler.sample(
            bqm,
            num_reads=num_reads,
            num_sweeps=num_sweeps,
            seed=sub_seed,
        )

        # Берём лучшие по энергии QUBO сэмплы из пачки
        top_records = sorted(sampleset.record, key=lambda r: r.energy)[:8]
        var_names = sampleset.variables

        for rec in top_records:
            if time.monotonic() >= deadline:
                break
            sample = {var_names[i]: int(rec.sample[i]) for i in range(len(var_names))}
            refined_sample, _ = qubo_local_search(
                sample,
                bqm,
                services,
                nodes_by_id,
                x_vars,
                deadline=deadline,
                max_steps=150,
            )
            placement = sample_to_placement(refined_sample, services, nodes_by_id, x_vars, bqm)
            is_valid, cost = evaluate_solution(
                placement,
                nodes_by_id,
                services_by_id,
                flows,
                same_zone_rate,
                cross_zone_rate,
            )
            if is_valid and cost < best_cost:
                best_cost = cost
                best_placement = placement
                out_placement(best_placement)
                print(
                    f"[wave={wave}] new best valid cost={best_cost:.4f} elapsed={time.monotonic() - start_time:.2f}s",
                    file=sys.stderr,
                    flush=True,
                )

        if len(services) <= 12 and best_placement is not None and wave >= 3:
            break


if __name__ == "__main__":
    main(json.load(sys.stdin))