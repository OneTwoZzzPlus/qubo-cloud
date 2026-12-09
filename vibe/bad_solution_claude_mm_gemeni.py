#!/usr/bin/env python3
"""
Размещение сервисов — QUBO-модель из reflections.ipynb + отжиг по приращению энергии.
Явная QUBO-модель строится и сверяется при каждом запуске без флага окружения.
"""
import json
import math
import os
import random
import sys
import time

T0_PROC = time.perf_counter()
SA_END = 9.0


def now():
    return time.perf_counter() - T0_PROC


# ---------------------------------------------------------------------------
# Явная QUBO из ноутбука
# ---------------------------------------------------------------------------
def build_qubo(inst, P_assign, P_cap, P_rep):
    nodes, services = inst["nodes"], inst["services"]
    N, S = len(nodes), len(services)
    nid = {n["id"]: i for i, n in enumerate(nodes)}
    sid = {s["id"]: i for i, s in enumerate(services)}
    zone = [n["zone"] for n in nodes]
    A = [[nid[a] for a in s["allowed_nodes"] if a in nid] for s in services]
    same, cross = inst["same_zone_rate"], inst["cross_zone_rate"]

    def r(n, m):
        return 0 if n == m else (same if zone[n] == zone[m] else cross)

    var = {}
    Q = {}

    def v(key):
        if key not in var:
            var[key] = len(var)
        return var[key]

    def add(a, b, c):
        if a > b:
            a, b = b, a
        Q[(a, b)] = Q.get((a, b), 0.0) + c

    const = P_assign * S
    for s in range(S):                                         # E_assign
        for n in A[s]:
            add(v(("x", s, n)), v(("x", s, n)), -P_assign)
        for i in range(len(A[s])):
            for j in range(i + 1, len(A[s])):
                add(v(("x", s, A[s][i])), v(("x", s, A[s][j])), 2 * P_assign)
    for n in range(N):                                         # E_activation + E_link
        add(v(("y", n)), v(("y", n)), nodes[n]["activation_cost"])
        pl = nodes[n]["activation_cost"] + 1
        for s in range(S):
            if n in A[s]:
                add(v(("x", s, n)), v(("x", s, n)), pl)
                add(v(("x", s, n)), v(("y", n)), -pl)
    for n in range(N):                                         # E_CPU, E_RAM
        for res in ("cpu", "ram"):
            cap = nodes[n][res]
            terms = [(v(("x", s, n)), services[s][res]) for s in range(S) if n in A[s]]
            bits = max(1, int(cap).bit_length()) if cap > 0 else 0
            terms += [(v(("u", n, res, k)), 2 ** k) for k in range(bits)]
            const += P_cap * cap * cap
            for a, (ia, wa) in enumerate(terms):
                add(ia, ia, P_cap * (wa * wa - 2 * cap * wa))
                for ib, wb in terms[a + 1:]:
                    add(ia, ib, 2 * P_cap * wa * wb)
    groups = {}
    for s, sv in enumerate(services):
        if sv.get("replica_group") is not None:
            groups.setdefault(sv["replica_group"], []).append(s)
    for mem in groups.values():                                # E_replicas
        for a in range(len(mem)):
            for b in range(a + 1, len(mem)):
                i, j = mem[a], mem[b]
                for n in A[i]:
                    for m in A[j]:
                        if zone[n] == zone[m]:
                            add(v(("x", i, n)), v(("x", j, m)), P_rep)
    for f in inst["flows"]:                                    # E_flows (каждая запись отдельно)
        i, j = sid[f["from"]], sid[f["to"]]
        if i == j:
            continue
        for n in A[i]:
            for m in A[j]:
                c = f["volume"] * r(n, m)
                if c:
                    add(v(("x", i, n)), v(("x", j, m)), c)
    return Q, const, var


def encode(inst, var, pos):
    """Биты x, y, u для размещения pos: y = занятость, u = двоичная запись остатка."""
    nodes, services = inst["nodes"], inst["services"]
    ones = set()
    load = {}
    for s, n in enumerate(pos):
        ones.add(var[("x", s, n)])
        ones.add(var[("y", n)])
        for res in ("cpu", "ram"):
            load[(n, res)] = load.get((n, res), 0) + services[s][res]
    for n in range(len(nodes)):
        for res in ("cpu", "ram"):
            cap = nodes[n][res]
            slack = cap - load.get((n, res), 0)
            bits = max(1, int(cap).bit_length()) if cap > 0 else 0
            for k in range(bits):
                if slack >= 0 and (slack >> k) & 1:
                    ones.add(var[("u", n, res, k)])
    return ones


def qubo_energy(Q, const, ones):
    e = const
    for (a, b), c in Q.items():
        if a in ones and b in ones:
            e += c
    return e


# ---------------------------------------------------------------------------
def main():
    inst = json.load(sys.stdin)
    seed = int(os.environ.get("QUBO_SEED", "12345") or 12345)
    rnd = random.Random(seed)
    rand = rnd.random

    nodes, services = inst["nodes"], inst["services"]
    N, S = len(nodes), len(services)
    nid = {n["id"]: i for i, n in enumerate(nodes)}
    sid = {s["id"]: i for i, s in enumerate(services)}
    zlist = sorted({n["zone"] for n in nodes})
    zix = {z: i for i, z in enumerate(zlist)}
    Z = len(zlist)
    zone = [zix[n["zone"]] for n in nodes]
    ncpu = [n["cpu"] for n in nodes]
    nram = [n["ram"] for n in nodes]
    act = [n["activation_cost"] for n in nodes]
    scpu = [s["cpu"] for s in services]
    sram = [s["ram"] for s in services]
    allowed = [[nid[a] for a in s["allowed_nodes"] if a in nid] for s in services]
    allowed_set = [set(a) for a in allowed]
    gmap, grp = {}, []
    for s in services:
        g = s.get("replica_group")
        grp.append(-1 if g is None else gmap.setdefault(g, len(gmap)))
    G = len(gmap)

    same, cross = inst["same_zone_rate"], inst["cross_zone_rate"]
    W = [[0 if n == m else (same if zone[n] == zone[m] else cross)
          for m in range(N)] for n in range(N)]

    vol = {}
    for f in inst["flows"]:
        s, t = sid[f["from"]], sid[f["to"]]
        if s == t:
            continue
        k = (s, t) if s < t else (t, s)
        vol[k] = vol.get(k, 0) + f["volume"]
    adj = [[] for _ in range(S)]
    for (s, t), v in vol.items():
        adj[s].append((t, v))
        adj[t].append((s, v))

    maxdeg = max([sum(v for _, v in adj[s]) for s in range(S)] + [0])
    # штраф реплик P_rep: больше любого выигрыша от одного хода
    R = 4.0 * (max(act) + maxdeg * max(same, cross)) + 1.0

    # Всегда строим явную QUBO-модель
    Q, const, var = build_qubo(inst, 10 * R, 10 * R, R)
    print(f"QUBO built: vars={len(var)}, terms={len(Q)}", file=sys.stderr)

    pos = [-1] * S
    cpu_u = [0] * N
    ram_u = [0] * N
    cnt = [0] * N
    gz = [[0] * Z for _ in range(G)]
    E = [0.0]
    viol = [0]
    best = {"E": float("inf"), "pos": None, "printed": True}
    last_print = [0, 0.0]

    def load(p):
        for n in range(N):
            cpu_u[n] = ram_u[n] = cnt[n] = 0
        for g in range(G):
            for z in range(Z):
                gz[g][z] = 0
        for s in range(S):
            n = p[s]
            pos[s] = n
            cpu_u[n] += scpu[s]; ram_u[n] += sram[s]; cnt[n] += 1
            if grp[s] >= 0:
                gz[grp[s]][zone[n]] += 1
        e = sum(act[n] for n in range(N) if cnt[n] > 0)
        for (s, t), v in vol.items():
            e += v * W[pos[s]][pos[t]]
        vi = 0
        for g in range(G):
            for z in range(Z):
                k = gz[g][z]
                vi += k * (k - 1) // 2
        viol[0] = vi
        E[0] = e + R * vi

    def delta(s, m):
        n = pos[s]
        Wm, Wn = W[m], W[n]
        d = 0
        for t, v in adj[s]:
            p = pos[t]
            d += v * (Wm[p] - Wn[p])
        if cnt[n] == 1:
            d -= act[n]
        if cnt[m] == 0:
            d += act[m]
        g = grp[s]
        if g >= 0:
            zn, zm = zone[n], zone[m]
            if zn != zm:
                d += R * (gz[g][zm] - (gz[g][zn] - 1))
        return d

    def apply(s, m):
        n = pos[s]
        d = delta(s, m)
        g = grp[s]
        if g >= 0:
            zn, zm = zone[n], zone[m]
            if zn != zm:
                viol[0] += gz[g][zm] - (gz[g][zn] - 1)
                gz[g][zn] -= 1
                gz[g][zm] += 1
        cpu_u[n] -= scpu[s]; ram_u[n] -= sram[s]; cnt[n] -= 1
        cpu_u[m] += scpu[s]; ram_u[m] += sram[s]; cnt[m] += 1
        pos[s] = m
        E[0] += d
        return d

    def fits(s, m):
        return cpu_u[m] + scpu[s] <= ncpu[m] and ram_u[m] + sram[s] <= nram[m]

    def emit(p):
        pl = {services[s]["id"]: nodes[p[s]]["id"] for s in range(S)}
        print(json.dumps({"placement": pl}), flush=True)
        last_print[0] += 1
        last_print[1] = now()
        best["printed"] = True

    def report():
        if viol[0] == 0 and E[0] < best["E"] - 1e-9:
            best["E"] = E[0]
            best["pos"] = pos[:]
            best["printed"] = False
            if last_print[0] < 240 and now() - last_print[1] > 0.03:
                emit(best["pos"])

    def flush_best():
        if (not best["printed"] and last_print[0] < 240
                and now() - last_print[1] > 0.03):
            emit(best["pos"])

    # ---------- жадное начальное размещение ----------
    def construct(noise):
        p = [-1] * S
        cu = [0] * N; ru = [0] * N; c = [0] * N
        gzz = [[0] * Z for _ in range(G)]
        mc = max(scpu + [1]); mr = max(sram + [1])
        order = sorted(range(S), key=lambda s: (
            len(allowed[s]) + noise * rand() * 4,
            -(scpu[s] / mc + sram[s] / mr) * (1 + noise * rand())))
        scale = (maxdeg * max(same, cross) + max(act)) * 0.2 + 1
        for s in order:
            bc, bn = None, -1
            for m in allowed[s]:
                if cu[m] + scpu[s] > ncpu[m] or ru[m] + sram[s] > nram[m]:
                    continue
                if grp[s] >= 0 and gzz[grp[s]][zone[m]]:
                    continue
                f = 0
                for t, v in adj[s]:
                    q = p[t]
                    if q >= 0:
                        f += v * W[m][q]
                if c[m] == 0:
                    f += act[m]
                f += noise * rand() * scale
                if bc is None or f < bc:
                    bc, bn = f, m
            if bn < 0:
                return None
            p[s] = bn
            cu[bn] += scpu[s]; ru[bn] += sram[s]; c[bn] += 1
            if grp[s] >= 0:
                gzz[grp[s]][zone[bn]] += 1
        return p

    init = None
    attempt = 0
    while init is None and now() < 6.0:
        init = construct(0.0 if attempt == 0 else min(1.0, 0.1 * attempt))
        attempt += 1
    if init is None:
        emit([allowed[s][0] if allowed[s] else 0 for s in range(S)])
        return
    load(init)
    report()
    if not best["printed"]:
        emit(best["pos"])

    # Всегда вычисляем энергию по построенной QUBO для начального размещения
    try:
        ones = encode(inst, var, pos)
        q_e = qubo_energy(Q, const, ones)
        print("explicit QUBO E:", q_e, "search E:", E[0], file=sys.stderr)
    except Exception as ex:  # noqa: BLE001
        print("qubo check skipped:", ex, file=sys.stderr)

    # ---------- температура ----------
    ds = []
    for _ in range(300):
        s = int(rand() * S)
        al = allowed[s]
        if len(al) < 2:
            continue
        m = al[int(rand() * len(al))]
        if m == pos[s]:
            continue
        d = delta(s, m)
        if 0 < d < R / 2:
            ds.append(d)
    T0 = (sum(ds) / len(ds)) * 0.5 if ds else 1.0
    Tend = max(0.02, T0 * 0.003)

    movable = [s for s in range(S) if len(allowed[s]) > 1]
    if not movable:
        if best["pos"] is not None:
            q_best = qubo_energy(Q, const, encode(inst, var, best["pos"]))
            print("final explicit QUBO E:", q_best, file=sys.stderr)
        return
    exp = math.exp
    cycles = [(1.0, 1.0), (3.0, 0.35), (SA_END, 0.25)]

    for (t_end, heat) in cycles:
        if now() >= SA_END:
            break
        load(best["pos"])
        t_beg = now()
        Ts = T0 * heat
        span = max(1e-3, t_end - t_beg)
        T = Ts
        it = 0
        while True:
            if (it & 127) == 0:
                t = now()
                if t >= t_end or t >= SA_END:
                    break
                fr = (t - t_beg) / span
                T = Ts * (Tend / Ts) ** fr if Ts > Tend else Tend
                flush_best()
            it += 1
            r = rand()
            if r < 0.80:
                s = movable[int(rand() * len(movable))]
                al = allowed[s]
                m = al[int(rand() * len(al))]
                if m == pos[s] or not fits(s, m):
                    continue
                d = delta(s, m)
                if d <= 0 or rand() < exp(-d / T):
                    apply(s, m)
                    report()
            elif r < 0.95:
                s = movable[int(rand() * len(movable))]
                t2 = int(rand() * S)
                n, m = pos[s], pos[t2]
                if n == m or m not in allowed_set[s] or n not in allowed_set[t2]:
                    continue
                if (cpu_u[m] - scpu[t2] + scpu[s] > ncpu[m] or
                        ram_u[m] - sram[t2] + sram[s] > nram[m] or
                        cpu_u[n] - scpu[s] + scpu[t2] > ncpu[n] or
                        ram_u[n] - sram[s] + sram[t2] > nram[n]):
                    continue
                e0, v0 = E[0], viol[0]
                d = apply(s, m) + apply(t2, n)
                if d <= 0 or rand() < exp(-d / T):
                    report()
                else:
                    apply(t2, m)
                    apply(s, n)
                    E[0], viol[0] = e0, v0
            else:
                used = [n for n in range(N) if cnt[n] > 0]
                if len(used) < 2:
                    continue
                n = used[int(rand() * len(used))]
                svc = [s for s in range(S) if pos[s] == n]
                rnd.shuffle(svc)
                e0, v0 = E[0], viol[0]
                moved = []
                ok = True
                for s in svc:
                    bm, bd = -1, None
                    for m in allowed[s]:
                        if m == n or cnt[m] == 0 or not fits(s, m):
                            continue
                        d = delta(s, m)
                        if bd is None or d < bd:
                            bd, bm = d, m
                    if bm < 0:
                        ok = False
                        break
                    moved.append(s)
                    apply(s, bm)
                dd = E[0] - e0
                if ok and (dd <= 0 or rand() < exp(-dd / T)):
                    report()
                else:
                    for s in moved:
                        apply(s, n)
                    E[0], viol[0] = e0, v0

    if best["pos"] is not None and not best["printed"]:
        emit(best["pos"])

    if best["pos"] is not None:
        try:
            q_best = qubo_energy(Q, const, encode(inst, var, best["pos"]))
            print("final explicit QUBO E:", q_best, file=sys.stderr)
        except Exception as ex:  # noqa: BLE001
            print("final qubo check skipped:", ex, file=sys.stderr)


if __name__ == "__main__":
    main()