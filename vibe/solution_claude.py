#!/usr/bin/env python3
"""
Размещение сервисов: QUBO + отжиг по приращению энергии.

QUBO-модель (бинарные переменные)
  x[s,n] = 1  — сервис s стоит на узле n (только для n из allowed_nodes[s])
  y[n]   = 1  — узел n включён
Энергия:
  E = A * sum_s (sum_n x[s,n] - 1)^2                 (ровно один узел на сервис)
    + sum_n activation_cost[n] * y[n]                (плата за узел)
    + P * sum_{s,n} x[s,n] * (1 - y[n])              (сервис на узле => y=1)
    + sum_{flow (s,t,v)} sum_{n,m} v * W[n][m] * x[s,n] * x[t,m]
         W[n][n]=0, W[n][m]=same_zone_rate (одна зона), cross_zone_rate (разные)
    + R * sum_{s<t, одна группа} sum_{n,m: zone(n)==zone(m)} x[s,n] * x[t,m]
         (две реплики группы в одной зоне — включая один и тот же узел)
Ограничения CPU/RAM выдерживаются допустимыми ходами (восстановление допустимости),
в QUBO они не кодируются.

Поиск (simulated annealing по этой энергии):
  * ход «переместить сервис» = сброс бита x[s,n] и установка x[s,m] — приращение
    энергии берётся из локальных полей QUBO: dE = h(s,m) - h(s,n), где
    h(s,k) = линейный член + sum (квадр. коэффициент * соседний бит);
    поскольку соседние x однозначно задаются позициями, поле считается по соседям потоков;
  * биты y[n] подстраиваются в оптимум (y=1 <=> на узле есть сервис), штраф P тогда 0;
  * ход «обмен двух сервисов» и «закрыть узел» — составные ходы из тех же приращений;
  * штраф R за реплики входит в приращение; A=0 на ходах, сохраняющих one-hot.
Функции build_qubo / qubo_energy ниже строят явную матрицу и сверяют её с
инкрементальной энергией при QUBO_DEBUG=1.
"""
import json
import math
import os
import random
import sys
import time

T0_PROC = time.perf_counter()
SA_END = 9.0       # конец отжига, с от старта
HARD_END = 9.3


def now():
    return time.perf_counter() - T0_PROC


def build_qubo(inst, W, R, A, P):
    """Явная QUBO: словарь {(i,j): coef} и константа. Для проверки/документации."""
    nodes, services = inst["nodes"], inst["services"]
    nid = {n["id"]: i for i, n in enumerate(nodes)}
    Q = {}
    var = {}

    def v(key):
        if key not in var:
            var[key] = len(var)
        return var[key]

    def add(a, b, c):
        if a > b:
            a, b = b, a
        Q[(a, b)] = Q.get((a, b), 0.0) + c

    const = 0.0
    for n in range(len(nodes)):
        add(v(("y", n)), v(("y", n)), nodes[n]["activation_cost"])
    allowed = []
    for si, s in enumerate(services):
        al = [nid[a] for a in s["allowed_nodes"] if a in nid]
        allowed.append(al)
        const += A
        for n in al:
            add(v(("x", si, n)), v(("x", si, n)), -A + P)
            add(v(("x", si, n)), v(("y", n)), -P)
        for i in range(len(al)):
            for j in range(i + 1, len(al)):
                add(v(("x", si, al[i])), v(("x", si, al[j])), 2 * A)
    sid = {s["id"]: i for i, s in enumerate(services)}
    for f in inst["flows"]:
        s, t = sid[f["from"]], sid[f["to"]]
        if s == t:
            continue
        for n in allowed[s]:
            for m in allowed[t]:
                if W[n][m]:
                    add(v(("x", s, n)), v(("x", t, m)), f["volume"] * W[n][m])
    zone = [n["zone"] for n in nodes]
    for s in range(len(services)):
        for t in range(s + 1, len(services)):
            g = services[s].get("replica_group")
            if g is not None and g == services[t].get("replica_group"):
                for n in allowed[s]:
                    for m in allowed[t]:
                        if zone[n] == zone[m]:
                            add(v(("x", s, n)), v(("x", t, m)), R)
    return Q, const, var


def qubo_energy(Q, const, var, pos, nn):
    ones = {var[("x", s, p)] for s, p in enumerate(pos)}
    used = {p for p in pos}
    for n in used:
        ones.add(var[("y", n)])
    e = const
    for (a, b), c in Q.items():
        if a in ones and b in ones:
            e += c
    return e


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
    gmap = {}
    grp = []
    for s in services:
        g = s.get("replica_group")
        if g is None:
            grp.append(-1)
        else:
            grp.append(gmap.setdefault(g, len(gmap)))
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
    adjt = [[] for _ in range(S)]
    adjv = [[] for _ in range(S)]
    for (s, t), v in vol.items():
        adjt[s].append(t); adjv[s].append(v)
        adjt[t].append(s); adjv[t].append(v)
    adj = [list(zip(adjt[s], adjv[s])) for s in range(S)]

    maxdeg = max([sum(adjv[s]) for s in range(S)] + [0])
    R = 4.0 * (max(act) + maxdeg * max(same, cross)) + 1.0

    # ---------- состояние ----------
    pos = [-1] * S
    cpu_u = [0] * N
    ram_u = [0] * N
    cnt = [0] * N
    gz = [[0] * Z for _ in range(G)]
    E = [0.0]
    viol = [0]
    best = {"E": float("inf"), "pos": None}
    printed = [0, 0.0]  # число строк, время последней печати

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

    def field(s, m):
        Wm = W[m]
        tot = 0
        for t, v in adj[s]:
            p = pos[t]
            if p >= 0:
                tot += v * Wm[p]
        return tot

    def delta(s, m):
        """Приращение QUBO-энергии при x[s,pos]=0, x[s,m]=1 (+ оптимальные y)."""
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

    def report(force=False):
        if viol[0] == 0 and E[0] < best["E"] - 1e-9:
            best["E"] = E[0]
            best["pos"] = pos[:]
            t = now()
            if printed[0] < 240 and (t - printed[1] > 0.03 or force):
                emit(best["pos"])

    def emit(p):
        pl = {services[s]["id"]: nodes[p[s]]["id"] for s in range(S)}
        print(json.dumps({"placement": pl}), flush=True)
        printed[0] += 1
        printed[1] = now()

    # ---------- жадное начальное решение ----------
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
            bestc, bestn = None, -1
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
                if bestc is None or f < bestc:
                    bestc, bestn = f, m
            if bestn < 0:
                return None
            p[s] = bestn
            cu[bestn] += scpu[s]; ru[bestn] += sram[s]; c[bestn] += 1
            if grp[s] >= 0:
                gzz[grp[s]][zone[bestn]] += 1
        return p

    init = None
    attempt = 0
    while init is None and now() < 6.0:
        init = construct(0.0 if attempt == 0 else min(1.0, 0.1 * attempt))
        attempt += 1
    if init is None:
        # аварийный вариант: ничего допустимого не нашли
        p = [allowed[s][0] if allowed[s] else 0 for s in range(S)]
        emit(p)
        return
    load(init)
    report(force=True)

    if os.environ.get("QUBO_DEBUG"):
        Q, const, var = build_qubo(inst, W, R, 10 * R, 10 * R)
        print("explicit QUBO E:", qubo_energy(Q, const, var, pos, N),
              "incremental E:", E[0], file=sys.stderr)

    # ---------- отжиг ----------
    # оценка шкалы температуры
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

    cycles = [(1.0, 1.0), (3.0, 0.35), (SA_END, 0.25)]
    nodes_idx = list(range(N))
    movable = [s for s in range(S) if len(allowed[s]) > 1]
    if not movable:
        return
    exp = math.exp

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
                if n == m or m not in allowed[s] or n not in allowed[t2]:
                    continue
                if (cpu_u[m] - scpu[t2] + scpu[s] > ncpu[m] or
                        ram_u[m] - sram[t2] + sram[s] > nram[m] or
                        cpu_u[n] - scpu[s] + scpu[t2] > ncpu[n] or
                        ram_u[n] - sram[s] + sram[t2] > nram[n]):
                    continue
                e0, v0 = E[0], viol[0]
                d1 = apply(s, m)
                d2 = apply(t2, n)
                d = d1 + d2
                if d <= 0 or rand() < exp(-d / T):
                    report()
                else:
                    apply(t2, m)
                    apply(s, n)
                    E[0], viol[0] = e0, v0
            else:
                # закрыть узел: перенести все его сервисы на другие включённые узлы
                used = [n for n in nodes_idx if cnt[n] > 0]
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
                if ok and (E[0] - e0 <= 0 or rand() < exp(-(E[0] - e0) / T)):
                    report()
                else:
                    for s in reversed(moved):
                        pass
                    # откат: возвращаем всех на n (порядок не важен — состояние восстановимо)
                    for s in moved:
                        apply(s, n)
                    E[0], viol[0] = e0, v0

    if best["pos"] is not None:
        emit(best["pos"])


if __name__ == "__main__":
    main()