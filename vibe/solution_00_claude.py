#!/usr/bin/env python3
"""
Размещение сервисов: QUBO из reflections.ipynb, поиск ЧИТАЕТ КОЭФФИЦИЕНТЫ этой QUBO.

БИТЫ
  x[s,n]   сервис s на узле n (n из allowed_nodes[s])
  y[n]     узел n включён
  u[n,r,k] биты слэка ресурса r (cpu/ram) узла n: su[n,r] = sum_k 2^k u[n,r,k]

ЭНЕРГИЯ (всегда строится при запуске, build_qubo)
  E = PA*sum_s (sum_n x[s,n]-1)^2                     assign
    + sum_n act[n]*y[n]                               activation
    + sum_n PL[n]*sum_s x[s,n]*(1-y[n]),  PL=act+1    link
    + PC*sum_{n,r} (sum_s w[s,r] x[s,n] + su[n,r] - CAP[n,r])^2     CPU, RAM
    + PR*sum_{i<j одна группа} sum_{zone(n)=zone(m)} x[i,n] x[j,m]  replicas
    + sum_{записи (i,j,v)} v*sum_{n,m} r(n,m) x[i,n] x[j,m]         flows
  Для допустимого размещения E = стоимость задачи.

ГДЕ QUBO ИСПОЛЬЗУЕТСЯ В ПОИСКЕ
  lin[i]   линейные коэффициенты;  rows[i][j]  квадратичные коэффициенты x-битов
  (assign, link, replicas, flows хранятся явно как словари).
  Поле бита:  h_i = lin[i] + sum_{j включён} rows[i][j]   -> функция field().
  Энергия слагаемых CPU/RAM — квадрат линейной формы; её коэффициенты
  lin_i = PC*(w^2-2*CAP*w), Q_ij = 2*PC*w_i*w_j (плотная матрица) считаются в
  свёрнутом виде PC*(L + su - CAP)^2 — это тот же полином, см. group_energy().
  Приращение любого хода = сумма полей флипаемых битов (по очереди) + приращение
  энергии групп CPU/RAM. Метрополис работает ТОЛЬКО с этим приращением.
  Ходы: переместить сервис (флипы x[s,n]->0, x[s,m]->1, y при необходимости, слэк
  пересчитывается в остаток ресурса), обмен двух сервисов, закрыть узел.
  Предпроверка «влезает по CPU/RAM» — это тот же знак dE_cap>0 (рост >= PC), взятый
  заранее для скорости (восстановление допустимости).

QUBO_DEBUG=1: явная плотная QUBO (build_qubo_dense) сверяется с энергией поиска.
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
# Явная плотная QUBO (для проверки): {(i,j): coef}, константа, индексы
# ---------------------------------------------------------------------------
def build_qubo_dense(inst, PA, PC, PR):
    nodes, services = inst["nodes"], inst["services"]
    N, S = len(nodes), len(services)
    nid = {n["id"]: i for i, n in enumerate(nodes)}
    sid = {s["id"]: i for i, s in enumerate(services)}
    zone = [n["zone"] for n in nodes]
    A = [[nid[a] for a in s["allowed_nodes"] if a in nid] for s in services]
    same, cross = inst["same_zone_rate"], inst["cross_zone_rate"]

    def r(n, m):
        return 0 if n == m else (same if zone[n] == zone[m] else cross)

    var, Q = {}, {}

    def v(key):
        if key not in var:
            var[key] = len(var)
        return var[key]

    def add(a, b, c):
        if a > b:
            a, b = b, a
        Q[(a, b)] = Q.get((a, b), 0) + c

    const = PA * S
    for s in range(S):
        for n in A[s]:
            add(v(("x", s, n)), v(("x", s, n)), -PA)
        for i in range(len(A[s])):
            for j in range(i + 1, len(A[s])):
                add(v(("x", s, A[s][i])), v(("x", s, A[s][j])), 2 * PA)
    for n in range(N):
        add(v(("y", n)), v(("y", n)), nodes[n]["activation_cost"])
        pl = nodes[n]["activation_cost"] + 1
        for s in range(S):
            if n in A[s]:
                add(v(("x", s, n)), v(("x", s, n)), pl)
                add(v(("x", s, n)), v(("y", n)), -pl)
    for n in range(N):
        for res in ("cpu", "ram"):
            cap = nodes[n][res]
            terms = [(v(("x", s, n)), services[s][res]) for s in range(S) if n in A[s]]
            terms += [(v(("u", n, res, k)), 2 ** k) for k in range(int(cap).bit_length())]
            const += PC * cap * cap
            for a, (ia, wa) in enumerate(terms):
                add(ia, ia, PC * (wa * wa - 2 * cap * wa))
                for ib, wb in terms[a + 1:]:
                    add(ia, ib, 2 * PC * wa * wb)
    groups = {}
    for s, sv in enumerate(services):
        if sv.get("replica_group") is not None:
            groups.setdefault(sv["replica_group"], []).append(s)
    for mem in groups.values():
        for a in range(len(mem)):
            for b in range(a + 1, len(mem)):
                i, j = mem[a], mem[b]
                for n in A[i]:
                    for m in A[j]:
                        if zone[n] == zone[m]:
                            add(v(("x", i, n)), v(("x", j, m)), PR)
    for f in inst["flows"]:
        i, j = sid[f["from"]], sid[f["to"]]
        if i == j:
            continue
        for n in A[i]:
            for m in A[j]:
                c = f["volume"] * r(n, m)
                if c:
                    add(v(("x", i, n)), v(("x", j, m)), c)
    return Q, const, var


def encode_bits(inst, var, pos):
    nodes, services = inst["nodes"], inst["services"]
    ones, load = set(), {}
    for s, n in enumerate(pos):
        ones.add(var[("x", s, n)])
        ones.add(var[("y", n)])
        for res in ("cpu", "ram"):
            load[(n, res)] = load.get((n, res), 0) + services[s][res]
    for n in range(len(nodes)):
        for res in ("cpu", "ram"):
            slack = nodes[n][res] - load.get((n, res), 0)
            for k in range(int(nodes[n][res]).bit_length()):
                if slack >= 0 and (slack >> k) & 1:
                    ones.add(var[("u", n, res, k)])
    return ones


def dense_energy(Q, const, ones):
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

    best = {"E": float("inf"), "pos": None, "printed": True}
    last_print = [0, 0.0]

    def emit(p):
        pl = {services[s]["id"]: nodes[p[s]]["id"] for s in range(S)}
        print(json.dumps({"placement": pl}), flush=True)
        last_print[0] += 1
        last_print[1] = now()
        best["printed"] = True

    # агрегированные потоки (только для масштаба штрафов и жадного старта)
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
    Mscale = max(act) + maxdeg * max(same, cross)
    PR = int(4 * Mscale) + 1
    PA = PR
    PC = 2 * PR

    # ---------- жадный старт (допустимое решение сразу, до построения QUBO) ----------
    def construct(noise):
        p = [-1] * S
        cu = [0] * N; ru = [0] * N; c = [0] * N
        gzz = [[0] * Z for _ in range(G)]
        mc = max(scpu + [1]); mr = max(sram + [1])
        order = sorted(range(S), key=lambda s: (
            len(allowed[s]) + noise * rand() * 4,
            -(scpu[s] / mc + sram[s] / mr) * (1 + noise * rand())))
        scale = Mscale * 0.2 + 1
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
    emit(init)
    best["pos"] = init[:]

    # ---------- построение QUBO: lin, rows, индексы битов ----------
    xv = []
    nx = 0
    for s in range(S):
        d = {}
        for n in allowed[s]:
            d[n] = nx
            nx += 1
        xv.append(d)
    yidx = [nx + n for n in range(N)]
    nv = nx + N
    lin = [0] * nv
    rows = [{} for _ in range(nx)]
    PL = [act[n] + 1 for n in range(N)]
    Qyx = [-PL[n] for n in range(N)]               # коэффициент пары (x[s,n], y[n])

    for n in range(N):
        lin[yidx[n]] = act[n]                      # activation
    for s in range(S):                             # assign + link
        ids = [xv[s][n] for n in allowed[s]]
        for n in allowed[s]:
            i = xv[s][n]
            lin[i] = -PA + PL[n]
            rows[i][yidx[n]] = Qyx[n]
        for a in range(len(ids)):
            ra = rows[ids[a]]
            for b in range(a + 1, len(ids)):
                ra[ids[b]] = 2 * PA
                rows[ids[b]][ids[a]] = 2 * PA
    for (s, t), v in vol.items():                  # flows: v * r(n,m)
        ds, dt = xv[s], xv[t]
        for n in allowed[s]:
            i = ds[n]
            ri = rows[i]
            Wn = W[n]
            for m in allowed[t]:
                c = v * Wn[m]
                if c:
                    j = dt[m]
                    ri[j] = ri.get(j, 0) + c
                    rj = rows[j]
                    rj[i] = rj.get(i, 0) + c
    members = {}
    for s in range(S):
        if grp[s] >= 0:
            members.setdefault(grp[s], []).append(s)
    for mem in members.values():                   # replicas: PR для пар в одной зоне
        for a in range(len(mem)):
            for b in range(a + 1, len(mem)):
                s, t = mem[a], mem[b]
                for n in allowed[s]:
                    i = xv[s][n]
                    for m in allowed[t]:
                        if zone[n] == zone[m]:
                            j = xv[t][m]
                            rows[i][j] = rows[i].get(j, 0) + PR
                            rows[j][i] = rows[j].get(i, 0) + PR
    rel = [{t for t, _ in adj[s]} for s in range(S)]
    for mem in members.values():
        for s in mem:
            rel[s].update(t for t in mem if t != s)
    rel = [list(r_) for r_ in rel]

    # ---------- состояние (биты) ----------
    pos = [-1] * S
    onv = [[] for _ in range(S)]                   # включённые x-биты сервиса
    zy = [0] * N                                   # биты y
    cnt = [0] * N
    Lc = [0] * N; Lr = [0] * N                     # зафиксированные нагрузки
    suc = [0] * N; sur = [0] * N                   # значения слэка sum 2^k u_k
    Wc = [0] * N; Wr = [0] * N                     # рабочие нагрузки внутри хода
    gz = [[0] * Z for _ in range(G)]
    viol = [0]
    E = [0.0]

    def group_energy(L, su, cap):                  # PC*(sum w x + sum 2^k u - CAP)^2
        d = L + su - cap
        return PC * d * d

    def load(p):
        for n in range(N):
            cnt[n] = 0; zy[n] = 0; Wc[n] = Wr[n] = 0
        for g in range(G):
            for z in range(Z):
                gz[g][z] = 0
        for s in range(S):
            n = p[s]
            pos[s] = n
            onv[s] = [xv[s][n]]
            cnt[n] += 1; zy[n] = 1
            Wc[n] += scpu[s]; Wr[n] += sram[s]
            if grp[s] >= 0:
                gz[grp[s]][zone[n]] += 1
        for n in range(N):
            Lc[n], Lr[n] = Wc[n], Wr[n]
            suc[n] = max(0, ncpu[n] - Lc[n])       # слэк = остаток ресурса
            sur[n] = max(0, nram[n] - Lr[n])
        vi = 0
        for g in range(G):
            for z in range(Z):
                k = gz[g][z]
                vi += k * (k - 1) // 2
        viol[0] = vi
        E[0] = full_energy()

    def full_energy():
        """E по коэффициентам QUBO: константа + lin + пары + группы CPU/RAM."""
        e = PA * S
        for n in range(N):
            if zy[n]:
                e += lin[yidx[n]]
        for s in range(S):
            for i in onv[s]:
                e += lin[i]
                ri = rows[i]
                n = pos[s]
                if zy[n]:
                    e += ri.get(yidx[n], 0)
                for t in rel[s]:
                    if t > s:
                        for j in onv[t]:
                            e += ri.get(j, 0)
        for n in range(N):
            e += group_energy(Lc[n], suc[n], ncpu[n])
            e += group_energy(Lr[n], sur[n], nram[n])
        return e

    def field(s, i, node):
        """h_i = lin[i] + sum_{j включён} Q_ij  (кроме CPU/RAM-групп)."""
        g = rows[i].get
        tot = lin[i]
        for j in onv[s]:
            if j != i:
                tot += g(j, 0)
        for t in rel[s]:
            for j in onv[t]:
                tot += g(j, 0)
        if zy[node]:
            tot += g(yidx[node], 0)
        return tot

    def flips(s, m):
        """Флипы битов хода s: pos -> m. Возвращает dE (без групп CPU/RAM)."""
        n = pos[s]
        i_n, i_m = xv[s][n], xv[s][m]
        dE = 0
        if cnt[m] == 0:                            # y[m]: 0 -> 1
            dE += lin[yidx[m]] + Qyx[m] * cnt[m]
            zy[m] = 1
        dE += field(s, i_m, m)                     # x[s,m]: 0 -> 1
        onv[s].append(i_m)
        cnt[m] += 1
        dE -= field(s, i_n, n)                     # x[s,n]: 1 -> 0
        onv[s].remove(i_n)
        cnt[n] -= 1
        if cnt[n] == 0:                            # y[n]: 1 -> 0
            dE -= lin[yidx[n]] + Qyx[n] * cnt[n]
            zy[n] = 0
        g = grp[s]
        if g >= 0:
            zn, zm = zone[n], zone[m]
            if zn != zm:
                viol[0] += gz[g][zm] - (gz[g][zn] - 1)
                gz[g][zn] -= 1
                gz[g][zm] += 1
        Wc[n] -= scpu[s]; Wr[n] -= sram[s]
        Wc[m] += scpu[s]; Wr[m] += sram[s]
        pos[s] = m
        return dE

    def raw_back(s, n):
        """Откат флипов: состояние битов без пересчёта энергии."""
        m = pos[s]
        i_n, i_m = xv[s][n], xv[s][m]
        onv[s].append(i_n)
        onv[s].remove(i_m)
        cnt[n] += 1
        cnt[m] -= 1
        zy[n] = 1
        if cnt[m] == 0:
            zy[m] = 0
        g = grp[s]
        if g >= 0:
            zn, zm = zone[n], zone[m]
            if zn != zm:
                viol[0] += gz[g][zn] - (gz[g][zm] - 1)
                gz[g][zn] += 1
                gz[g][zm] -= 1
        Wc[m] -= scpu[s]; Wr[m] -= sram[s]
        Wc[n] += scpu[s]; Wr[n] += sram[s]
        pos[s] = n

    def cap_dE(touched):
        d = 0
        for k in touched:
            sc = ncpu[k] - Wc[k]
            sr = nram[k] - Wr[k]
            d += group_energy(Wc[k], max(0, sc), ncpu[k]) - group_energy(Lc[k], suc[k], ncpu[k])
            d += group_energy(Wr[k], max(0, sr), nram[k]) - group_energy(Lr[k], sur[k], nram[k])
        return d

    def commit(touched):
        for k in touched:
            Lc[k], Lr[k] = Wc[k], Wr[k]
            suc[k] = max(0, ncpu[k] - Lc[k])
            sur[k] = max(0, nram[k] - Lr[k])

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

    load(init)
    best["E"] = E[0]
    best["pos"] = init[:]

    if os.environ.get("QUBO_DEBUG"):
        try:
            Q, const, var = build_qubo_dense(inst, PA, PC, PR)
            ones = encode_bits(inst, var, pos)
            print("dense QUBO E:", dense_energy(Q, const, ones),
                  "search E:", E[0], file=sys.stderr)
        except Exception as ex:  # noqa: BLE001
            print("debug skipped:", ex, file=sys.stderr)

    # ---------- температура ----------
    ds = []
    for _ in range(300):
        s = int(rand() * S)
        al = allowed[s]
        if len(al) < 2:
            continue
        m = al[int(rand() * len(al))]
        if m == pos[s] or Wc[m] + scpu[s] > ncpu[m] or Wr[m] + sram[s] > nram[m]:
            continue
        n = pos[s]
        d = flips(s, m)
        raw_back(s, n)
        if 0 < d < PR / 2:
            ds.append(d)
    T0 = (sum(ds) / len(ds)) * 0.5 if ds else 1.0
    Tend = max(0.02, T0 * 0.003)

    movable = [s for s in range(S) if len(allowed[s]) > 1]
    if not movable:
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
            if (it & 63) == 0:
                t = now()
                if t >= t_end or t >= SA_END:
                    break
                fr = (t - t_beg) / span
                T = Ts * (Tend / Ts) ** fr if Ts > Tend else Tend
                flush_best()
            it += 1
            r = rand()
            if r < 0.80:                                   # переместить сервис
                s = movable[int(rand() * len(movable))]
                al = allowed[s]
                m = al[int(rand() * len(al))]
                n = pos[s]
                if m == n or Wc[m] + scpu[s] > ncpu[m] or Wr[m] + sram[s] > nram[m]:
                    continue
                d = flips(s, m) + cap_dE((n, m))
                if d <= 0 or rand() < exp(-d / T):
                    commit((n, m))
                    E[0] += d
                    report()
                else:
                    raw_back(s, n)
            elif r < 0.95:                                 # обмен двух сервисов
                s = movable[int(rand() * len(movable))]
                t2 = int(rand() * S)
                n, m = pos[s], pos[t2]
                if n == m or m not in allowed_set[s] or n not in allowed_set[t2]:
                    continue
                if (Wc[m] - scpu[t2] + scpu[s] > ncpu[m] or
                        Wr[m] - sram[t2] + sram[s] > nram[m] or
                        Wc[n] - scpu[s] + scpu[t2] > ncpu[n] or
                        Wr[n] - sram[s] + sram[t2] > nram[n]):
                    continue
                d = flips(s, m)
                d += flips(t2, n)
                d += cap_dE((n, m))
                if d <= 0 or rand() < exp(-d / T):
                    commit((n, m))
                    E[0] += d
                    report()
                else:
                    raw_back(t2, m)
                    raw_back(s, n)
            else:                                          # закрыть узел
                used = [k for k in range(N) if cnt[k] > 0]
                if len(used) < 2:
                    continue
                n = used[int(rand() * len(used))]
                svc = [s for s in range(S) if pos[s] == n]
                rnd.shuffle(svc)
                moved, touched, tot, ok = [], {n}, 0, True
                for s in svc:
                    bm, bd = -1, None
                    for m in allowed[s]:
                        if m == n or cnt[m] == 0:
                            continue
                        if Wc[m] + scpu[s] > ncpu[m] or Wr[m] + sram[s] > nram[m]:
                            continue
                        dd = flips(s, m)
                        raw_back(s, n)
                        if bd is None or dd < bd:
                            bd, bm = dd, m
                    if bm < 0:
                        ok = False
                        break
                    tot += flips(s, bm)
                    moved.append(s)
                    touched.add(bm)
                if ok:
                    tot += cap_dE(touched)
                if ok and (tot <= 0 or rand() < exp(-tot / T)):
                    commit(touched)
                    E[0] += tot
                    report()
                else:
                    for s in moved:
                        raw_back(s, n)

    if os.environ.get("QUBO_DEBUG") and best["pos"] is not None:
        try:
            Q, const, var = build_qubo_dense(inst, PA, PC, PR)
            ones = encode_bits(inst, var, best["pos"])
            print("final: dense QUBO E:", dense_energy(Q, const, ones),
                  "search best E:", best["E"], file=sys.stderr)
        except Exception as ex:  # noqa: BLE001
            print("debug skipped:", ex, file=sys.stderr)

    if best["pos"] is not None and not best["printed"]:
        emit(best["pos"])


if __name__ == "__main__":
    main()