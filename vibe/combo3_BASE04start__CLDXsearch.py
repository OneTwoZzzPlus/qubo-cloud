#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cloud placement: QUBO + native simulated annealing (stdlib only).

QUBO-модель (двоичные переменные)
---------------------------------
  x[s,n] = 1  - сервис s стоит на узле n (n из allowed_nodes[s])
  y[n]   = 1  - узел n включён
  u[n,r,k]    - биты запаса ёмкости (r = cpu | ram), кодирование ограниченным двоичным

Энергия:
  E = sum_n act_n*y_n                                         (включение узлов)
    + sum_{потоки (a,b,v)} v * sum_{n!=m} R[zone n, zone m] * x[a,n]*x[b,m]   (трафик, R[n][n]=0)
    + A * sum_s (sum_n x[s,n] - 1)^2                          (ровно один узел)
    + L * sum_{s,n} x[s,n]*(1 - y[n])                         (y[n] >= x[s,n])
    + Pr * sum_g sum_z sum_{s<s' in g} X[s,z]*X[s',z]         (реплики: X[s,z]=sum_{n in z} x[s,n])
    + Pc * sum_{n,r} (sum_s d[s,r]*x[s,n] + sum_k w_k*u[n,r,k] - cap[n,r])^2   (ёмкость со слэком)

Поиск (anneal / apply / delta / evacuate) работает прямо на этой энергии:
  * ход "переселить сервис" = двойной флип x[s,a]:1->0, x[s,b]:0->1 (A-штраф всегда 0);
  * ход "обмен" = два таких флипа; "эвакуация узла" = серия двойных флипов;
  * y[n] и слэк-биты u исключаются точной минимизацией (y[n]=1 <=> узел занят;
    min_u (load+u-cap)^2 = max(0, load-cap)^2), поэтому L-штраф всегда 0;
  * локальные поля F[s][n] = sum_{t,m} Q[(s,n),(t,m)] * x[t,m] хранятся и обновляются
    инкрементально, приращение энергии двойного флипа = F[s][b]-F[s][a] + (поправки
    активации/ёмкости/реплик) - берётся из коэффициентов Q и решает приём хода
    по правилу Метрополиса. Для допустимых состояний E == стоимость задачи.
Запуск с --selftest строит явную QUBO и сверяет энергию.

Комбинация 3 (эксперимент): стартовое решение взято из 04_solution.py (BASE04,
multi-start noisy greedy — функция base04_initial, дословный порт на модель
CLDX); поисковый механизм (Search, anneal) не изменён. Если multi-start не
дал допустимого размещения, solve() откатывается к конструкции CLDX.
"""
import sys
import os
import json
import time
import math
import random
import heapq

_T0 = time.perf_counter()
DEADLINE = 9.25          # секунд от старта модуля (лимит судьи 10 c с запуском Python)
MAX_LINES = 240
PARAMS = dict(tmax=0.45, tmin=0.03, k0=1.0, kup=1.25, kdown=0.98, kmin=1.0, kmax=60.0, kc=0.5, kr=4.0, krun=20,
              p_dir=0.5, p_swap=0.12, p_evac=0.0015, dur0=0.7, growth=1.9, reheat=0.55)


def now():
    return time.perf_counter() - _T0


# --------------------------------------------------------------------------- модель
class Model:
    def __init__(self, inst):
        nodes = inst["nodes"]
        services = inst["services"]
        self.N = N = len(nodes)
        self.S = S = len(services)
        self.nid = [n["id"] for n in nodes]
        nidx = {n["id"]: i for i, n in enumerate(nodes)}
        zmap = {}
        self.nz = [zmap.setdefault(n["zone"], len(zmap)) for n in nodes]
        self.Z = max(1, len(zmap))
        self.act = [n["activation_cost"] for n in nodes]
        self.capC = [n["cpu"] for n in nodes]
        self.capR = [n["ram"] for n in nodes]
        self.sid = [s["id"] for s in services]
        sidx = {s["id"]: i for i, s in enumerate(services)}
        self.cpu = [s["cpu"] for s in services]
        self.ram = [s["ram"] for s in services]
        gmap = {}
        self.gi = []
        for s in services:
            g = s.get("replica_group")
            self.gi.append(-1 if g is None else gmap.setdefault(g, len(gmap)))
        self.G = len(gmap)
        self.allowed = []
        for i, s in enumerate(services):
            al = sorted({nidx[x] for x in s["allowed_nodes"] if x in nidx})
            fit = [n for n in al if self.cpu[i] <= self.capC[n] and self.ram[i] <= self.capR[n]]
            self.allowed.append(fit if fit else al)
        self.okm = []
        for al in self.allowed:
            row = [False] * N
            for n in al:
                row[n] = True
            self.okm.append(row)
        rs = inst["same_zone_rate"]
        rc = inst["cross_zone_rate"]
        self.rs, self.rc = rs, rc
        self.R = [[0 if n == k else (rs if self.nz[n] == self.nz[k] else rc) for k in range(N)]
                  for n in range(N)]
        W = [dict() for _ in range(S)]
        for f in inst["flows"]:
            a = sidx[f["from"]]
            b = sidx[f["to"]]
            if a != b:
                v = f["volume"]
                W[a][b] = W[a].get(b, 0) + v
                W[b][a] = W[b].get(a, 0) + v
        self.W = W
        self.adj = [list(W[s].items()) for s in range(S)]
        self.nbrs = [[t for t, _ in self.adj[s]] for s in range(S)]
        self.flows = [(a, b, w) for a in range(S) for b, w in W[a].items() if a < b]
        self.dv = {}
        self.avg_cpu = max(1.0, sum(self.cpu) / max(1, S))
        self.avg_ram = max(1.0, sum(self.ram) / max(1, S))

    def dvec(self, a, b):
        key = a * self.N + b
        v = self.dv.get(key)
        if v is None:
            R = self.R
            v = [R[n][b] - R[n][a] for n in range(self.N)]
            self.dv[key] = v
        return v

    def evaluate(self, nd):
        """Независимая проверка допустимости и стоимости (как в валидаторе)."""
        N = self.N
        lc = [0] * N
        lr = [0] * N
        gz = {}
        for s in range(self.S):
            n = nd[s]
            if not self.okm[s][n]:
                return None
            lc[n] += self.cpu[s]
            lr[n] += self.ram[s]
            if lc[n] > self.capC[n] or lr[n] > self.capR[n]:
                return None
            g = self.gi[s]
            if g >= 0:
                z = self.nz[n]
                k = (g, z)
                if k in gz:
                    return None
                gz[k] = 1
        cost = 0
        used = set(nd)
        for n in used:
            cost += self.act[n]
        R = self.R
        for a, b, w in self.flows:
            cost += w * R[nd[a]][nd[b]]
        return cost


# --------------------------------------------------------------------------- вывод
class Emitter:
    def __init__(self, model):
        self.m = model
        self.lines = 0
        self.last_t = -1.0
        self.last_cost = None

    def emit(self, nd, force=False):
        t = now()
        gap = 0.012 if self.lines < 120 else (0.06 if self.lines < 200 else 0.25)
        if not force and t - self.last_t < gap:
            return False
        if self.lines >= MAX_LINES and not force:
            return False
        if self.lines >= 255:
            return False
        cost = self.m.evaluate(nd)
        if cost is None:
            return False
        if self.last_cost is not None and cost >= self.last_cost:
            return True
        m = self.m
        out = {m.sid[s]: m.nid[nd[s]] for s in range(m.S)}
        sys.stdout.write(json.dumps({"placement": out}, separators=(",", ":")) + "\n")
        sys.stdout.flush()
        self.lines += 1
        self.last_t = t
        self.last_cost = cost
        return True


# --------------------------------------------------------------------------- поиск
class Search:
    def __init__(self, m, rnd, emitter):
        self.m = m
        self.rnd = rnd
        self.em = emitter
        S, N, Z, G = m.S, m.N, m.Z, m.G
        self.nd = [0] * S
        self.F = [[0] * N for _ in range(S)]
        self.cnt = [0] * N
        self.fC = [0] * N
        self.fR = [0] * N
        self.kz = [[0] * Z for _ in range(G)]
        self.mem = [[] for _ in range(N)]
        self.pos = [0] * S
        self.nov = 0
        self.Ecost = 0
        self.best_cost = None
        self.best_nd = None
        self.pending = False
        self.U = 1.0
        self.k = 8.0
        # веса штрафов
        self.wC = 1.0
        self.wR = 1.0
        self.Pr = 1.0

    # --- загрузка состояния
    def load(self, nd0):
        m = self.m
        S, N = m.S, m.N
        nd = self.nd
        nd[:] = nd0
        cnt = self.cnt
        cnt[:] = [0] * N
        fC, fR = self.fC, self.fR
        fC[:] = m.capC
        fR[:] = m.capR
        for k in self.kz:
            for z in range(len(k)):
                k[z] = 0
        for mm in self.mem:
            del mm[:]
        nov = 0
        for s in range(S):
            n = nd[s]
            cnt[n] += 1
            fC[n] -= m.cpu[s]
            fR[n] -= m.ram[s]
            self.pos[s] = len(self.mem[n])
            self.mem[n].append(s)
            g = m.gi[s]
            if g >= 0:
                self.kz[g][m.nz[n]] += 1
        for n in range(N):
            if fC[n] < 0:
                nov += 1
            if fR[n] < 0:
                nov += 1
        for k in self.kz:
            for c in k:
                nov += c * (c - 1) // 2
        self.nov = nov
        R = m.R
        F = self.F
        for s in range(S):
            row = [0] * N
            for t, w in m.adj[s]:
                rt = R[nd[t]]
                row = [x + w * y for x, y in zip(row, rt)]
            F[s] = row
        e = 0
        for n in range(N):
            if cnt[n]:
                e += m.act[n]
        for a, b, w in m.flows:
            e += w * R[nd[a]][nd[b]]
        self.Ecost = e

    def set_penalties(self, k, kc=1.0, kr=4.0):
        self.k = k
        self.wC = self.wR = self.U * kc * k
        self.Pr = self.U * kr * k

    # --- применить двойной флип x[s,a]:1->0, x[s,b]:0->1
    def apply(self, s, b, dcost):
        nd = self.nd
        a = nd[s]
        if a == b:
            return
        m = self.m
        nd[s] = b
        cnt = self.cnt
        cnt[a] -= 1
        cnt[b] += 1
        mem = self.mem
        pos = self.pos
        ma = mem[a]
        p = pos[s]
        last = ma[-1]
        ma[p] = last
        pos[last] = p
        ma.pop()
        mb = mem[b]
        pos[s] = len(mb)
        mb.append(s)
        c = m.cpu[s]
        r = m.ram[s]
        fC = self.fC
        fR = self.fR
        nov = self.nov
        x = fC[a]
        if x < 0:
            nov -= 1
        x += c
        fC[a] = x
        if x < 0:
            nov += 1
        x = fC[b]
        if x < 0:
            nov -= 1
        x -= c
        fC[b] = x
        if x < 0:
            nov += 1
        x = fR[a]
        if x < 0:
            nov -= 1
        x += r
        fR[a] = x
        if x < 0:
            nov += 1
        x = fR[b]
        if x < 0:
            nov -= 1
        x -= r
        fR[b] = x
        if x < 0:
            nov += 1
        g = m.gi[s]
        if g >= 0:
            za = m.nz[a]
            zb = m.nz[b]
            if za != zb:
                kg = self.kz[g]
                nov += kg[zb] - kg[za] + 1
                kg[za] -= 1
                kg[zb] += 1
        self.nov = nov
        dv = m.dvec(a, b)
        F = self.F
        for t, w in m.adj[s]:
            F[t] = [f + w * d for f, d in zip(F[t], dv)]
        self.Ecost += dcost

    # --- приращение энергии двойного флипа (cost-часть, штраф-часть)
    def delta(self, s, b):
        m = self.m
        nd = self.nd
        a = nd[s]
        Fs = self.F[s]
        dc = Fs[b] - Fs[a]
        cnt = self.cnt
        if cnt[a] == 1:
            dc -= m.act[a]
        if cnt[b] == 0:
            dc += m.act[b]
        c = m.cpu[s]
        r = m.ram[s]
        fC, fR = self.fC, self.fR
        dp = 0.0
        fb = fC[b]
        fa = fC[a]
        gb = fR[b]
        ga = fR[a]
        x1 = fb - c
        x2 = gb - r
        if x1 < 0 or x2 < 0 or fa < 0 or ga < 0:
            y1 = fa + c
            y2 = ga + r
            dp = (self.wC * ((x1 * x1 if x1 < 0 else 0) - (fb * fb if fb < 0 else 0)
                             + (y1 * y1 if y1 < 0 else 0) - (fa * fa if fa < 0 else 0))
                  + self.wR * ((x2 * x2 if x2 < 0 else 0) - (gb * gb if gb < 0 else 0)
                               + (y2 * y2 if y2 < 0 else 0) - (ga * ga if ga < 0 else 0)))
        g = m.gi[s]
        if g >= 0:
            za = m.nz[a]
            zb = m.nz[b]
            if za != zb:
                kg = self.kz[g]
                dp += self.Pr * (kg[zb] - kg[za] + 1)
        return dc, dp

    def record(self):
        self.best_cost = self.Ecost
        self.best_nd = self.nd[:]
        self.pending = True

    def flush(self, force=False):
        if self.pending and self.best_nd is not None:
            if self.em.emit(self.best_nd, force):
                self.pending = False

    # --- жадный спуск (по двойным флипам и обменам)
    def descent(self, max_pass=6):
        m = self.m
        S = m.S
        apply = self.apply
        delta = self.delta
        order = list(range(S))
        for _ in range(max_pass):
            improved = False
            self.rnd.shuffle(order)
            for s in order:
                bb = -1
                bd = -1e-9
                bdc = 0
                for b in m.allowed[s]:
                    if b == self.nd[s]:
                        continue
                    dc, dp = delta(s, b)
                    d = dc + dp
                    if d < bd:
                        bd = d
                        bb = b
                        bdc = dc
                if bb >= 0:
                    apply(s, bb, bdc)
                    improved = True
            if self.nov == 0 and (self.best_cost is None or self.Ecost < self.best_cost):
                self.record()
            if not improved:
                break
        self.flush()

    # --- эвакуация узла (составной ход)
    def evacuate(self, a, T):
        m = self.m
        apply = self.apply
        delta = self.delta
        members = list(self.mem[a])
        log = []
        tot = 0.0
        ok = True
        for s in members:
            bb = -1
            bd = 1e30
            bdc = 0
            for b in m.allowed[s]:
                if b == a:
                    continue
                dc, dp = delta(s, b)
                d = dc + dp
                if d < bd:
                    bd = d
                    bb = b
                    bdc = dc
            if bb < 0:
                ok = False
                break
            apply(s, bb, bdc)
            log.append((s, bdc))
            tot += bd
        if ok and (tot <= 0 or self.rnd.random() < math.exp(-tot / T)):
            return True
        for s, dc in reversed(log):
            apply(s, a, -dc)
        return False

    # --- отжиг
    def anneal(self, T0, T1, t_end, p_dir=0.5, p_swap=0.12, p_evac=0.0015, kup=1.02, kdown=0.99,
               kmin=1.0, kmax=60.0, kc=0.5, kr=4.0, krun=20):
        m = self.m
        rand = self.rnd.random
        exp = math.exp
        S, N = m.S, m.N
        nd, F, cnt, fC, fR, kz = self.nd, self.F, self.cnt, self.fC, self.fR, self.kz
        allowed, okm, cpu, ram, act = m.allowed, m.okm, m.cpu, m.ram, m.act
        gi, nz, nbrs, R, Wd = m.gi, m.nz, m.nbrs, m.R, m.W
        mem = self.mem
        apply = self.apply
        U = self.U
        k = self.k
        irun = 0
        t_start = now()
        total = max(1e-6, t_end - t_start)
        ratio = T1 / T0
        CH = 400
        p_move = 1.0 - p_swap
        while True:
            tn = now()
            if tn >= t_end:
                break
            frac = (tn - t_start) / total
            T = T0 * ratio ** frac
            invT = 1.0 / T
            thr = 22.0 * T
            wC = wR = U * kc * k
            Pr = U * kr * k
            self.wC = self.wR = wC
            self.Pr = Pr
            for _ in range(CH):
                s = int(rand() * S)
                r0 = rand()
                if r0 < p_move:
                    a = nd[s]
                    if rand() < p_dir:
                        nb = nbrs[s]
                        if not nb:
                            continue
                        b = nd[nb[int(rand() * len(nb))]]
                        if b == a or not okm[s][b]:
                            continue
                    else:
                        al = allowed[s]
                        b = al[int(rand() * len(al))]
                        if b == a:
                            continue
                    Fs = F[s]
                    dc = Fs[b] - Fs[a]
                    if cnt[a] == 1:
                        dc -= act[a]
                    if cnt[b] == 0:
                        dc += act[b]
                    c = cpu[s]
                    r = ram[s]
                    fb = fC[b]
                    fa = fC[a]
                    gb = fR[b]
                    ga = fR[a]
                    x1 = fb - c
                    x2 = gb - r
                    d = dc
                    if x1 < 0 or x2 < 0 or fa < 0 or ga < 0:
                        y1 = fa + c
                        y2 = ga + r
                        d += (wC * ((x1 * x1 if x1 < 0 else 0) - (fb * fb if fb < 0 else 0)
                                    + (y1 * y1 if y1 < 0 else 0) - (fa * fa if fa < 0 else 0))
                              + wR * ((x2 * x2 if x2 < 0 else 0) - (gb * gb if gb < 0 else 0)
                                      + (y2 * y2 if y2 < 0 else 0) - (ga * ga if ga < 0 else 0)))
                    g = gi[s]
                    if g >= 0:
                        za = nz[a]
                        zb = nz[b]
                        if za != zb:
                            kg = kz[g]
                            d += Pr * (kg[zb] - kg[za] + 1)
                    if d <= 0 or (d < thr and rand() < exp(-d * invT)):
                        apply(s, b, dc)
                        if self.nov == 0:
                            bc = self.best_cost
                            if bc is None or self.Ecost < bc:
                                self.best_cost = self.Ecost
                                self.best_nd = nd[:]
                                self.pending = True
                else:
                    a = nd[s]
                    al = allowed[s]
                    b = al[int(rand() * len(al))]
                    if b == a:
                        continue
                    mb = mem[b]
                    if not mb:
                        continue
                    t = mb[int(rand() * len(mb))]
                    if not okm[t][a]:
                        continue
                    Fs = F[s]
                    Ft = F[t]
                    dc = Fs[b] - Fs[a] + Ft[a] - Ft[b]
                    w = Wd[s].get(t)
                    if w:
                        dc += 2 * w * R[a][b]
                    cs = cpu[s]
                    ct = cpu[t]
                    rs = ram[s]
                    rt = ram[t]
                    fa = fC[a]
                    fb = fC[b]
                    ga = fR[a]
                    gb = fR[b]
                    na = fa + cs - ct
                    nb2 = fb - cs + ct
                    ma_ = ga + rs - rt
                    mb_ = gb - rs + rt
                    d = dc
                    if na < 0 or nb2 < 0 or ma_ < 0 or mb_ < 0 or fa < 0 or fb < 0 or ga < 0 or gb < 0:
                        d += (wC * ((na * na if na < 0 else 0) - (fa * fa if fa < 0 else 0)
                                    + (nb2 * nb2 if nb2 < 0 else 0) - (fb * fb if fb < 0 else 0))
                              + wR * ((ma_ * ma_ if ma_ < 0 else 0) - (ga * ga if ga < 0 else 0)
                                      + (mb_ * mb_ if mb_ < 0 else 0) - (gb * gb if gb < 0 else 0)))
                    za = nz[a]
                    zb = nz[b]
                    if za != zb:
                        gs = gi[s]
                        gt = gi[t]
                        if gs != gt:
                            if gs >= 0:
                                kg = kz[gs]
                                d += Pr * (kg[zb] - kg[za] + 1)
                            if gt >= 0:
                                kg = kz[gt]
                                d += Pr * (kg[za] - kg[zb] + 1)
                    if d <= 0 or (d < thr and rand() < exp(-d * invT)):
                        apply(s, b, dc)
                        apply(t, a, 0)
                        if self.nov == 0:
                            bc = self.best_cost
                            if bc is None or self.Ecost < bc:
                                self.best_cost = self.Ecost
                                self.best_nd = nd[:]
                                self.pending = True
                if p_evac and rand() < p_evac:
                    na_ = [n for n in range(N) if cnt[n] > 0]
                    if len(na_) > 1:
                        a = na_[int(rand() * len(na_))]
                        if self.evacuate(a, T) and self.nov == 0:
                            bc = self.best_cost
                            if bc is None or self.Ecost < bc:
                                self.best_cost = self.Ecost
                                self.best_nd = nd[:]
                                self.pending = True
            if self.nov:
                irun += 1
                if irun >= krun:
                    irun = 0
                    k *= kup
                    if k > kmax:
                        k = kmax
            else:
                irun = 0
                if k > kmin:
                    k *= kdown
                    if k < kmin:
                        k = kmin
            if self.pending:
                self.flush()
        self.k = k
        return

    # --- калибровка температур по положительным приращениям
    def calibrate(self, samples=1500):
        m = self.m
        rnd = self.rnd
        pos = []
        S = m.S
        for _ in range(samples):
            s = rnd.randrange(S)
            al = m.allowed[s]
            b = al[rnd.randrange(len(al))]
            if b == self.nd[s]:
                continue
            dc, _dp = self.delta(s, b)
            if dc > 0:
                pos.append(dc)
        if not pos:
            return 10.0, 1.0
        pos.sort()
        med = pos[len(pos) // 2]
        p10 = pos[len(pos) // 10]
        return med, p10


# --------------------------------------------------------------------------- жадное начальное решение
def construct(m, rnd, noise=0.0):
    S, N = m.S, m.N
    nd = [-1] * S
    cnt = [0] * N
    fC = list(m.capC)
    fR = list(m.capR)
    gz = [set() for _ in range(m.G)]
    R = m.R
    big = 1e6
    score = [0.0] * S
    heap = []
    tot = [sum(w for _, w in m.adj[s]) for s in range(S)]
    for s in range(S):
        heapq.heappush(heap, (-(tot[s] * 0.001 + (1.0 / max(1, len(m.allowed[s])))) - rnd.random() * 1e-6, s))
    done = [False] * S
    placed = 0
    while heap and placed < S:
        _, s = heapq.heappop(heap)
        if done[s]:
            continue
        done[s] = True
        placed += 1
        best = None
        bv = 1e30
        c = m.cpu[s]
        r = m.ram[s]
        g = m.gi[s]
        for n in m.allowed[s]:
            v = 0.0
            for t, w in m.adj[s]:
                if nd[t] >= 0:
                    v += w * R[n][nd[t]]
            if cnt[n] == 0:
                v += m.act[n]
            if fC[n] < c:
                v += big * (c - fC[n])
            if fR[n] < r:
                v += big * (r - fR[n])
            if g >= 0 and m.nz[n] in gz[g]:
                v += big
            if noise:
                v += rnd.random() * noise
            if v < bv:
                bv = v
                best = n
        nd[s] = best
        cnt[best] += 1
        fC[best] -= c
        fR[best] -= r
        if g >= 0:
            gz[g].add(m.nz[best])
        for t, w in m.adj[s]:
            if not done[t]:
                score[t] += w
                heapq.heappush(heap, (-(score[t] + tot[t] * 0.001), t))
    return nd


# --------------------------------------------------------------------------- стартовое решение BASE04
def base04_initial(m, inst, rnd):
    """Стартовое решение из 04_solution.py (BASE04): multi-start noisy greedy.

    Дословный порт prepare_initial_placement + construct_greedy на модель CLDX
    (индексы узлов/сервисов в порядке входного JSON совпадают). Порядок и число
    обращений к rnd сохранены, поэтому при том же зерне multi-start даёт тот же
    результат, что и в BASE04. Возвращает лучшее допустимое размещение или None.
    """
    S, N = m.S, m.N
    nidx = {n["id"]: i for i, n in enumerate(inst["nodes"])}
    # В BASE04 allowed не фильтруется по вместимости и не дедуплицируется:
    # длина списка участвует в ключах сортировки.
    allowed_full = [[nidx[a] for a in s["allowed_nodes"] if a in nidx]
                    for s in inst["services"]]
    maxdeg = max([sum(w for _, w in m.adj[s]) for s in range(S)] + [0])
    Mscale = max(m.act) + maxdeg * max(m.rs, m.rc)
    mc = max(m.cpu + [1])
    mr = max(m.ram + [1])
    R, adj, nz, gi = m.R, m.adj, m.nz, m.gi
    cpu, ram, capC, capR, act = m.cpu, m.ram, m.capC, m.capR, m.act
    Z, G = m.Z, m.G

    def construct_greedy(noise, variant=0):
        p = [-1] * S
        cu = [0] * N
        ru = [0] * N
        c = [0] * N
        gzz = [[0] * Z for _ in range(G)]
        if variant == 0:
            order = sorted(range(S), key=lambda s: (
                len(allowed_full[s]) + noise * rnd.random() * 4,
                -(cpu[s] / mc + ram[s] / mr) * (1 + noise * rnd.random())))
        else:
            order = sorted(range(S), key=lambda s: (
                -sum(abs(w) for _, w in adj[s]) - noise * rnd.random() * 300,
                len(allowed_full[s])))
        scale = Mscale * 0.2 + 1
        for s in order:
            bc, bn = None, -1
            for node in allowed_full[s]:
                if cu[node] + cpu[s] > capC[node] or ru[node] + ram[s] > capR[node]:
                    continue
                g = gi[s]
                if g >= 0 and gzz[g][nz[node]]:
                    continue
                f = 0
                for t, v in adj[s]:
                    q = p[t]
                    if q >= 0:
                        f += v * R[node][q]
                if c[node] == 0:
                    f += act[node]
                f += noise * rnd.random() * scale
                if bc is None or f < bc:
                    bc, bn = f, node
            if bn < 0:
                return None
            p[s] = bn
            cu[bn] += cpu[s]
            ru[bn] += ram[s]
            c[bn] += 1
            g = gi[s]
            if g >= 0:
                gzz[g][nz[bn]] += 1
        return p

    best_pos, best_cost = None, None
    deadline = min(now() + 0.35, 0.6)
    noise = 0.0
    variant = 0
    n_feasible = 0

    while now() < deadline:
        candidate = construct_greedy(noise, variant=variant)
        cost = m.evaluate(candidate) if candidate is not None else None
        if cost is not None:
            n_feasible += 1
            if best_cost is None or cost < best_cost:
                best_pos, best_cost = candidate, cost
            if n_feasible >= 8:
                break
            noise = max(0.0, noise - 0.03)
        else:
            noise += 0.05
        variant = (variant + 1) & 1
        if noise > 1.2:
            noise = 0.3

    # Страховка BASE04 (noisy greedy-попытки), но с коротким лимитом по времени:
    # в этом гибриде время нужно отжигу CLDX. Если и это не помогло, solve()
    # откатывается к конструкции CLDX.
    attempt = 0
    while best_pos is None and now() < 1.5:
        candidate = construct_greedy(min(1.0, 0.1 * attempt), variant=attempt & 1)
        if candidate is not None and m.evaluate(candidate) is not None:
            best_pos = candidate
            break
        attempt += 1

    return best_pos


# --------------------------------------------------------------------------- основная программа
def solve(inst, em=None, seed=None):
    P = PARAMS
    m = Model(inst)
    if seed is None:
        seed = int(os.environ.get("QUBO_SEED", "12345") or 0)
    rnd = random.Random(seed)
    if em is None:
        em = Emitter(m)
    else:
        em.m = m
    se = Search(m, rnd, em)
    deadline = DEADLINE if m.S > 14 else min(DEADLINE, 2.5)

    # Комбинация 3: старт BASE04 (multi-start noisy greedy), при неудаче — CLDX.
    nd0 = base04_initial(m, inst, rnd)
    if nd0 is None:
        nd0 = construct(m, rnd)
    se.load(nd0)
    med, p10 = se.calibrate()
    U = med
    se.U = U
    se.set_penalties(P["k0"], P["kc"], P["kr"])
    if se.nov == 0:
        se.record()
        se.flush(True)
    se.descent()
    se.flush(True)

    Tmax = P["tmax"] * U
    Tmin = P["tmin"] * U
    phase = 0
    while now() < deadline - 0.02:
        remaining = deadline - now()
        dur = min(remaining, P["dur0"] * (P["growth"] ** phase))
        if remaining - dur < 0.5 * dur:
            dur = remaining
        if phase > 0 and se.best_nd is not None:
            se.load(se.best_nd)
        T0 = Tmax if phase == 0 else Tmax * P["reheat"]
        se.anneal(T0, Tmin, now() + dur, P["p_dir"], P["p_swap"], P["p_evac"],
                  P["kup"], P["kdown"], P["kmin"], P["kmax"], P["kc"], P["kr"], P["krun"])
        se.flush(True)
        phase += 1
    se.flush(True)


def main():
    raw = sys.stdin.buffer.read()
    inst = json.loads(raw.decode("utf-8-sig"))
    solve(inst)


if __name__ == "__main__":
    main()
