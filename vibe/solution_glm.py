#!/usr/bin/env python3
"""QUBO-решатель задачи «Размещение сервисов» (гибрид: QUBO-энергия + отжиг).

Модель QUBO (сборка в build_qubo):
  переменные:
    x[s,n]  = 1, если сервис s стоит на узле n (n из allowed[s] сервиса);
    y[n]    = 1, если узел n активирован;
    u[n,r,k] — слэк-биты ресурсных неравенств (в поиске слэк минимизируется
               аналитически: min_u (L + su - CAP)^2 = max(0, L - CAP)^2).
  энергия E = E_act + E_flow + E_assign + E_link + E_replica + E_res:
    E_act    = sum_n act[n] * y[n]                                   (цель)
    E_flow   = sum_{(s,t)} v_st * sum_{n,m} W[n,m] * x[s,n] * x[t,m] (цель)
    E_assign = P_assign  * sum_s (sum_n x[s,n] - 1)^2                (штраф)
    E_link   = sum_{s,n} P_link[n] * x[s,n] * (1 - y[n])             (штраф)
    E_replica= P_replica * sum_{(s,t) одной группы, zone[n]==zone[m]} x[s,n] * x[t,m]
    E_res    = P_res * sum_n (L_r(n) + su - CAP_r(n))^2              (штраф, CPU и RAM)
Поиск — отжиг по этой энергии: приращение dE каждого хода берётся из тех же
членов (dE_reloc / инкрементальный код в segment), энергия состояния на старте
каждого сегмента пересчитывается по коэффициентам QUBO (qubo_energy).
Ресурсные пределы в «жёстком» режиме отсекаются до хода (штраф E_res тогда
равен нулю); если жадная конструкция не нашла допустимого размещения,
включается «мягкий» режим: отжиг спускается по самому штрафу E_res до
допустимости. Группы реплик — мягкий штраф E_replica: лучшее допустимое
(без конфликтов) состояние отслеживается отдельно и выдаётся судье.
"""

import json
import math
import os
import random
import sys
import time
from bisect import bisect_right

SEED = int(os.environ.get("QUBO_SEED", "0") or "0")
LIMIT = float(os.environ.get("QUBO_TIME_LIMIT", "9.45") or "9.45")
VERBOSE = os.environ.get("QUBO_VERBOSE") not in (None, "", "0")
CHECK = os.environ.get("QUBO_CHECK") not in (None, "", "0")


def _f(name, default):
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


KN = {
    "heat0": _f("QUBO_HEAT0", 0.55),
    "heat_decay": _f("QUBO_HEAT_DECAY", 0.90),
    "heat_min": _f("QUBO_HEAT_MIN", 0.12),
    "p_flow": _f("QUBO_PFLOW", 0.15),
    "p_swap": _f("QUBO_PSWAP", 0.12),
    "p_best": _f("QUBO_PBEST", 0.06),
    "p_close": _f("QUBO_PCLOSE", 0.02),
    "p_open": _f("QUBO_POPEN", 0.005),
    "kick0": _f("QUBO_KICK0", 0.12),
    "stagn": _f("QUBO_STAGN", 0.5),
    "seg1": _f("QUBO_SEG1", 0.55),
    "seg2": _f("QUBO_SEG2", 1.1),
    "open_lim": _f("QUBO_OPENLIM", 40),
}

_T0 = time.perf_counter()


def now():
    return time.perf_counter() - _T0


MAX_LINES = 240
EMIT_DT = 0.02


class Solver:
    def __init__(self, inst):
        self.rnd = random.Random(SEED)
        self.n_emit = 0
        self.last_emit_t = -1e9
        self.best_E = None
        self.best_pos = None
        self.best_printed = True
        self.soft_cap = False
        self.hold_best = False
        self.T0 = 50.0
        self.total_it = 0
        self.parse(inst)
        self.penalties()
        self.build_qubo()
        try:
            self.search()
        except Exception as exc:  # страховка: отдать лучшее, что успели найти  # noqa: BLE001
            sys.stderr.write(f"error: {exc!r}\n")
        finally:
            self.emit_best()
            if VERBOSE:
                sys.stderr.write(
                    "it=%d best=%s emit=%d t=%.2f\n"  # noqa: UP031
                    % (self.total_it, self.best_E, self.n_emit, now()))

    # ---------------- вывод ----------------

    def emit_best(self):
        if self.best_pos is None or self.n_emit >= MAX_LINES:
            return
        plt = {self.services[s]["id"]: self.nodes[p]["id"]
               for s, p in enumerate(self.best_pos)}
        sys.stdout.write(json.dumps({"placement": plt}, separators=(",", ":")) + "\n")
        sys.stdout.flush()
        self.n_emit += 1
        self.last_emit_t = now()
        self.best_printed = True

    # ---------------- разбор экземпляра ----------------

    def parse(self, inst):
        self.nodes = inst["nodes"]
        self.services = inst["services"]
        self.N = len(self.nodes)
        self.S = len(self.services)
        ni = {n["id"]: i for i, n in enumerate(self.nodes)}
        si = {s["id"]: i for i, s in enumerate(self.services)}
        self.cpu = [n["cpu"] for n in self.nodes]
        self.ram = [n["ram"] for n in self.nodes]
        self.act = [n["activation_cost"] for n in self.nodes]
        self.scpu = [s["cpu"] for s in self.services]
        self.sram = [s["ram"] for s in self.services]
        self.allowed = [[ni[a] for a in s["allowed_nodes"] if a in ni]
                        for s in self.services]
        self.allowed_set = [set(a) for a in self.allowed]
        zones = {}
        self.zone = [zones.setdefault(n["zone"], len(zones)) for n in self.nodes]
        self.Z = len(zones)
        gidx = {}
        self.grp = [-1 if s.get("replica_group") is None
                    else gidx.setdefault(s["replica_group"], len(gidx))
                    for s in self.services]
        self.G = len(gidx)
        self.same = inst["same_zone_rate"]
        self.cross = inst["cross_zone_rate"]
        self.W = [[0 if n == m else (self.same if self.zone[n] == self.zone[m] else self.cross)
                   for m in range(self.N)] for n in range(self.N)]
        vol = {}
        for fl in inst.get("flows") or []:
            s = si.get(fl["from"])
            t = si.get(fl["to"])
            if s is None or t is None or s == t:
                continue
            v = fl["volume"]
            if not v:
                continue
            k = (s, t) if s < t else (t, s)
            vol[k] = vol.get(k, 0) + v
        self.adj = [[] for _ in range(self.S)]
        self.pairs = []
        for (s, t), v in vol.items():
            self.adj[s].append((t, v))
            self.adj[t].append((s, v))
            self.pairs.append((s, t, v))
        self.cumv = []
        acc = 0
        for _s, _t, v in self.pairs:
            acc += abs(v)
            self.cumv.append(acc)
        self.total_v = acc
        self.zone_nodes = [[] for _ in range(self.Z)]
        for n in range(self.N):
            self.zone_nodes[self.zone[n]].append(n)
        self.allowed_by_zone = []
        for s in range(self.S):
            abz = [[] for _ in range(self.Z)]
            for m in self.allowed[s]:
                abz[self.zone[m]].append(m)
            self.allowed_by_zone.append(abz)
        self.movable = [s for s in range(self.S) if len(self.allowed[s]) > 1]

    # ---------------- штрафы ----------------

    def penalties(self):
        maxdeg = max([sum(abs(v) for _, v in self.adj[s]) for s in range(self.S)] + [0])
        self.Mscale = max(self.act + [0]) + maxdeg * max(abs(self.same), abs(self.cross))
        base = int(4 * self.Mscale) + 1
        self.P_replica = base
        self.P_assign = base
        self.P_resources = 2 * base
        self.P_link = [self.act[n] + 1 for n in range(self.N)]

    # ---------------- сборка QUBO ----------------

    def build_qubo(self):
        self.xv = []
        k = 0
        for s in range(self.S):
            d = {}
            for n in self.allowed[s]:
                d[n] = k
                k += 1
            self.xv.append(d)
        self.yv = [k + n for n in range(self.N)]
        self.lin = [0] * (k + self.N)
        self.rows = [{} for _ in range(k)]
        # E_activation
        for n in range(self.N):
            self.lin[self.yv[n]] = self.act[n]
        # E_assign + E_link
        for s in range(self.S):
            ids = [self.xv[s][n] for n in self.allowed[s]]
            for n in self.allowed[s]:
                i = self.xv[s][n]
                self.lin[i] = -self.P_assign + self.P_link[n]
                self.rows[i][self.yv[n]] = -self.P_link[n]
            for a in range(len(ids)):
                ra = self.rows[ids[a]]
                for b in range(a + 1, len(ids)):
                    q = 2 * self.P_assign
                    ra[ids[b]] = q
                    self.rows[ids[b]][ids[a]] = q
        # E_flows
        for s, t, v in self.pairs:
            ds, dt = self.xv[s], self.xv[t]
            for n in self.allowed[s]:
                i = ds[n]
                ri = self.rows[i]
                Wn = self.W[n]
                for m in self.allowed[t]:
                    c = v * Wn[m]
                    if c:
                        j = dt[m]
                        ri[j] = ri.get(j, 0) + c
                        rj = self.rows[j]
                        rj[i] = rj.get(i, 0) + c
        # E_replicas
        members = {}
        for s in range(self.S):
            if self.grp[s] >= 0:
                members.setdefault(self.grp[s], []).append(s)
        for mem in members.values():
            for a in range(len(mem)):
                for b in range(a + 1, len(mem)):
                    s, t = mem[a], mem[b]
                    for n in self.allowed[s]:
                        i = self.xv[s][n]
                        for m in self.allowed[t]:
                            if self.zone[n] == self.zone[m]:
                                j = self.xv[t][m]
                                self.rows[i][j] = self.rows[i].get(j, 0) + self.P_replica
                                self.rows[j][i] = self.rows[j].get(i, 0) + self.P_replica
        # соседи по потокам и группам (для qubo_energy)
        self.rel = [{t for t, _ in self.adj[s]} for s in range(self.S)]
        for mem in members.values():
            for s in mem:
                self.rel[s].update(t for t in mem if t != s)
        self.rel = [list(r) for r in self.rel]

    # ---------------- энергия ----------------

    def cost_of(self, pos):
        """Прямая стоимость размещения (активации + потоки)."""
        c = sum(self.act[n] for n in set(pos))
        W = self.W
        for s, t, v in self.pairs:
            a, b = pos[s], pos[t]
            if a != b:
                c += v * W[a][b]
        return c

    def qubo_energy(self):
        """Полная энергия состояния по коэффициентам QUBO (lin/rows)."""
        e = self.P_assign * self.S
        cnt, pos, xv, yv = self.cnt, self.pos, self.xv, self.yv
        lin, rows, rel = self.lin, self.rows, self.rel
        for n in range(self.N):
            if cnt[n]:
                e += lin[yv[n]]
        for s in range(self.S):
            i = xv[s][pos[s]]
            e += lin[i]
            ri = rows[i]
            n = pos[s]
            if cnt[n]:
                e += ri.get(yv[n], 0)
            for t in rel[s]:
                if t > s:
                    j = xv[t][pos[t]]
                    q = ri.get(j, 0)
                    if q:
                        e += q
        # E_res: слэк минимизирован => max(0, L - CAP)^2
        for n in range(self.N):
            d = cnt[n] and (self.cu[n] - self.cpu[n])
            if d and d > 0:
                e += self.P_resources * d * d
            d = cnt[n] and (self.ru[n] - self.ram[n])
            if d and d > 0:
                e += self.P_resources * d * d
        return e

    def check_state(self):
        """CHECK-режим: сверка инкрементальной энергии с прямыми слагаемыми QUBO."""
        e = self.cost_of(self.pos) + self.P_replica * self.conflicts
        if self.soft_cap:
            for n in range(self.N):
                e += self._pen(self.cu[n], self.cpu[n]) + self._pen(self.ru[n], self.ram[n])
        q = self.qubo_energy()
        assert e == self.E == q, ("energy mismatch", e, self.E, q)

    # ---------------- состояние поиска ----------------

    def load_state(self, pos):
        N, S = self.N, self.S
        self.pos = pos[:]
        self.cnt = [0] * N
        self.cu = [0] * N
        self.ru = [0] * N
        self.on = [set() for _ in range(N)]
        self.gz = [[0] * self.Z for _ in range(self.G)]
        self.conflicts = 0
        for s in range(S):
            n = pos[s]
            self.cnt[n] += 1
            self.cu[n] += self.scpu[s]
            self.ru[n] += self.sram[s]
            self.on[n].add(s)
            g = self.grp[s]
            if g >= 0:
                self.gz[g][self.zone[n]] += 1
        for g in range(self.G):
            for z in range(self.Z):
                k = self.gz[g][z]
                self.conflicts += k * (k - 1) // 2
        self.ncv = sum(1 for n in range(N)
                       if self.cu[n] > self.cpu[n] or self.ru[n] > self.ram[n])
        self.E = self.qubo_energy()
        if CHECK:
            self.check_state()

    def _pen(self, new, cap):
        e = new - cap
        return self.P_resources * e * e if e > 0 else 0

    def soft_res_dE(self, s, n, m):
        """Приращение E_res при переносе s: n -> m (мягкий режим)."""
        sc, sr = self.scpu[s], self.sram[s]
        cu, ru = self.cu, self.ru
        cpu, ram = self.cpu, self.ram
        return (self._pen(cu[m] + sc, cpu[m]) - self._pen(cu[m], cpu[m])
                + self._pen(cu[n] - sc, cpu[n]) - self._pen(cu[n], cpu[n])
                + self._pen(ru[m] + sr, ram[m]) - self._pen(ru[m], ram[m])
                + self._pen(ru[n] - sr, ram[n]) - self._pen(ru[n], ram[n]))

    def dE_reloc(self, s, m, no_cap=False):
        """Приращение энергии QUBO при переносе s на узел m (без применения).
        None — ход ломает ресурсные пределы (жёсткий режим).
        no_cap=True — проверка пределов пропущена (вызовющий уже проверил
        ёмкость итогового состояния, напр. для обмена двух сервисов)."""
        n = self.pos[s]
        if not self.soft_cap and not no_cap and (self.cu[m] + self.scpu[s] > self.cpu[m] or self.ru[m] + self.sram[s] > self.ram[m]):
                return None
        d = 0
        W = self.W
        Wn, Wm = W[n], W[m]
        pos = self.pos
        for t, v in self.adj[s]:
            q = pos[t]
            if q != n:
                d -= v * Wn[q]
            if q != m:
                d += v * Wm[q]
        cnt = self.cnt
        if cnt[m] == 0:
            d += self.act[m]
        if cnt[n] == 1:
            d -= self.act[n]
        g = self.grp[s]
        if g >= 0:
            zm, zn = self.zone[m], self.zone[n]
            if zm != zn:
                gzg = self.gz[g]
                d += self.P_replica * (gzg[zm] - gzg[zn] + 1)
        if self.soft_cap:
            d += self.soft_res_dE(s, n, m)
        return d

    def do_reloc(self, s, m, d):
        """Применить перенос s -> m с уже вычисленным приращением d."""
        n = self.pos[s]
        sc, sr = self.scpu[s], self.sram[s]
        soft = self.soft_cap
        if soft:
            v_n0 = self.cu[n] > self.cpu[n] or self.ru[n] > self.ram[n]
            v_m0 = self.cu[m] > self.cpu[m] or self.ru[m] > self.ram[m]
        self.pos[s] = m
        self.cnt[n] -= 1
        self.cnt[m] += 1
        self.cu[n] -= sc
        self.cu[m] += sc
        self.ru[n] -= sr
        self.ru[m] += sr
        self.on[n].discard(s)
        self.on[m].add(s)
        g = self.grp[s]
        if g >= 0:
            zn, zm = self.zone[n], self.zone[m]
            if zn != zm:
                gzg = self.gz[g]
                self.conflicts += gzg[zm] - gzg[zn] + 1
                gzg[zn] -= 1
                gzg[zm] += 1
        if soft:
            v_n1 = self.cu[n] > self.cpu[n] or self.ru[n] > self.ram[n]
            v_m1 = self.cu[m] > self.cpu[m] or self.ru[m] > self.ram[m]
            self.ncv += (v_n1 + v_m1) - (v_n0 + v_m0)
        self.E += d
        if (not self.hold_best and self.conflicts == 0 and (not soft or self.ncv == 0)) and (self.best_E is None or self.E < self.best_E):
            if CHECK:  # сверка в момент записи лучшего
                e = self.cost_of(self.pos)
                assert e == self.E, ("best drift", e, self.E)
            self.best_E = self.E
            self.best_pos = self.pos[:]
            self.best_printed = False
            if self.n_emit < MAX_LINES and now() - self.last_emit_t >= EMIT_DT:
                self.emit_best()

    def kick(self, k):
        rnd = self.rnd
        movable = self.movable
        if not movable:
            return
        for _ in range(int(k)):
            s = movable[int(rnd.random() * len(movable))]
            al = self.allowed[s]
            m = al[int(rnd.random() * len(al))]
            if m == self.pos[s]:
                continue
            d = self.dE_reloc(s, m)
            if d is not None:
                self.do_reloc(s, m, d)

    # ---------------- составные ходы ----------------

    def rollback(self, saved_pos, moved):
        """Откат составного хода: каждый обратный перенос оценивается заново
        (состояние менялось, поэтому -d уже не точен)."""
        for s, n_old in reversed(moved):
            d = self.dE_reloc(s, n_old)
            if d is None:  # теоретически невозможно; страховка
                self.load_state(saved_pos)
                return
            self.do_reloc(s, n_old, d)

    def close_node(self, T):
        """Составной ход: выселить все сервисы с узла (его деактивация)."""
        rnd = self.rnd
        cnt = self.cnt
        used = [k for k in range(self.N) if cnt[k] > 0]
        if len(used) < 2:
            return
        n = used[int(rnd.random() * len(used))]
        svc = list(self.on[n])
        if not svc:
            return
        saved_pos = self.pos[:]
        rnd.shuffle(svc)
        moved = []
        tot = 0
        ok = True
        for s in svc:
            bd, bm = None, -1
            for m in self.allowed[s]:
                if m == n or cnt[m] == 0:
                    continue
                d = self.dE_reloc(s, m)
                if d is not None and (bd is None or d < bd):
                    bd, bm = d, m
            if bm < 0:
                ok = False
                break
            tot += bd
            moved.append((s, n))
            self.do_reloc(s, bm, bd)
        if ok and (tot <= 0 or rnd.random() < math.exp(-tot / T)):
            return
        self.rollback(saved_pos, moved)

    def open_node(self, T):
        """Составной ход: активировать пустой узел и сгрузить на него выгодное."""
        rnd = self.rnd
        empty = [k for k in range(self.N) if self.cnt[k] == 0]
        if not empty:
            return
        m = empty[int(rnd.random() * len(empty))]
        S = self.S
        if not S:
            return
        asez_m = self.allowed_set
        samp = list(range(S))
        rnd.shuffle(samp)
        samp = [s for s in samp[:int(KN["open_lim"])] if m in asez_m[s]]
        if not samp:
            return
        saved_pos = self.pos[:]
        # якорь: максимум выигрыша потоков при переносе на m (без act[m]);
        # окупать активацию может вся партия, не только якорь
        anchor, ad = -1, None
        for s in samp:
            if self.pos[s] == m:
                continue
            d = self.dE_reloc(s, m)
            if d is None:
                continue
            d0 = d - self.act[m] if self.cnt[m] == 0 else d
            if ad is None or d0 < ad:
                ad, anchor = d0, s
        if anchor < 0:
            return
        d1 = self.dE_reloc(anchor, m)
        if d1 is None:
            return
        tot = d1
        moved = [(anchor, self.pos[anchor])]
        self.do_reloc(anchor, m, d1)
        rnd.shuffle(samp)
        for s in samp:
            if self.pos[s] == m:
                continue
            d = self.dE_reloc(s, m)
            if d is None:
                continue
            if d < 0:
                tot += d
                moved.append((s, self.pos[s]))
                self.do_reloc(s, m, d)
        if tot < 0 or rnd.random() < math.exp(-tot / T):
            return
        self.rollback(saved_pos, moved)

    # ---------------- конструкция ----------------

    def greedy(self, noise=0.0, relaxed=False, variant=0):
        """Жадная конструкция. Вариант порядка: 0 — самые стеснённые вперёд,
        1 — по степени потока. relaxed=True: игнорируем ресурсы/зоны."""
        rnd = self.rnd
        p = [-1] * self.S
        cu = [0] * self.N
        ru = [0] * self.N
        gzz = [[0] * self.Z for _ in range(self.G)]
        mc = max(self.scpu + [1])
        mr = max(self.sram + [1])
        if variant == 0:
            order = sorted(range(self.S), key=lambda s: (
                len(self.allowed[s]) + noise * rnd.random() * 4,
                -(self.scpu[s] / mc + self.sram[s] / mr) * (1 + noise * rnd.random())))
        else:
            order = sorted(range(self.S), key=lambda s: (
                -sum(abs(v) for _, v in self.adj[s]) - noise * rnd.random() * 300,
                len(self.allowed[s])))
        scale = self.Mscale * 0.2 + 1
        for s in order:
            bc, bm = None, -1
            for m in self.allowed[s]:
                if not relaxed:
                    if (cu[m] + self.scpu[s] > self.cpu[m]
                            or ru[m] + self.sram[s] > self.ram[m]):
                        continue
                    if self.grp[s] >= 0 and gzz[self.grp[s]][self.zone[m]]:
                        continue
                f = 0
                for t, v in self.adj[s]:
                    q = p[t]
                    if q >= 0:
                        f += v * self.W[m][q]
                if cu[m] == 0:
                    f += self.act[m]
                if relaxed:
                    f += 3.0 * (max(0, cu[m] + self.scpu[s] - self.cpu[m])
                                + max(0, ru[m] + self.sram[s] - self.ram[m]))
                    if self.grp[s] >= 0 and gzz[self.grp[s]][self.zone[m]]:
                        f += 5.0 * self.Mscale
                f += noise * rnd.random() * scale
                if bc is None or f < bc:
                    bc, bm = f, m
            if bm < 0:
                return None
            p[s] = bm
            cu[bm] += self.scpu[s]
            ru[bm] += self.sram[s]
            if self.grp[s] >= 0:
                gzz[self.grp[s]][self.zone[bm]] += 1
        return p

    def construct(self):
        best, best_c = None, None
        t_max = min(now() + 0.35, 0.6)
        noise = 0.0
        variant = 0
        n_ok = 0
        while now() < t_max:
            p = self.greedy(noise, variant=variant)
            if p is not None:
                n_ok += 1
                c = self.cost_of(p)
                if best_c is None or c < best_c:
                    best, best_c = p, c
                if n_ok >= 8:
                    break
                noise = max(0.0, noise - 0.03)  # найдено — снижаем шум
            else:
                noise += 0.05
            variant = (variant + 1) & 1
            if noise > 1.2:
                noise = 0.3
        if best is not None:
            self.load_state(best)
            return
        # жадник не справился: мягкий режим, ремонт отжигом по штрафу E_res
        self.soft_cap = True
        p = self.greedy(0.1, relaxed=True)
        if p is None:
            p = [(self.allowed[s][0] if self.allowed[s] else 0) for s in range(self.S)]
        self.load_state(p)

    # ---------------- оценка температуры ----------------

    def estimate_T0(self):
        rnd = self.rnd
        ds = []
        movable = self.movable
        if not movable:
            self.T0 = 10.0
            return
        for _ in range(400):
            s = movable[int(rnd.random() * len(movable))]
            al = self.allowed[s]
            m = al[int(rnd.random() * len(al))]
            if m == self.pos[s]:
                continue
            d = self.dE_reloc(s, m)
            if d is not None and 0 < d < self.P_replica * 0.5:
                ds.append(d)
        if len(ds) >= 20:
            self.T0 = max(1.0, 0.5 * sum(ds) / len(ds))
        else:
            self.T0 = max(10.0, 0.1 * self.Mscale)

    def min_conflicts(self, t_end):
        """Ремонт недопустимого состояния: min-conflicts.
        Выбираем сервис из нарушения и переносим его туда, где меньше всего
        новых нарушений (при равенстве — дешевле). Возвращает True при
        достижении допустимости."""
        rnd = self.rnd
        pos, cu, ru = self.pos, self.cu, self.ru
        cpu, ram, allowed = self.cpu, self.ram, self.allowed
        scpu, sram = self.scpu, self.sram
        zone, grp, gz = self.zone, self.grp, self.gz
        on = self.on
        Z, G, N = self.Z, self.G, self.N

        def nviol(n, dcpu=0, dram=0):
            v = 0
            if cu[n] + dcpu > cpu[n]:
                v += 1
            if ru[n] + dram > ram[n]:
                v += 1
            return v

        while True:
            t = now()
            if t >= t_end:
                return False
            bad_nodes = [n for n in range(N) if nviol(n)]
            bad_gz = []
            for g in range(G):
                gzg = gz[g]
                for z in range(Z):
                    if gzg[z] > 1:
                        bad_gz.append((g, z))
            if not bad_nodes and not bad_gz:
                return True
            # выбираем виновника
            if bad_gz and (not bad_nodes or rnd.random() < 0.4):
                g, z = bad_gz[int(rnd.random() * len(bad_gz))]
                members = [s for s in range(self.S)
                           if grp[s] == g and zone[pos[s]] == z]
                if not members:
                    continue
                s = members[int(rnd.random() * len(members))]
            else:
                v = bad_nodes[int(rnd.random() * len(bad_nodes))]
                svc = list(on[v])
                if not svc:
                    continue
                s = svc[int(rnd.random() * len(svc))]
            # лучший ход: прямой перенос или обмен (обмен важен, когда ёмкость
            # забита и прямой перенос не снимает нарушение)
            n = pos[s]
            sc, sr = scpu[s], sram[s]
            g = grp[s]
            W = self.W
            adj = self.adj
            act = self.act
            cnt = self.cnt
            allowed_set = self.allowed_set
            bv, bc, bkind, barg = None, None, 0, None
            walk = 0.15 if bad_gz or len(bad_nodes) > 2 else 0.05
            for m in allowed[s]:
                if m == n:
                    continue
                dv = (nviol(m, sc, sr) - nviol(m)
                      + nviol(n, -sc, -sr) - nviol(n))
                if g >= 0:
                    gzg = gz[g]
                    zn, zm = zone[n], zone[m]
                    if zn != zm:
                        dv += (1 if gzg[zm] + 1 > 1 else 0) - (1 if gzg[zn] > 1 else 0)
                dc = 0
                Wn, Wm = W[n], W[m]
                for t2, v2 in adj[s]:
                    q = pos[t2]
                    if q != n:
                        dc -= v2 * Wn[q]
                    if q != m:
                        dc += v2 * Wm[q]
                if cnt[m] == 0:
                    dc += act[m]
                if cnt[n] == 1:
                    dc -= act[n]
                if rnd.random() < walk:  # случайная walks для выхода из тупиков
                    dv += rnd.random() * 0.99
                if bv is None or (dv, dc) < (bv, bc):
                    bv, bc, bkind, barg = dv, dc, 0, m
            # обмены: s -> m, партнёр t с m -> n
            for m in allowed[s]:
                if m == n:
                    continue
                for t3 in on[m]:
                    if t3 == s or n not in allowed_set[t3]:
                        continue
                    tc, tr = scpu[t3], sram[t3]
                    dv = (nviol(n, -sc + tc, -sr + tr) - nviol(n)
                          + nviol(m, -tc + sc, -tr + sr) - nviol(m))
                    g3 = grp[t3]
                    if g >= 0 and zone[n] != zone[m]:
                        gzg = gz[g]
                        dv += ((1 if gzg[zone[m]] + 1 > 1 else 0)
                               - (1 if gzg[zone[n]] > 1 else 0))
                    if g3 >= 0 and zone[n] != zone[m]:
                        gzg3 = gz[g3]
                        dv += ((1 if gzg3[zone[n]] + 1 > 1 else 0)
                               - (1 if gzg3[zone[m]] > 1 else 0))
                    dc = 0
                    Wn, Wm = W[n], W[m]
                    for t2, v2 in adj[s]:
                        q = pos[t2]
                        if q != n:
                            dc -= v2 * Wn[q]
                        if q != m:
                            dc += v2 * Wm[q]
                    for t2, v2 in adj[t3]:
                        q = pos[t2]
                        if q != m:
                            dc -= v2 * Wm[q]
                        if q != n:
                            dc += v2 * Wn[q]
                    if rnd.random() < walk:
                        dv += rnd.random() * 0.99
                    if bv is None or (dv, dc) < (bv, bc):
                        bv, bc, bkind, barg = dv, dc, 1, (m, t3)
            if barg is None:
                continue
            if bkind == 0:
                d = self.dE_reloc(s, barg, no_cap=True)
                if d is None:
                    continue
                self.do_reloc(s, barg, d)
            else:
                m, t3 = barg
                d1 = self.dE_reloc(s, m, no_cap=True)
                if d1 is None:
                    continue
                self.do_reloc(s, m, d1)
                d2 = self.dE_reloc(t3, n, no_cap=True)
                if d2 is not None:
                    self.do_reloc(t3, n, d2)
                else:  # теоретически невозможно; откат
                    dr = self.dE_reloc(s, n, no_cap=True)
                    if dr is not None:
                        self.do_reloc(s, n, dr)

    def dfs_construct(self, t_end, budget=60000):
        """Конструкция с полным возвратом (самые стеснённые вперёд, значения —
        по убыванию свободной ёмкости). Страховочный путь для сверхтесных
        экземпляров, где жадник и min-conflicts не справились."""
        rnd = self.rnd
        S, N = self.S, self.N
        order = sorted(range(S), key=lambda s: (len(self.allowed[s]),
                                                -(self.scpu[s] + self.sram[s])))
        cu = [0] * N
        ru = [0] * N
        gz = set()
        p = [-1] * S
        count = [0]
        scpu, sram, cpu, ram = self.scpu, self.sram, self.cpu, self.ram
        grp, zone, allowed = self.grp, self.zone, self.allowed
        free = lambda m: (cpu[m] - cu[m]) + (ram[m] - ru[m]) + self.act[m] * 0.05
        p_out = [None]

        def rec(i):
            count[0] += 1
            if count[0] > budget or (count[0] & 1023) == 0 and now() >= t_end:
                raise TimeoutError
            if i == S:
                p_out[0] = p[:]
                return True
            s = order[i]
            cands = [m for m in allowed[s]
                     if cu[m] + scpu[s] <= cpu[m] and ru[m] + sram[s] <= ram[m]]
            g = grp[s]
            if g >= 0:
                cands = [m for m in cands if (g, zone[m]) not in gz]
            cands.sort(key=free)
            if rnd.random() < 0.2:
                rnd.shuffle(cands)
            for m in cands:
                p[s] = m
                cu[m] += scpu[s]
                ru[m] += sram[s]
                if g >= 0:
                    gz.add((g, zone[m]))
                if rec(i + 1):
                    return True
                p[s] = -1
                cu[m] -= scpu[s]
                ru[m] -= sram[s]
                if g >= 0:
                    gz.discard((g, zone[m]))
            return False

        try:
            rec(0)
        except TimeoutError:
            pass
        except RecursionError:
            pass
        return p_out[0]

    # ---------------- отжиг ----------------

    def segment_soft(self, t_end):
        """Отжиг в мягком режиме: спуск по штрафу E_res до допустимости."""
        rnd = self.rnd
        mexp = math.exp
        movable = self.movable
        if not movable:
            return 0
        t_end = min(t_end, LIMIT)
        t_beg = now()
        span = max(1e-3, t_end - t_beg)
        Ts = max(self.T0, 1.0)
        Te = max(0.5, Ts * 0.01)
        T = Ts
        it = 0
        while True:
            it += 1
            if not (it & 31):
                t = now()
                if t >= t_end:
                    break
                T = Ts * (Te / Ts) ** ((t - t_beg) / span)
                if self.best_pos is not None:
                    self.soft_cap = False
                    return it
            s = movable[int(rnd.random() * len(movable))]
            al = self.allowed[s]
            m = al[int(rnd.random() * len(al))]
            if m == self.pos[s]:
                continue
            d = self.dE_reloc(s, m)
            if d is None:
                continue
            if d <= 0 or rnd.random() < mexp(-d / T):
                self.do_reloc(s, m, d)
        return it

    def segment(self, t_end, Ts, Te, kick_k=0, reload=True, cold=False):
        """Сегмент отжига по энергии QUBO (жёсткие ресурсы, мягкие зоны)."""
        t_end = min(t_end, LIMIT)
        if now() >= t_end:
            return 0
        if reload and self.best_pos is not None:
            self.load_state(self.best_pos)
        if kick_k > 0:
            self.kick(kick_k)
        rnd = self.rnd
        mexp = math.exp
        pos, cnt = self.pos, self.cnt
        cu, ru = self.cu, self.ru
        W, adj, allowed = self.W, self.adj, self.allowed
        scpu, sram = self.scpu, self.sram
        cap_cpu, cap_ram = self.cpu, self.ram
        act, zone, grp, gz = self.act, self.zone, self.grp, self.gz
        P_replica = self.P_replica
        movable = self.movable
        nmov = len(movable)
        if not nmov:
            return 0
        pairs, cumv, total_v = self.pairs, self.cumv, self.total_v
        allowed_set = self.allowed_set
        allowed_by_zone = self.allowed_by_zone
        on = self.on
        p_flow = KN["p_flow"] if pairs else 0.0
        p_swap = p_flow + KN["p_swap"]
        p_best = p_swap + (0.25 if cold else KN["p_best"])
        p_close = p_best + (0.0 if cold else KN["p_close"])
        p_open = p_close + (0.0 if cold else KN["p_open"])
        soft = self.soft_cap
        t_beg = now()
        span = max(1e-3, t_end - t_beg)
        T = Ts
        it = 0
        best_snap = self.best_E
        last_stag = t_beg
        stagn = KN["stagn"]
        while True:
            it += 1
            if not (it & 31):
                t = now()
                if t >= t_end:
                    break
                T = Ts * (Te / Ts) ** ((t - t_beg) / span)
                if self.best_E is not None and self.best_E != best_snap:
                    best_snap = self.best_E
                    last_stag = t
                elif t - last_stag > stagn and t - t_beg > 0.25:
                    break
                if soft and not self.soft_cap:
                    soft = False
                if CHECK and not (it & 0xFFFF):
                    self.check_state()
                # отложенное улучшение выдаем судье (троттлинг мог отложить)
                if not self.best_printed and t - self.last_emit_t >= EMIT_DT:
                    self.emit_best()
            r = rnd.random()
            if r < p_flow and pairs:
                # потоко-направленный перенос: тащим сервис к партнёру
                x = rnd.random() * total_v
                i = bisect_right(cumv, x)
                if i >= len(pairs):
                    i = len(pairs) - 1
                s, t2, _v = pairs[i]
                if rnd.random() < 0.5:
                    s, t2 = t2, s
                q = pos[t2]
                al = allowed[s]
                asez = allowed_set[s]
                if q in asez:
                    m = q
                else:
                    az = allowed_by_zone[s][zone[q]]
                    m = az[int(rnd.random() * len(az))] if az else al[int(rnd.random() * len(al))]
                n = pos[s]
            elif r < p_swap:
                # адресный обмен: s -> m, партнёр с m -> n. Ёмкости проверены
                # сразу для итога обмена; промежуточное состояние (s уже на m,
                # партнёр ещё там) может временно выходить за пределы —
                # hold_best не даёт записать его как лучшее.
                s = movable[int(rnd.random() * nmov)]
                n = pos[s]
                al = allowed[s]
                m = al[int(rnd.random() * len(al))]
                if m == n:
                    continue
                cands = [t3 for t3 in on[m] if n in allowed_set[t3]]
                if not cands:
                    continue
                t3 = cands[int(rnd.random() * len(cands))]
                if (cu[m] - scpu[t3] + scpu[s] > cap_cpu[m]
                        or ru[m] - sram[t3] + sram[s] > cap_ram[m]
                        or cu[n] - scpu[s] + scpu[t3] > cap_cpu[n]
                        or ru[n] - sram[s] + sram[t3] > cap_ram[n]):
                    continue
                d1 = self.dE_reloc(s, m, no_cap=True)
                self.hold_best = True
                self.do_reloc(s, m, d1)
                self.hold_best = False
                d2 = self.dE_reloc(t3, n, no_cap=True)
                d = d1 + d2
                if d <= 0 or (d < 15 * T and rnd.random() < mexp(-d / T)):
                    self.do_reloc(t3, n, d2)
                else:
                    self.do_reloc(s, n, -d1)
                continue
            elif r < p_best:
                # наилучший перенос одного сервиса (локальный спуск)
                s = movable[int(rnd.random() * nmov)]
                n = pos[s]
                bd, bm = 0, -1
                for m in allowed[s]:
                    if m == n:
                        continue
                    d = self.dE_reloc(s, m)
                    if d is not None and d < bd:
                        bd, bm = d, m
                if bm >= 0 and bd < 0:
                    self.do_reloc(s, bm, bd)
                continue
            elif r < p_close:
                self.close_node(T)
                continue
            elif r < p_open:
                self.open_node(T)
                continue
            else:
                s = movable[int(rnd.random() * nmov)]
                n = pos[s]
                al = allowed[s]
                m = al[int(rnd.random() * len(al))]
            if m == n:
                continue
            if not soft and (cu[m] + scpu[s] > cap_cpu[m] or ru[m] + sram[s] > cap_ram[m]):
                continue
            # dE из членов QUBO: потоки + активация + штраф реплик
            d = 0
            Wn, Wm = W[n], W[m]
            for t2, v in adj[s]:
                q = pos[t2]
                if q != n:
                    d -= v * Wn[q]
                if q != m:
                    d += v * Wm[q]
            if cnt[m] == 0:
                d += act[m]
            if cnt[n] == 1:
                d -= act[n]
            dcg = 0
            g = grp[s]
            if g >= 0:
                zm, zn = zone[m], zone[n]
                if zm != zn:
                    gzg = gz[g]
                    dcg = gzg[zm] - gzg[zn] + 1
                    d += P_replica * dcg
            if soft:
                d += self.soft_res_dE(s, n, m)
            if d <= 0 or (d < 15 * T and rnd.random() < mexp(-d / T)):
                self.do_reloc(s, m, d)
        return it

    # ---------------- основной план поиска ----------------

    def search(self):
        self.construct()
        if self.S == 0:
            self.best_pos = []
            self.best_E = 0
            self.emit_best()
            return
        if self.soft_cap:
            # ремонт: min-conflicts, затем DFS-конструкция с возвратом;
            # фолбэк — мягкий отжиг по ресурсному штрафу
            while self.soft_cap and now() < min(2.0, LIMIT - 1.0):
                if self.min_conflicts(now() + 0.6):
                    break
                p = self.dfs_construct(now() + 0.25)
                if p is not None:
                    self.load_state(p)
                    break
                p = self.greedy(self.rnd.random() * 0.5, relaxed=True)
                if p is not None:
                    self.load_state(p)
            if self.conflicts == 0 and self.ncv == 0:
                self.soft_cap = False
                if self.best_pos is None:
                    self.best_E = self.E
                    self.best_pos = self.pos[:]
                    self.best_printed = False
                self.emit_best()
            else:
                while self.soft_cap and now() < LIMIT - 0.2:
                    self.estimate_T0()
                    self.segment_soft(min(now() + 0.6, LIMIT - 0.15))
                if self.best_pos is not None:
                    self.emit_best()
        else:
            # жадный старт допустим: сразу отдаем его судье (Q1)
            self.best_E = self.E
            self.best_pos = self.pos[:]
            self.best_printed = False
            self.emit_best()
        if not self.movable:
            self.emit_best()
            return
        self.estimate_T0()
        Ts = self.T0
        Te = max(0.02, Ts * 0.002)
        # фаза 1: до отсечки 1с — полный цикл отжига от жадного старта
        t1 = min(0.95, LIMIT - 0.05)
        self.total_it += self.segment(t1, Ts, Te, kick_k=0, reload=False)
        # фаза 2: до ~2.9с — рестарты от лучшего со средним нагревом
        heat = KN["heat0"]
        kick_frac = KN["kick0"]
        while now() < min(2.9, LIMIT - 0.4):
            it = self.segment(now() + KN["seg1"], Ts * heat, Te,
                              kick_k=max(2, int(self.S * kick_frac)))
            self.total_it += it
            if it == 0:
                break
        # фаза 3: длинные сегменты, нагрев затухает
        while now() < LIMIT - 0.8:
            it = self.segment(now() + KN["seg2"], Ts * heat, Te,
                              kick_k=max(2, int(self.S * kick_frac)))
            self.total_it += it
            if it == 0:
                break
            heat = max(KN["heat_min"], heat * KN["heat_decay"])
            kick_frac *= 0.85
        # финал: холодный спуск от лучшего
        if now() < LIMIT:
            self.total_it += self.segment(
                LIMIT, max(Te, Ts * 0.04), min(Te, 0.5),
                kick_k=0, reload=True, cold=True)
        self.emit_best()


def main():
    try:
        data = sys.stdin.buffer.read()
        data = data.removeprefix(b"\xef\xbb\xbf")
        inst = json.loads(data.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(f"input error: {exc!r}\n")
        return
    Solver(inst)


if __name__ == "__main__":
    main()
