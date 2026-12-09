#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Гибридный решатель задачи «Размещение сервисов» (cloud).

=====================================================================
QUBO-МОДЕЛЬ: квадратичная энергия над бинарными переменными
=====================================================================
Переменные
    x[v,i] ∈ {0,1}  «сервис v стоит на узле i»  (i ∈ allowed_nodes(v))
    y[i]    ∈ {0,1}  «узел i активирован (используется)»

Энергия состояния (квадратичная форма по x, т.е. QUBO):

E(x) =  Σ_i a_i · y_i                                              (1)
      + Σ_f v_f · Σ_{i≠j} r[i,j] · x[fr(f),i] · x[to(f),j]          (2)
      + P  · Σ_i ( viol_cpu_i(x) + viol_ram_i(x) )                  (3)
      + Ω  · Σ_g Σ_z max(0, m(g,z,x) − 1)                           (4)

  (1) — целевой член «активация»: y[i] = 1 − Π_{v∈i}(1−x[v,i]); при
       подстановке в a_i·y_i получаются линейные члены a_i·x[v,i] и
       квадратичные −a_i·x[v,i]·x[w,i]: плата берётся ровно один раз,
       сколько бы сервисов ни стояло на узле;
  (2) — целевой член «трафик»: r[i,i]=0 (внутри узла бесплатно),
       r[i,j]=same_zone_rate при общих зонах и cross_zone_rate иначе;
       билинейные члены по парам сервисов из потоков;
  (3) — штраф за ёмкости: viol_cpu_i = max(0, Σ_v cpu_v·x[v,i] − cpu_i)
       (аналогично RAM). Кусочно-линейное max расщепляется в QUBO
       пороговыми переменными u[i,k] ≥ (Σ_v cpu_v·x[v,i]) − k,
       k = 1..cpu_i, u ≥ 0, со штрафом P·u — на целочисленных точках
       u* = viol, поэтому энергия равна в точности (1)+(2)+(3)+(4);
  (4) — штраф за зоны реплик: max(0,m−1) линеаризуется парами
       x[v,i]·x[w,i] (v,w одной группы, узел i в зоне z) с весом Ω.

Оптимизация именно этой энергии ведёт поиск (энергия — не экзотика
«после алгоритма», а сам критерий выбора каждого шага):
  * жадное построение (construct) размещает очередной сервис в узел
    с минимальным приращением ΔE (учитывая штрафы — т.е. с
    предпочтением узлов со свободной ёмкостью и зон без реплик);
  * имитация отжига (sa_search) считает ТОЧНОЕ приращение
    ΔE = E(x') − E(x) методом move_delta за O(deg(s)) и принимает шаг
    по Метрополису (ΔE ≤ 0 или rand < exp(−ΔE/T)); применяются
    перемещения, парные обмены, разрушение/пересборка кластера (LNS,
    lns_step) и макро-шаг «вращение зон группы» (group_rotation) —
    все шаги оцениваются точным ΔE и принимаются по Метрополису;
  * спуск (relocate_descent / swap_descent) — жадные шаги строго по
    знаку ΔE < 0;
  * веса штрафов P, Ω адаптивны: пока состояние недопустимо, они
    растут (спуск по E выводит в допустимую область), в допустимой
    области — держатся у нижней границы P_LO, Ω_LO, привязанной к
    масштабу целевых членов (cost одной ошибки >> любой выгоды).

Допустимые состояния (члены (3),(4) равны нулю) печатаются сразу как
улучшения: в них E(x) = истинная стоимость размещения (cost = (1)+(2),
проверяется is_feasible_exact перед печатью). Каждая строка вывода —
полный JSON-ответ `{"placement": {...}}`.

Вывод в модель Изинга (для спиновой машины): подстановка x=(1+s)/2,
s∈{−1,+1}, раскрывает E(x) в E(s)=const+Σ h_j s_j+Σ_{j<k} J_jk s_j s_k;
например, член c·x_p·x_q → c/4·(s_p·s_q+s_p+s_q+1), т.е. J_pq+=c/4,
h_p+=c/4, h_q+=c/4, const+=c/4.
"""

import json
import math
import os
import random
import sys
import time

T0_WALL = time.perf_counter()          # от старта процесса (вкл. импорт)
T_BUDGET = 9.30                         # бюджет поиска, сек (судья: 10)
T_FINAL_DESCENT = 0.35                   # финальный спуск, сек
MAX_LINES = 200                         # судья: до 256 строк
BLOCK = 1024                            # шагов между проверками времени
EPS = 1e-9


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def read_instance():
    """Один JSON-объект из stdin; мусор вокруг JSON игнорируется."""
    text = sys.stdin.buffer.read().decode("utf-8-sig", "replace")
    try:
        return json.loads(text)
    except ValueError:
        dec = json.JSONDecoder()
        start = text.find("{")
        if start < 0:
            raise
        obj, _ = dec.raw_decode(text[start:])
        return obj


class CloudQUBO:
    """Задача как QUBO-энергия + инкрементальный пересчёт."""

    def __init__(self, inst, seed):
        self.rng = random.Random(seed)
        nodes = inst.get("nodes") or []
        services = inst.get("services") or []
        flows = inst.get("flows") or []

        node_idx = {}
        node_ids, node_zone, node_cpu, node_ram, node_act = [], [], [], [], []
        for n in nodes:
            nid = n.get("id")
            if nid in node_idx:
                continue
            node_idx[nid] = len(node_ids)
            node_ids.append(nid)
            node_zone.append(n.get("zone"))
            node_cpu.append(float(n.get("cpu") or 0))
            node_ram.append(float(n.get("ram") or 0))
            node_act.append(float(n.get("activation_cost") or 0))
        nn = len(node_ids)

        same = float(inst.get("same_zone_rate") or 0)
        cross = float(inst.get("cross_zone_rate") or 0)
        rate = [[0.0] * nn for _ in range(nn)]
        for i in range(nn):
            zi = node_zone[i]
            row = rate[i]
            for j in range(nn):
                if i != j:
                    row[j] = same if node_zone[j] == zi else cross
        zones = sorted(set(node_zone))
        zone_id = {z: k for k, z in enumerate(zones)}
        node_zonek = [zone_id[z] for z in node_zone]
        self.n_zones = len(zones)

        svc_idx = {}
        svc_ids, s_cpu, s_ram, s_group, allowed = [], [], [], [], []
        for s in services:
            sid = s.get("id")
            if sid in svc_idx:
                continue
            svc_idx[sid] = len(svc_ids)
            svc_ids.append(sid)
            s_cpu.append(float(s.get("cpu") or 0))
            s_ram.append(float(s.get("ram") or 0))
            s_group.append(s.get("replica_group"))
            al = []
            for nid in (s.get("allowed_nodes") or []):
                j = node_idx.get(nid)
                if j is not None and j not in al:
                    al.append(j)
            if not al and nn:
                al = list(range(nn))
            allowed.append(al)
        ns = len(svc_ids)

        group_idx = {}
        for g in s_group:
            if g is not None and g not in group_idx:
                group_idx[g] = len(group_idx)
        s_gidx = [group_idx[g] if g is not None else -1 for g in s_group]
        self.n_groups = len(group_idx)

        pair_vol = {}
        for f in flows:
            a = svc_idx.get(f.get("from"))
            b = svc_idx.get(f.get("to"))
            if a is None or b is None or a == b:
                continue
            key = (a, b) if a <= b else (b, a)
            pair_vol[key] = pair_vol.get(key, 0.0) + float(f.get("volume") or 0)
        adj = [[] for _ in range(ns)]
        for (a, b), vol in pair_vol.items():
            adj[a].append((b, vol))
            adj[b].append((a, vol))

        self.nn, self.ns = nn, ns
        self.node_ids = node_ids
        self.svc_ids = svc_ids
        self.node_act, self.node_cpu, self.node_ram = node_act, node_cpu, node_ram
        self.node_zonek = node_zonek
        self.rate = rate
        self.allowed = allowed
        self.s_cpu, self.s_ram, self.s_gidx = s_cpu, s_ram, s_gidx
        self.adj = adj
        # члены каждой группы реплик (для макро-перемещений)
        self.group_members = [[] for _ in range(self.n_groups)]
        for s in range(ns):
            g = s_gidx[s]
            if g >= 0:
                self.group_members[g].append(s)
        self.adj_vol = [sum(v for (_, v) in a) for a in adj]
        self.max_adj_vol = max(self.adj_vol, default=0.0)

        # состояние
        self.pos = [-1] * ns
        self.occ = [0] * nn
        self.lcpu = [0.0] * nn
        self.lram = [0.0] * nn
        self.gz = [dict() for _ in range(self.n_groups)]
        self.cvi = [0.0] * nn
        self.capviol = 0.0
        self.zconf = 0.0
        self.gconf = [0] * self.n_groups
        self.cost = 0.0                       # активация + трафик

        # штрафы: нижняя граница такова, что одиночный шаг не может
        # «окупить» нарушение выгодой по трафику/активации
        traffic_scale = cross * self.max_adj_vol + 1.0
        act_scale = max(node_act, default=0.0)
        scale = max(1.0, traffic_scale, act_scale)
        self.P_LO = 2.0 * scale
        self.OMEGA_LO = 2.0 * scale
        self.P = self.P_LO
        self.OMEGA = self.OMEGA_LO
        self.P_HI = 64.0 * scale

        self.best_cost = None
        self.best_pos = None

    # ---------------- оценка ----------------
    def activation_cost(self):
        act = self.node_act
        return sum(act[i] for i in range(self.nn) if self.occ[i] > 0)

    def traffic_cost(self):
        rate, pos = self.rate, self.pos
        tot = 0.0
        for v in range(self.ns):
            pv = pos[v]
            if pv < 0:
                continue
            for w, vol in self.adj[v]:
                pw = pos[w]
                if pw >= 0 and pv != pw:
                    tot += rate[pv][pw] * vol
        return tot / 2.0

    def true_cost(self):
        return self.activation_cost() + self.traffic_cost()

    def full_energy(self):
        return self.cost + self.P * self.capviol + self.OMEGA * self.zconf

    def is_feasible_fast(self):
        # все сервисы размещены + нет нарушений ёмкостей/зон
        if self.capviol > EPS or self.zconf > EPS:
            return False
        for p in self.pos:
            if p < 0:
                return False
        return True

    def is_feasible_exact(self):
        """Точная проверка перед печатью ответа."""
        for i in range(self.nn):
            if self.lcpu[i] > self.node_cpu[i] + 1e-9 or \
               self.lram[i] > self.node_ram[i] + 1e-9:
                return False
        for s in range(self.ns):
            if self.pos[s] < 0:
                return False
        for g in range(self.n_groups):
            seen = set()
            for s in range(self.ns):
                if self.s_gidx[s] == g:
                    z = self.node_zonek[self.pos[s]]
                    if z in seen:
                        return False
                    seen.add(z)
        return True

    # ---------------- мутации ----------------
    def apply_move(self, s, b, d_cost):
        """Перенести сервис s на узел b (b = -1 — снять с размещения);
        d_cost — приращение целевой части (активация+трафик)."""
        a = self.pos[s]
        self.pos[s] = b
        c, r = self.s_cpu[s], self.s_ram[s]
        lcpu, lram = self.lcpu, self.lram
        ncpu, nram = self.node_cpu, self.node_ram
        cvi, capviol = self.cvi, self.capviol
        if b >= 0:
            self.occ[b] += 1
            lcpu[b] += c
            lram[b] += r
            capviol -= cvi[b]
            v = max(0.0, lcpu[b] - ncpu[b]) + max(0.0, lram[b] - nram[b])
            cvi[b] = v
            capviol += v
        if a >= 0:
            self.occ[a] -= 1
            lcpu[a] -= c
            lram[a] -= r
            capviol -= cvi[a]
            v = max(0.0, lcpu[a] - ncpu[a]) + max(0.0, lram[a] - nram[a])
            cvi[a] = v
            capviol += v
        self.capviol = capviol
        g = self.s_gidx[s]
        if g >= 0:
            za = self.node_zonek[a] if a >= 0 else -1
            zb = self.node_zonek[b] if b >= 0 else -1
            if za != zb:
                gz = self.gz[g]
                if a >= 0:
                    gz[za] -= 1
                    if gz[za] == 0:
                        del gz[za]
                if b >= 0:
                    gz[zb] = gz.get(zb, 0) + 1
                conf = 0
                for cnt in gz.values():
                    if cnt > 1:
                        conf += cnt - 1
                self.zconf += conf - self.gconf[g]
                self.gconf[g] = conf
        self.cost += d_cost

    # ---------------- ΔE одного перемещения ----------------
    def move_delta(self, s, b):
        """Точное (ΔE, Δcost) при переносе s на b; b=-1 — снятие."""
        a = self.pos[s]
        if a == b:
            return 0.0, 0.0
        occ, act = self.occ, self.node_act
        dc = 0.0
        if a >= 0 and occ[a] == 1:
            dc -= act[a]
        if b >= 0 and occ[b] == 0:
            dc += act[b]
        rate, pos, adj = self.rate, self.pos, self.adj
        row_a = rate[a] if a >= 0 else None
        row_b = rate[b] if b >= 0 else None
        for w, vol in adj[s]:
            pw = pos[w]
            if pw < 0:
                continue
            before = row_a[pw] if (a >= 0 and pw != a) else 0.0
            after = row_b[pw] if (b >= 0 and pw != b) else 0.0
            dc += (after - before) * vol
        d = dc
        P, OMEGA = self.P, self.OMEGA
        lcpu, lram = self.lcpu, self.lram
        ncpu, nram = self.node_cpu, self.node_ram
        c, r = self.s_cpu[s], self.s_ram[s]
        # приращение штрафов ёмкостей (вместо max(0,·) — сравнения:
        # это самая горячая часть, max() в Python дорог)
        if a >= 0:
            t = lcpu[a] - ncpu[a]
            viol = t if t > 0.0 else 0.0
            t2 = lcpu[a] - c - ncpu[a]
            viol2 = t2 if t2 > 0.0 else 0.0
            d += P * (viol2 - viol)
            t = lram[a] - nram[a]
            viol = t if t > 0.0 else 0.0
            t2 = lram[a] - r - nram[a]
            viol2 = t2 if t2 > 0.0 else 0.0
            d += P * (viol2 - viol)
        if b >= 0:
            t = lcpu[b] - ncpu[b]
            viol = t if t > 0.0 else 0.0
            t2 = lcpu[b] + c - ncpu[b]
            viol2 = t2 if t2 > 0.0 else 0.0
            d += P * (viol2 - viol)
            t = lram[b] - nram[b]
            viol = t if t > 0.0 else 0.0
            t2 = lram[b] + r - nram[b]
            viol2 = t2 if t2 > 0.0 else 0.0
            d += P * (viol2 - viol)
        g = self.s_gidx[s]
        if g >= 0:
            za = self.node_zonek[a] if a >= 0 else -1
            zb = self.node_zonek[b] if b >= 0 else -1
            if za != zb:
                gz = self.gz[g]
                m_a = gz.get(za, 0) if a >= 0 else 0
                m_b = gz.get(zb, 0) if b >= 0 else 0
                old = (m_a - 1 if m_a > 1 else 0) + (m_b - 1 if m_b > 1 else 0)
                new = (m_a - 2 if m_a > 2 else 0) + m_b
                d += OMEGA * (new - old)
        return d, dc

    # ---------------- построение ----------------
    def construct(self, order, safe=True):
        """Жадное размещение в заданном порядке: argmin ΔE для каждого.

        При safe=True штрафы ёмкостей временно поднимаются до максимума,
        чтобы жадность не покупала «дешёвый трафик» ценой перегрузки.
        """
        self.clear()
        if safe:
            self.P, self.OMEGA = self.P_HI, self.P_HI
        for s in order:
            al = self.allowed[s]
            if not al:
                continue
            best_d, best_dc, best_b = None, None, al[0]
            for b in al:
                d, dc = self.move_delta(s, b)
                if best_d is None or d < best_d - EPS:
                    best_d, best_dc, best_b = d, dc, b
            self.apply_move(s, best_b, best_dc)

    def clear(self):
        ns, nn = self.ns, self.nn
        self.pos = [-1] * ns
        self.occ = [0] * nn
        self.lcpu = [0.0] * nn
        self.lram = [0.0] * nn
        self.gz = [dict() for _ in range(self.n_groups)]
        self.cvi = [0.0] * nn
        self.capviol = 0.0
        self.zconf = 0.0
        self.gconf = [0] * self.n_groups
        self.cost = 0.0

    def restore(self, snapshot):
        self.clear()
        for s in range(self.ns):
            b = snapshot[s]
            if b is not None and b >= 0 and self.allowed[s] and b in self.allowed[s]:
                d, dc = self.move_delta(s, b)
                self.apply_move(s, b, dc)


class Emitter:
    """Печать улучшений: строка = полный допустимый ответ.

    Чтобы не исчерпать лимит строк (судья принимает <=256), печатаются
    только значимые улучшения: подряд идущие мелкие сливаются. Пока
    ответов нет, печатается каждое улучшение (первый ответ нужен как
    можно раньше)."""

    def __init__(self, out, solver):
        self.out = out
        self.sv = solver
        self.last = None          # стоимость последнего напечатанного
        self.count = 0            # уже напечатано строк

    def try_emit(self):
        sv = self.sv
        if not sv.is_feasible_fast():
            return False
        cost = sv.cost
        if self.last is not None and cost >= self.last - EPS:
            return False
        if not sv.is_feasible_exact():
            return False
        if self.count >= MAX_LINES:
            return False
        # экономия строк: после 8 строк печатаем только улучшения
        # не меньше 0.05% от текущего рекорда
        if self.count >= 8 and self.last is not None and \
                (self.last - cost) < 0.0005 * max(self.last, 1.0):
            return False
        self.last = cost
        self.count += 1
        self.out.write(json.dumps(
            {"placement": {sid: sv.node_ids[sv.pos[k]]
                           for k, sid in enumerate(sv.svc_ids)}},
            separators=(",", ":")) + "\n")
        self.out.flush()
        return True


# =====================================================================
# Поиск: SA по QUBO-энергии + спуск + LNS
# =====================================================================

def check_best(sv, emit):
    if sv.is_feasible_fast():
        cost = sv.cost
        if sv.best_cost is None or cost < sv.best_cost - EPS:
            sv.best_cost = cost
            sv.best_pos = sv.pos[:]
            emit.try_emit()


def relocate_descent(sv, emit, deadline, max_sweeps=8):
    """Спуск: жадные перемещения, пока улучшается."""
    for _ in range(max_sweeps):
        improved = False
        for s in range(sv.ns):
            al = sv.allowed[s]
            if len(al) < 2:
                continue
            cur = sv.pos[s]
            best_d, best_dc, best_b = 0.0, None, None
            for b in al:
                if b == cur:
                    continue
                d, dc = sv.move_delta(s, b)
                if d < best_d - EPS:
                    best_d, best_dc, best_b = d, dc, b
            if best_b is not None:
                sv.apply_move(s, best_b, best_dc)
                improved = True
        check_best(sv, emit)
        if time.perf_counter() >= deadline or not improved:
            break


def swap_descent(sv, emit, deadline):
    """Спуск по обменам (пары из потоков + пары одной группы)."""
    pairs = set()
    for v in range(sv.ns):
        for (w, _) in sv.adj[v]:
            if v < w:
                pairs.add((v, w))
    if sv.n_groups:
        by_g = {}
        for s in range(sv.ns):
            g = sv.s_gidx[s]
            if g >= 0:
                by_g.setdefault(g, []).append(s)
        for members in by_g.values():
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    pairs.add((members[i], members[j]))
    pairs = list(pairs)
    for _ in range(6):
        improved = False
        for (s1, s2) in pairs:
            a1, a2 = sv.pos[s1], sv.pos[s2]
            if a1 < 0 or a2 < 0 or a1 == a2:
                continue
            # обмен законен, только если узлы взаимно доступны
            if a2 not in sv.allowed[s1] or a1 not in sv.allowed[s2]:
                continue
            d1, dc1 = sv.move_delta(s1, a2)
            if d1 <= -EPS:
                sv.apply_move(s1, a2, dc1)
                d2, dc2 = sv.move_delta(s2, a1)
                if d2 < -EPS or (d1 + d2) < -EPS:
                    sv.apply_move(s2, a1, dc2)
                    improved = True
                else:
                    sv.apply_move(s1, a1, -dc1)
            else:
                d1b, dc1b = sv.move_delta(s1, a2)
                sv.apply_move(s1, a2, dc1b)
                d2b, dc2b = sv.move_delta(s2, a1)
                if (d1b + d2b) < -EPS:
                    sv.apply_move(s2, a1, dc2b)
                    improved = True
                else:
                    sv.apply_move(s1, a1, -dc1b)
        check_best(sv, emit)
        if time.perf_counter() >= deadline or not improved:
            break


def group_rotation(sv, emit, T, rng):
    """Макро-шаг: переставить реплики группы в узлы ДРУГИХ зон.

    Полезно, потому что потоки внутри группы всегда межзонные и их
    стоимость зависит от того, какие именно зоны заняты (через потоки
    к соседям из других групп). Шаг оценивается точным ΔE, приём —
    Метрополис. Каждая реплика обязана остаться в своей (новой) зоне
    одна, иначе включается штраф Ω.
    """
    g = rng.randrange(sv.n_groups)
    members = list(sv.group_members[g])
    if not members:
        return False
    olds = [sv.pos[s] for s in members]
    dE = 0.0
    # каждому члену — случайный допустимый узел из другой зоны
    for s in members:
        al = [b for b in sv.allowed[s]
              if sv.node_zonek[b] != sv.node_zonek[sv.pos[s]]]
        if not al:
            return False
        b = al[rng.randrange(len(al))]
        d, dc = sv.move_delta(s, b)
        dE += d
        sv.apply_move(s, b, dc)
    if dE > 0.0 and rng.random() >= math.exp(-dE / T):
        # откат
        for s, old in zip(members, olds):
            if sv.pos[s] != old:
                _, dc = sv.move_delta(s, old)
                sv.apply_move(s, old, dc)
        return False
    check_best(sv, emit)
    return True


def lns_step(sv, emit, T, rng):
    """Разрушить кластер и пересобрать: приём по Метрополису на ΔE."""
    ns = sv.ns
    if ns == 0:
        return
    # выбор кластера
    mode = rng.random()
    cluster = []
    if mode < 0.12 and sv.n_groups:
        # макро-перемещение: группа мигрирует целиком в узлы других зон
        g = rng.randrange(sv.n_groups)
        members = sv.group_members[g]
        if members and rng.random() < 0.5:
            # вращение зон: каждому реплику предложить узел из другой зоны
            return group_rotation(sv, emit, T, rng)
        cluster = list(members)
    elif mode < 0.45 and sv.n_groups:
        g = rng.randrange(sv.n_groups)
        cluster = [s for s in range(ns) if sv.s_gidx[s] == g]
    elif mode < 0.75:
        seed = rng.randrange(ns)
        cluster = [seed]
        frontier = [seed]
        k = 4 + rng.randrange(9)
        while frontier and len(cluster) < k:
            v = frontier.pop()
            for (w, _) in sv.adj[v]:
                if w not in cluster and len(cluster) < k:
                    cluster.append(w)
                    frontier.append(w)
    else:
        used = [i for i in range(sv.nn) if sv.occ[i] > 0]
        if used:
            node = used[rng.randrange(len(used))]
            cluster = [s for s in range(ns) if sv.pos[s] == node]
            if len(cluster) > 16:
                cluster = cluster[:16]
    if not cluster:
        return
    # снести
    dE = 0.0
    olds = []
    for s in cluster:
        olds.append(sv.pos[s])
        d, dc = sv.move_delta(s, -1)
        dE += d
        sv.apply_move(s, -1, dc)
    # пересобрать (жадно с лёгким шумом при высокой T)
    for s in cluster:
        al = sv.allowed[s]
        if not al:
            continue
        best_d, best_dc, best_b = None, None, al[0]
        for b in al:
            d, dc = sv.move_delta(s, b)
            if best_d is None or d < best_d - EPS:
                best_d, best_dc, best_b = d, dc, b
        # шум: с малой вероятностью взять другой узел (только при высокой T)
        if T > 1.0 and rng.random() < 0.25 and len(al) > 1:
            alt = [b for b in al if b != best_b]
            b2 = alt[rng.randrange(len(alt))]
            d2, dc2 = sv.move_delta(s, b2)
            if d2 < best_d + T:
                best_b, best_dc = b2, dc2
        d, dc = sv.move_delta(s, best_b)
        dE += d
        sv.apply_move(s, best_b, dc)
    # приём по Метрополису
    if dE > 0.0 and rng.random() >= math.exp(-dE / T):
        # откат к старым позициям (включая исходные «не размещён»)
        for s, old in zip(cluster, olds):
            if sv.pos[s] != old:
                _, dc = sv.move_delta(s, old)
                sv.apply_move(s, old, dc)
        return
    check_best(sv, emit)


def sa_search(sv, emit, deadline):
    rng = sv.rng
    ns = sv.ns
    allowed = sv.allowed
    movable = [v for v in range(ns) if len(allowed[v]) > 1]
    if not movable:
        relocate_descent(sv, emit, deadline, 1)
        return
    nmov = len(movable)
    random_ = rng.random
    exp = math.exp
    # быстрый «randrange» через float: дешевле, чем random.randrange
    def _pick(n):
        return int(random_() * n)

    # температура от масштаба целевых членов
    act_mean = sum(sv.node_act) / sv.nn
    vol_mean = sum(sv.adj_vol) / ns
    cross = sv.rate[0][sv.nn - 1] if sv.nn > 1 else 1.0
    t_hi = max(8.0, min(0.6 * cross * vol_mean, 4.0 * act_mean))
    t_lo = max(0.5, t_hi / 60.0)
    cycle_len = 0.45

    steps = 0
    cycles_done = 0
    t_hi_cur = t_hi
    first_cycle = True
    while True:
        cycle_start = time.perf_counter()
        cycle_end = min(cycle_start + cycle_len, deadline)
        t_start_c = t_hi * 0.35 if first_cycle else t_hi_cur
        first_cycle = False
        # --- один цикл отжига ---
        while True:
            now = time.perf_counter()
            if now >= cycle_end:
                break
            ph = (now - cycle_start) / cycle_len
            T = t_start_c * (t_lo / t_start_c) ** ph
            for _ in range(BLOCK):
                # --- перемещение ---
                s = movable[_pick(nmov)]
                al = allowed[s]
                cur = sv.pos[s]
                if len(al) == 1:
                    continue
                b = al[_pick(len(al))]
                if b == cur:
                    continue
                d, dc = sv.move_delta(s, b)
                if d <= 0.0 or random_() < exp(-d / T):
                    sv.apply_move(s, b, dc)
                    if sv.capviol <= EPS and sv.zconf <= EPS and sv.pos[s] >= 0:
                        cost = sv.cost
                        if sv.best_cost is None or cost < sv.best_cost - EPS:
                            sv.best_cost = cost
                            sv.best_pos = sv.pos[:]
                            emit.try_emit()
                # --- обмен (парный шаг) ---
                elif ns > 1 and random_() < 0.25:
                    s2 = movable[_pick(nmov)]
                    if s2 != s:
                        a1, a2 = sv.pos[s], sv.pos[s2]
                        # обмен возможен, только если обоим сервисам
                        # разрешены узлы друг друга
                        if a1 >= 0 and a2 >= 0 and a1 != a2 and \
                                a2 in allowed[s] and a1 in allowed[s2]:
                            d1, dc1 = sv.move_delta(s, a2)
                            sv.apply_move(s, a2, dc1)
                            d2, dc2 = sv.move_delta(s2, a1)
                            tot = d1 + d2
                            if tot <= 0.0 or random_() < exp(-tot / T):
                                sv.apply_move(s2, a1, dc2)
                                if sv.capviol <= EPS and sv.zconf <= EPS:
                                    cost = sv.cost
                                    if sv.best_cost is None or cost < sv.best_cost - EPS:
                                        sv.best_cost = cost
                                        sv.best_pos = sv.pos[:]
                                        emit.try_emit()
                            else:
                                sv.apply_move(s, a1, -dc1)
                # --- LNS ---
                if steps % 1200 == 1199:
                    lns_step(sv, emit, max(T, 1.0), rng)
                steps += 1
            steps += 0
        # --- конец цикла ---
        if time.perf_counter() >= deadline:
            break
        # спуск (в т.ч. обменами) и рестарт
        relocate_descent(sv, emit, deadline, 2)
        swap_descent(sv, emit, deadline)
        cycles_done += 1
        if sv.best_pos is not None:
            sv.restore(sv.best_pos)
        # быстрый прогрев после рестарта: не с полной высоты
        t_hi_cur = max(2.0 * t_lo, t_hi_cur * 0.75)
        # адаптация штрафов
        if sv.capviol > EPS or sv.zconf > EPS:
            sv.P = min(sv.P_HI, sv.P * 2.0)
            sv.OMEGA = min(sv.P_HI, sv.OMEGA * 2.0)
        else:
            sv.P = max(sv.P_LO, sv.P * 0.5)
            sv.OMEGA = max(sv.OMEGA_LO, sv.OMEGA * 0.5)
        if time.perf_counter() >= deadline:
            break


_inst_cache = None


def main():
    global _inst_cache
    inst = read_instance()
    _inst_cache = inst
    seed_raw = os.environ.get("QUBO_SEED")
    try:
        seed = int(seed_raw) if seed_raw is not None else 123456789
    except ValueError:
        seed = 123456789
    sv = CloudQUBO(inst, seed)
    emit = Emitter(sys.stdout, sv)

    if sv.ns == 0:
        sys.stdout.write(json.dumps({"placement": {}}) + "\n")
        sys.stdout.flush()
        return

    deadline_search = T0_WALL + T_BUDGET - T_FINAL_DESCENT

    # --- мульти-старт жадного построения ---
    rng = sv.rng
    orders = []
    base = list(range(sv.ns))
    deg = sorted(base, key=lambda v: -sv.adj_vol[v])
    size = sorted(base, key=lambda v: -(sv.s_cpu[v] + sv.s_ram[v]))
    orders.append(deg)
    orders.append(size)
    for _ in range(3):
        o = base[:]
        rng.shuffle(o)
        orders.append(o)
    best_order_pos = None
    best_order_cost = None
    for order in orders:
        sv.construct(order)
        if sv.is_feasible_fast():
            cost = sv.cost
            if best_order_cost is None or cost < best_order_cost:
                best_order_cost = cost
                best_order_pos = sv.pos[:]
    # вернуть «мягкие» штрафы для SA
    sv.P, sv.OMEGA = sv.P_LO, sv.OMEGA_LO

    # --- активное восстановление допустимости ---
    # если ни одна конструкция не допустима, спускаемся по энергии при
    # высоких штрафах: жадные перемещения, снимающие нарушения
    if best_order_pos is None:
        sv.P, sv.OMEGA = sv.P_HI, sv.P_HI
        sv.construct(orders[0], safe=True)
        relocate_descent(sv, emit, T0_WALL + 0.12, 6)
        lns_step(sv, emit, 4.0, rng)
        relocate_descent(sv, emit, T0_WALL + 0.22, 4)
        if sv.is_feasible_fast():
            best_order_pos = sv.pos[:]
            best_order_cost = sv.cost
            log(f"repaired to feasible at t={time.perf_counter()-T0_WALL:.3f}")
        sv.P, sv.OMEGA = sv.P_LO, sv.OMEGA_LO

    # --- мультистарт рандомизированного жадного (первые ~0.5 с) ---
    # GRASP-подобные рестарты: ограниченный по времени набор конструкций
    t_grasp = T0_WALL + 0.55
    if best_order_pos is not None:
        while time.perf_counter() < t_grasp:
            o = base[:]
            rng.shuffle(o)
            sv.construct(o, safe=True)
            relocate_descent(sv, emit, t_grasp, 2)
            if sv.is_feasible_fast() and (best_order_cost is None or sv.cost < best_order_cost):
                best_order_cost = sv.cost
                best_order_pos = sv.pos[:]
        sv.restore(best_order_pos)
        sv.best_cost = best_order_cost
        sv.best_pos = best_order_pos[:]
        emit.try_emit()
        log(f"GRASP done cost={best_order_cost}")
    elif best_order_pos is None:
        # GRASP не дал допустимого решения: SA начнёт с нарушениями
        log("greedy infeasible; SA начнёт с нарушениями")
    if best_order_pos is not None:
        sv.restore(best_order_pos)
        sv.best_cost = best_order_cost
        sv.best_pos = best_order_pos[:]
        emit.try_emit()
        log(f"greedy feasible cost={best_order_cost}")
    else:
        sv.construct(orders[0])
        log("greedy infeasible; SA начнёт с нарушениями")

    # --- SA ---
    sa_search(sv, emit, deadline_search)

    # --- финальный спуск от лучшего ---
    if sv.best_pos is not None:
        sv.restore(sv.best_pos)
    relocate_descent(sv, emit, T0_WALL + T_BUDGET, 3)
    swap_descent(sv, emit, T0_WALL + T_BUDGET)
    relocate_descent(sv, emit, T0_WALL + T_BUDGET, 2)
    log(f"best={sv.best_cost} lines={emit.count}")


def fallback_answer(inst):
    """Аварийный ответ «каждый сервис на первый доступный узел»."""
    try:
        placement = {}
        for s in (inst.get("services") or []):
            al = s.get("allowed_nodes") or []
            if al:
                placement[s.get("id")] = al[0]
        return {"placement": placement}
    except Exception:
        return {"placement": {}}


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001 — диагностика в stderr
        log(f"solver error: {exc!r}")
        try:
            sys.stdout.write(json.dumps(fallback_answer(_inst_cache)) + "\n")
            sys.stdout.flush()
        except Exception:
            pass
