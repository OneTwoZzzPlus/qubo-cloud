#!/usr/bin/env python3
"""Комбинация 2: стартовое решение CLDX, поисковый механизм BASE04.

Построитель начального размещения заменён на жадную конструкцию CLDX
(CldxModel + cldx_construct — дословный перенос из solution_claude_extra.py).
QUBO-модель, ядро поиска и отжиг BASE04 не изменены.
"""
import heapq
import json
import math
import os
import random
import sys
import time
from bisect import bisect_right

SEED = int(os.environ.get("QUBO_SEED") or os.environ.get("SOLVER_SEED") or "467335")
T0_PROC = time.perf_counter()
SA_END = 9.5
now = lambda: time.perf_counter() - T0_PROC


# ---------------------------------------------------------------------------
# CLDX: модель и жадная конструкция начального решения.
# Дословный перенос из solution_claude_extra.py (класс Model -> CldxModel,
# construct -> cldx_construct). Используется только как генератор старта:
# индексы узлов и сервисов строятся в порядке входного JSON и совпадают
# с индексами в prepare_instance, поэтому размещение переносится как есть.
# ---------------------------------------------------------------------------

class CldxModel:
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


def cldx_construct(m, rnd, noise=0.0):
    """Жадная конструкция CLDX (heap-greedy), дословный перенос."""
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


class CloudSolver:
    def __init__(self, instance: dict):
        self.rnd = random.Random(SEED)
        self.best = {"E": float("inf"), "pos": None, "printed": True}
        self.output_state = {"count": 0, "time": 0.0}
        
        self.prepare_instance(instance)
        self.prepare_penalty()
        self.prepare_initial_placement()
        self.build_qubo()
        self.init_search_state()
        self.annealing()
    
    def emit(self, placement):
        """Отдаем решение судье (недопустимые размещения не печатаются)"""
        if self.cldx.evaluate(placement) is None:
            return
        plt = {
            self.services[s]["id"]: self.nodes[placement[s]]["id"] 
            for s in range(self.S)
        }
        print(json.dumps({"placement": plt}), flush=True)
        self.output_state["count"] += 1
        self.output_state["time"] = now()
        self.best["printed"] = True
    
    def prepare_instance(self, instance: dict):
        """Распаковочка данных (словари -> матрицы, массивы и индексы)"""
        # Модель CLDX под стартовое решение (комбинация 2: старт CLDX, поиск BASE04)
        self.cldx = CldxModel(instance)
        
        # Ноды и сервисы
        self.nodes, self.services = instance["nodes"], instance["services"]
        self.N, self.S = len(self.nodes), len(self.services)
        self.node_index = {n["id"]: i for i, n in enumerate(self.nodes)}        # ID->index по нодам
        self.service_index = {s["id"]: i for i, s in enumerate(self.services)}  # ID->index по сервисам
        self.node_cpu = [n["cpu"] for n in self.nodes]                          # node index -> CPU
        self.node_ram = [n["ram"] for n in self.nodes]                          # node index -> RAM
        self.activation_cost = [n["activation_cost"] for n in self.nodes]       # node index -> activation_cost
        self.service_cpu = [s["cpu"] for s in self.services]                    # service index -> CPU
        self.service_ram = [s["ram"] for s in self.services]                    # service index -> RAM
        
        # service index -> cписок node indexes, на которые можно поставить сервис
        self.allowed = [[self.node_index[a] for a in s["allowed_nodes"] if a in self.node_index] for s in self.services]
        self.allowed_set = [set(a) for a in self.allowed]   # хешовая версия под in
        self.movable = [s for s in range(self.S) if len(self.allowed[s]) > 1]
        
        # Зоны
        self.zones_list = sorted({n["zone"] for n in self.nodes})
        self.zone_index = {z: i for i, z in enumerate(self.zones_list)}         # ID->index по зонам
        self.zone_of_node = [self.zone_index[n["zone"]] for n in self.nodes]         # node index -> zoneID
        self.Z = len(self.zones_list)
        
        # Группы реплик
        self.group_index = {}             # ID->index по группам
        self.group_of_service = []        # service index -> group index or -1
        for s in self.services:
            g = s.get("replica_group")
            self.group_of_service.append(-1 if g is None else 
                                    self.group_index.setdefault(g, len(self.group_index)))
        self.G = len(self.group_index)
        
        # Матрица стоимости размещения пары сервисов
        # W[n][m] = стоимость разместить S1 на n и S2 на m
        self.same, self.cross = instance["same_zone_rate"], instance["cross_zone_rate"]
        self.W = [[0 if n == m else (self.same if self.zone_of_node[n] == self.zone_of_node[m] else self.cross)
                for m in range(self.N)] for n in range(self.N)]
        
        # Агрегированные потоки между парами сервисов
        # volume: S1,S2 -> volume(S1,S2) = flow(S1,S2)+flow(S2,S1)
        self.volume = {}
        for flow in instance["flows"]:
            s, t = self.service_index[flow["from"]], self.service_index[flow["to"]]
            if s == t:
                continue
            st_key = (s, t) if s < t else (t, s)
            self.volume[st_key] = self.volume.get(st_key, 0) + flow["volume"]
        # adjacency: S1 -> [(S2, volume(S1, S2)), ...]
        self.adjacency = [[] for _ in range(self.S)]
        self.flow_pairs = []
        self.cum_volume = []
        total_volume = 0
        for (s, t), v in self.volume.items():
            self.adjacency[s].append((t, v))
            self.adjacency[t].append((s, v))
            self.flow_pairs.append((s, t, v))
            total_volume += abs(v)
            self.cum_volume.append(total_volume)
        self.total_volume = total_volume
    
    def prepare_penalty(self):
        """[MODEL] Оцениваем масштаб и штрафы на горячую""" 
        
        # Оценка масштаба: максимум по стоимости активации 
        # и всем сетевым взаимодействиям для одного сервиса
        maxdeg = max([sum(v for _, v in self.adjacency[s]) for s in range(self.S)] + [0])
        self.Mscale = max(self.activation_cost) + maxdeg * max(self.same, self.cross)
        
        # Оценка штрафов
        base_penalty = int(4 * self.Mscale) + 1
        # Штраф за нарушение: распределенность нод группы реплик по зонам
        self.P_replica = base_penalty
        # Штраф за нарушение: одна нода на сервис
        self.P_assign = base_penalty
        # Штраф за нарушение: превышение CPU и RAM
        self.P_resources = 2 * base_penalty
        
        # Штрафы: ограничения размещения сервиса на мертвой ноде
        self.P_link = [self.activation_cost[n] + 1 for n in range(self.N)]
    
    def placement_cost(self, placement):
        """[GREEDY] Целевая стоимость допустимого размещения: activation + flows."""
        active = set(placement)
        cost = sum(self.activation_cost[n] for n in active)
        for s, t, volume in self.flow_pairs:
            n, m = placement[s], placement[t]
            if n != m:
                cost += volume * self.W[n][m]
        return cost

    def prepare_initial_placement(self):
        """[GREEDY] Стартовое решение CLDX: heap-greedy cldx_construct (комбинация 2).

        Multi-start конструкция BASE04 (construct_greedy) здесь не используется
        и оставлена ниже как мёртвый код для сравнения. Печать старта идёт через
        emit, который сам отбрасывает недопустимые размещения: конструкция CLDX
        штрафует перегрузку мягко (big), поэтому старт может быть недопустим.
        """
        self.initial_placement = cldx_construct(self.cldx, self.rnd)
        self.emit(self.initial_placement)
        self.best["pos"] = self.initial_placement[:]
        return self.initial_placement

    def construct_greedy(self, noise, variant=0):
        """[GREEDY] Жадная конструкция: узкие сервисы или сервисы с большим flow-degree."""
        p = [-1] * self.S
        cu = [0] * self.N
        ru = [0] * self.N
        c = [0] * self.N
        gzz = [[0] * self.Z for _ in range(self.G)]
        mc = max(self.service_cpu + [1])
        mr = max(self.service_ram + [1])

        if variant == 0:
            order = sorted(range(self.S), key=lambda s: (
                len(self.allowed[s]) + noise * self.rnd.random() * 4,
                -(self.service_cpu[s] / mc + self.service_ram[s] / mr)
                * (1 + noise * self.rnd.random())))
        else:
            order = sorted(range(self.S), key=lambda s: (
                -sum(abs(v) for _, v in self.adjacency[s])
                - noise * self.rnd.random() * 300,
                len(self.allowed[s])))

        scale = self.Mscale * 0.2 + 1
        for s in order:
            bc, bn = None, -1
            for m in self.allowed[s]:
                if (cu[m] + self.service_cpu[s] > self.node_cpu[m]
                        or ru[m] + self.service_ram[s] > self.node_ram[m]):
                    continue
                g = self.group_of_service[s]
                if g >= 0 and gzz[g][self.zone_of_node[m]]:
                    continue

                f = 0
                for t, v in self.adjacency[s]:
                    q = p[t]
                    if q >= 0:
                        f += v * self.W[m][q]
                if c[m] == 0:
                    f += self.activation_cost[m]
                f += noise * self.rnd.random() * scale
                if bc is None or f < bc:
                    bc, bn = f, m

            if bn < 0:
                return None
            p[s] = bn
            cu[bn] += self.service_cpu[s]
            ru[bn] += self.service_ram[s]
            c[bn] += 1
            g = self.group_of_service[s]
            if g >= 0:
                gzz[g][self.zone_of_node[bn]] += 1

        return p

    def build_qubo(self):
        """[MODEL] Сборка модели QUBO"""
        
        # Индексы логических переменных модели
        self.xv = []
        number_of_x = 0
        for s in range(self.S):
            d = {}
            for n in self.allowed[s]:
                d[n] = number_of_x
                number_of_x += 1
            self.xv.append(d)
        self.yv = [number_of_x + n for n in range(self.N)]
        
        # Разряженные коэффициенты QUBO
        self.lin = [0] * (number_of_x + self.N)       # линейные
        self.rows = [{} for _ in range(number_of_x)]  # квадратичные
        
        # E_activation (стоимость активации нод)
        for n in range(self.N):
            self.lin[self.yv[n]] = self.activation_cost[n]
              
        # E_assign (одна нода на сервис) + E_link (сервис на мертвой ноде)          
        for s in range(self.S):
            ids = [self.xv[s][n] for n in self.allowed[s]]
            for n in self.allowed[s]:
                i = self.xv[s][n]
                self.lin[i] = -self.P_assign + self.P_link[n]
                self.rows[i][self.yv[n]] = -self.P_link[n]
            for a in range(len(ids)):
                ra = self.rows[ids[a]]
                for b in range(a + 1, len(ids)):
                    ra[ids[b]] = 2 * self.P_assign
                    self.rows[ids[b]][ids[a]] = 2 * self.P_assign
        
        # E_flows (стоимость сетевого взаимодействия сервисов)
        for (s, t), v in self.volume.items():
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
        
        # Группировка сервисов
        members = {}
        for s in range(self.S):
            if self.group_of_service[s] >= 0:
                members.setdefault(self.group_of_service[s], []).append(s)
        # E_replicas (штраф для пар группы в одной зоне)
        for mem in members.values():
            for a in range(len(mem)):
                for b in range(a + 1, len(mem)):
                    s, t = mem[a], mem[b]
                    for n in self.allowed[s]:
                        i = self.xv[s][n]
                        for m in self.allowed[t]:
                            if self.zone_of_node[n] == self.zone_of_node[m]:
                                j = self.xv[t][m]
                                self.rows[i][j] = self.rows[i].get(j, 0) + self.P_replica
                                self.rows[j][i] = self.rows[j].get(i, 0) + self.P_replica
        
        # Список взаимодействующих сервисов для оптимизации поиска
        # rel[s] -> соседи по потокам и сервисы той же группы реплик
        self.rel = [{t for t, _ in self.adjacency[s]} for s in range(self.S)]
        for mem in members.values():
            for s in mem:
                self.rel[s].update(t for t in mem if t != s)
        self.rel = [list(r_) for r_ in self.rel]
        self.replica_neighbors = [[] for _ in range(self.S)]
        for mem in members.values():
            for s in mem:
                self.replica_neighbors[s] = [t for t in mem if t != s]
    
    def group_energy(self, L, su, cap):
        """[MODEL] Энергия ограничения E_CPU / E_RAM для одного ресурса одного узла
        P_res*(sum w x + sum 2^k u - CAP)^2"""
        d = L + su - cap
        return self.P_resources * d * d
    
    def load(self, p):
        """[MODEL] Загрузка состояния поиска из размещения p"""

        Lc, Lr = self.Lc, self.Lr
        for n in range(self.N):
            self.cnt[n] = 0
            self.zy[n] = 0
            self.on[n].clear()
            Lc[n] = Lr[n] = 0
        for g in range(self.G):
            for z in range(self.Z):
                self.group_zone_counts[g][z] = 0

        # Заполняем состояние по каждому сервису
        for s in range(self.S):
            n = p[s]
            self.pos[s] = n
            self.cnt[n] += 1
            self.on[n].add(s)
            self.zy[n] = 1
            Lc[n] += self.service_cpu[s]
            Lr[n] += self.service_ram[s]
            if self.group_of_service[s] >= 0:
                self.group_zone_counts[self.group_of_service[s]][self.zone_of_node[n]] += 1

        # Подсчитываем конфликты реплик
        vi = 0
        for g in range(self.G):
            for z in range(self.Z):
                k = self.group_zone_counts[g][z]
                vi += k * (k - 1) // 2
        self.replica_conflict_count[0] = vi

        # Кэш ресурсного штрафа узлов (у допустимого размещения все нули)
        pen = self.pen
        self.n_over = 0
        for n in range(self.N):
            pen[n] = self._node_penalty(n, Lc[n], Lr[n])
            if pen[n] > 0.0:
                self.n_over += 1
        self.E[0] = self.full_energy()

    def full_energy(self):
        """[MODEL] Полная QUBO-энергия текущего one-hot состояния."""
        e = self.P_assign * self.S
        for n in range(self.N):
            if self.zy[n]:
                e += self.lin[self.yv[n]]
        for s in range(self.S):
            n = self.pos[s]
            i = self.xv[s][n]
            e += self.lin[i]
            if self.zy[n]:
                e += self.rows[i].get(self.yv[n], 0)
            for t in self.rel[s]:
                if t > s:
                    j = self.xv[t][self.pos[t]]
                    e += self.rows[i].get(j, 0)
        for n in range(self.N):
            cap = self.node_cpu[n]
            e += self.group_energy(self.Lc[n], max(0, cap - self.Lc[n]), cap)
            cap = self.node_ram[n]
            e += self.group_energy(self.Lr[n], max(0, cap - self.Lr[n]), cap)
        return e

    def init_search_state(self):
        """[SEARCH] Инициализация ядра поиска"""
        # pos[сервисы] = нода, на которой размещен (оптимизация ходов на разборе x-битов)
        self.pos = [-1] * self.S
        # on - обратное отображение pos
        self.on = [set() for _ in range(self.N)]
        # y-биты (какие биты активны)
        self.zy = [0] * self.N
        # cnt[нода] = число сервисов на ноде (оптимизация ходов на разборе y-битов)
        self.cnt = [0] * self.N
        
        # CPU / RAM: загрузка узлов (рабочей копии нет — откаты больше не нужны)
        self.Lc, self.Lr = [0] * self.N, [0] * self.N     # текущая загрузка
        # Кэш ресурсного штрафа узлов и число перегруженных узлов
        self.pen = [0.0] * self.N
        self.n_over = 0
        
        # Количество реплик каждой группы в каждой зоне
        self.group_zone_counts = [[0] * self.Z for _ in range(self.G)]
        # Количество конфликтующих пар реплик
        self.replica_conflict_count = [0]
        # Текущая энергия
        self.E = [0.0]
    
    def report(self):
        """[SEARCH] Сохранение лучшего допустимого размещения"""
        if self.replica_conflict_count[0] == 0 and self.E[0] < self.best["E"] - 1e-9:
            self.best["E"] = self.E[0]
            self.best["pos"] = self.pos[:]
            self.best["printed"] = False
            if self.output_state["count"] < 240 and now() - self.output_state["time"] > 0.03:
                self.emit(self.best["pos"])

    def flush_best(self):
        """[SEARCH] Вывод отложенного лучшего решения"""
        if (not self.best["printed"] and self.output_state["count"] < 240
                and now() - self.output_state["time"] > 0.03):
            self.emit(self.best["pos"])

    def _node_penalty(self, n, lc, lr):
        """[SEARCH] Ресурсный штраф узла n при загрузках CPU/RAM = (lc, lr):
        P_res * (max(0, lc - CAP_cpu)^2 + max(0, lr - CAP_ram)^2)."""
        dc = lc - self.node_cpu[n]
        dr = lr - self.node_ram[n]
        p = self.P_resources
        return (p * dc * dc if dc > 0 else 0.0) + (p * dr * dr if dr > 0 else 0.0)

    def _refresh_pen(self, n):
        """[SEARCH] Обновить кэш ресурсного штрафа узла n после смены загрузки."""
        old = self.pen[n]
        new = self._node_penalty(n, self.Lc[n], self.Lr[n])
        self.pen[n] = new
        if old > 0.0:
            self.n_over -= 1
        if new > 0.0:
            self.n_over += 1

    def _reloc_dE(self, s, m):
        """[SEARCH] Точное ΔE QUBO переноса сервиса s на узел m. Состояние не меняется.

        Вызывающий код уже проверил, что сервис помещается на узел m,
        поэтому штраф ресурсов на m остаётся нулём. Штраф источника
        учитывается только в редком случае перегруженного состояния.
        """
        pos, W = self.pos, self.W
        n = pos[s]
        cnt = self.cnt
        dE = 0.0
        if cnt[m] == 0:
            dE += self.activation_cost[m]
        if cnt[n] == 1:
            dE -= self.activation_cost[n]

        Wm, Wn = W[m], W[n]
        d = 0.0
        for t, v in self.adjacency[s]:
            q = pos[t]
            d += v * (Wm[q] - Wn[q])
        g = self.group_of_service[s]
        if g >= 0:
            zones = self.zone_of_node
            zn, zm = zones[n], zones[m]
            if zn != zm:
                gz = self.group_zone_counts[g]
                dE += self.P_replica * (gz[zm] - gz[zn] + 1)
        dE += d
        if self.n_over:
            # редкий случай: состояние перегружено — сервис уходит с узла n
            dE += (self._node_penalty(n, self.Lc[n] - self.service_cpu[s],
                                      self.Lr[n] - self.service_ram[s]) - self.pen[n])
        return dE

    def _swap_dE(self, a, b):
        """[SEARCH] Точное ΔE QUBO обмена узлами между сервисами a и b. Состояние не меняется.

        Взаимодействие самой пары (a, b) не меняется (обмен симметричен:
        W[n_a][n_b] = W[n_b][n_a], зоны те же), поэтому суммируются только
        связи a и b с неподвижными сервисами. Оба узла остаются включёнными.
        """
        pos, W = self.pos, self.W
        na, nb = pos[a], pos[b]
        Wa, Wb = W[na], W[nb]
        d = 0.0
        for t, v in self.adjacency[a]:
            if t != b:
                q = pos[t]
                d += v * (Wb[q] - Wa[q])
        for t, v in self.adjacency[b]:
            if t != a:
                q = pos[t]
                d += v * (Wa[q] - Wb[q])
        dE = d
        ga, gb = self.group_of_service[a], self.group_of_service[b]
        if ga >= 0 or gb >= 0:
            zones = self.zone_of_node
            za, zb = zones[na], zones[nb]
            if za != zb:
                P = self.P_replica
                if ga >= 0:
                    gz = self.group_zone_counts[ga]
                    dE += P * (gz[zb] - gz[za] + 1 - (gb == ga))
                if gb >= 0:
                    gz = self.group_zone_counts[gb]
                    dE += P * (gz[za] - gz[zb] + 1 - (ga == gb))
        if self.n_over:
            # редкий случай: после обмена оба узла проходят проверку ресурсов
            dE -= self.pen[na] + self.pen[nb]
        return dE

    def _apply_reloc(self, s, m):
        """[SEARCH] Фиксация принятого переноса сервиса s на узел m (без расчёта энергии)."""
        pos, cnt, on = self.pos, self.cnt, self.on
        n = pos[s]
        zy = self.zy
        if cnt[m] == 0:
            zy[m] = 1
        cnt[m] += 1
        cnt[n] -= 1
        if cnt[n] == 0:
            zy[n] = 0
        g = self.group_of_service[s]
        if g >= 0:
            zones = self.zone_of_node
            zn, zm = zones[n], zones[m]
            if zn != zm:
                gz = self.group_zone_counts[g]
                # прирост числа пар считается по счётчикам до обновления
                self.replica_conflict_count[0] += gz[zm] - (gz[zn] - 1)
                gz[zn] -= 1
                gz[zm] += 1
        c, r = self.service_cpu[s], self.service_ram[s]
        Lc, Lr = self.Lc, self.Lr
        Lc[n] -= c
        Lr[n] -= r
        Lc[m] += c
        Lr[m] += r
        on[n].discard(s)
        on[m].add(s)
        pos[s] = m
        if self.n_over:
            self._refresh_pen(n)

    def _apply_swap(self, a, b):
        """[SEARCH] Фиксация принятого обмена узлами между сервисами a и b."""
        na, nb = self.pos[a], self.pos[b]
        self._apply_reloc(a, nb)
        self._apply_reloc(b, na)
        if self.n_over:
            self._refresh_pen(na)
            self._refresh_pen(nb)

    def _raw_back(self, s, n):
        """[SEARCH] Откат переноса: сервис s возвращается с текущего узла на узел n.
        Нужен только составным ходам, отклонённым после частичной фиксации;
        энергию восстанавливать не требуется — она меняется лишь при приёме хода."""
        pos, cnt, on = self.pos, self.cnt, self.on
        m = pos[s]
        zy = self.zy
        cnt[n] += 1
        cnt[m] -= 1
        zy[n] = 1
        if cnt[m] == 0:
            zy[m] = 0
        g = self.group_of_service[s]
        if g >= 0:
            zones = self.zone_of_node
            zn, zm = zones[n], zones[m]
            if zn != zm:
                gz = self.group_zone_counts[g]
                self.replica_conflict_count[0] += gz[zn] - (gz[zm] - 1)
                gz[zn] += 1
                gz[zm] -= 1
        c, r = self.service_cpu[s], self.service_ram[s]
        Lc, Lr = self.Lc, self.Lr
        Lc[m] -= c
        Lr[m] -= r
        Lc[n] += c
        Lr[n] += r
        on[m].discard(s)
        on[n].add(s)
        pos[s] = n
        if self.n_over:
            self._refresh_pen(n)
            self._refresh_pen(m)

    def _accept(self, dE, temperature):
        """[SEARCH] Правило принятия хода"""
        return dE <= 0 or self.rnd.random() < math.exp(-dE / max(temperature, 1e-12))

    def _attempt_reloc(self, s, m, temperature, force=False):
        """[SEARCH] Оценить перенос s -> m и применить его, только если он принят."""
        n = self.pos[s]
        if m == n:
            return False
        cpu, ram = self.service_cpu[s], self.service_ram[s]
        if self.Lc[m] + cpu > self.node_cpu[m] or self.Lr[m] + ram > self.node_ram[m]:
            return False

        dE = self._reloc_dE(s, m)
        if force or self._accept(dE, temperature):
            self._apply_reloc(s, m)
            self.E[0] += dE
            self.report()
            return True
        return False

    def _kick(self, movable, count):
        """[SEARCH] Случайный разогрев от лучшего решения."""
        if not movable:
            return
        for _ in range(int(count)):
            s = movable[int(self.rnd.random() * len(movable))]
            allowed = self.allowed[s]
            m = allowed[int(self.rnd.random() * len(allowed))]
            if m != self.pos[s]:
                self._attempt_reloc(s, m, 1.0, force=True)

    def _flow_move(self, temperature):
        """[SEARCH] Поток-направленный перенос сервиса к узлу его партнёра."""
        if not self.flow_pairs or self.total_volume <= 0:
            return
        x = self.rnd.random() * self.total_volume
        i = bisect_right(self.cum_volume, x)
        if i >= len(self.flow_pairs):
            i = len(self.flow_pairs) - 1
        s, t, _volume = self.flow_pairs[i]
        if self.rnd.random() < 0.5:
            s, t = t, s

        if not self.allowed[s]:
            return
        partner_node = self.pos[t]
        if partner_node in self.allowed_set[s]:
            m = partner_node
        else:
            partner_zone = self.zone_of_node[partner_node]
            same_zone = [n for n in self.allowed[s]
                         if self.zone_of_node[n] == partner_zone]
            choices = same_zone if same_zone else self.allowed[s]
            m = choices[int(self.rnd.random() * len(choices))]

        self._attempt_reloc(s, m, temperature)

    def _best_reloc(self):
        """[SEARCH] Локальный best-move: проверить все узлы одного случайного сервиса."""
        movable = self.movable
        if not movable:
            return
        s = movable[int(self.rnd.random() * len(movable))]
        n = self.pos[s]
        cpu, ram = self.service_cpu[s], self.service_ram[s]
        node_cpu, node_ram, Lc, Lr = self.node_cpu, self.node_ram, self.Lc, self.Lr
        reloc_dE = self._reloc_dE
        best_d, best_m = 0, -1

        # Кандидаты только оцениваются; фиксируется один лучший перенос.
        for m in self.allowed[s]:
            if m == n:
                continue
            if Lc[m] + cpu > node_cpu[m] or Lr[m] + ram > node_ram[m]:
                continue
            dE = reloc_dE(s, m)
            if dE < best_d:
                best_d, best_m = dE, m

        if best_m >= 0:
            self._apply_reloc(s, best_m)
            self.E[0] += best_d
            self.report()

    def _close_node(self, temperature):
        """[SEARCH] Составной ход: выселить все сервисы с одной активной ноды."""
        cnt = self.cnt
        used = [k for k in range(self.N) if cnt[k] > 0]
        if len(used) < 2:
            return
        n = used[int(self.rnd.random() * len(used))]
        services = list(self.on[n])
        self.rnd.shuffle(services)

        # Все кандидаты оцениваются без изменения состояния; выбранный перенос
        # сразу фиксируется — следующие сервисы учитывают уже перенесённые.
        moved, total, ok = [], 0.0, True
        for s in services:
            best_m, best_d = -1, None
            cpu, ram = self.service_cpu[s], self.service_ram[s]
            node_cpu, node_ram, Lc, Lr = self.node_cpu, self.node_ram, self.Lc, self.Lr
            for m in self.allowed[s]:
                if m == n or cnt[m] == 0:
                    continue
                if Lc[m] + cpu > node_cpu[m] or Lr[m] + ram > node_ram[m]:
                    continue
                dE = self._reloc_dE(s, m)
                if best_d is None or dE < best_d:
                    best_d, best_m = dE, m

            if best_m < 0:
                ok = False
                break
            total += best_d
            self._apply_reloc(s, best_m)
            moved.append(s)

        if ok and self._accept(total, temperature):
            self.E[0] += total
            self.report()
        else:
            for s in moved:
                self._raw_back(s, n)

    def _open_node(self, temperature):
        """[SEARCH] Составной ход: открыть пустую ноду и перенести на неё выгодную группу."""
        cnt = self.cnt
        empty = [n for n in range(self.N) if cnt[n] == 0]
        if not empty or not self.S:
            return
        m = empty[int(self.rnd.random() * len(empty))]

        sample = list(range(self.S))
        self.rnd.shuffle(sample)
        sample = [s for s in sample[:40] if m in self.allowed_set[s]]
        if not sample:
            return

        # Якорь выбирается по оценкам без изменения состояния.
        cpu_s, ram_s = self.service_cpu, self.service_ram
        cap_c, cap_r, Lc, Lr = self.node_cpu[m], self.node_ram[m], self.Lc, self.Lr
        cost_m = self.activation_cost[m]
        anchor, anchor_score, anchor_dE = -1, None, 0.0
        for s in sample:
            if Lc[m] + cpu_s[s] > cap_c or Lr[m] + ram_s[s] > cap_r:
                continue
            dE = self._reloc_dE(s, m)
            # Активацию может окупить вся группа переносимых сервисов.
            score = dE - cost_m
            if anchor_score is None or score < anchor_score:
                anchor, anchor_score, anchor_dE = s, score, dE

        if anchor < 0:
            return

        # Якорь переносится первым; остальные добавляются, пока ΔE < 0.
        moved = []
        old = self.pos[anchor]
        self._apply_reloc(anchor, m)
        moved.append((anchor, old))
        total = anchor_dE
        for s in sample:
            if self.pos[s] == m:
                continue
            if Lc[m] + cpu_s[s] > cap_c or Lr[m] + ram_s[s] > cap_r:
                continue
            dE = self._reloc_dE(s, m)
            if dE < 0:
                old = self.pos[s]
                self._apply_reloc(s, m)
                moved.append((s, old))
                total += dE

        if self._accept(total, temperature):
            self.E[0] += total
            self.report()
        else:
            for s, old_node in reversed(moved):
                self._raw_back(s, old_node)

    def _anneal_segment(self, movable, t_end, Ts, Te,
                        kick_count=0, reload=True, cold=False):
        """[SEARCH] Сегмент отжига с рестартом, специализированными ходами и stagnation stop."""
        t_end = min(t_end, SA_END)
        if now() >= t_end:
            return 0
        if reload and self.best["pos"] is not None:
            self.load(self.best["pos"])
        if kick_count > 0:
            self._kick(movable, kick_count)

        if not movable:
            return 0

        p_flow = 0.15 if self.flow_pairs and self.total_volume > 0 else 0.0
        p_swap = p_flow + 0.12
        p_best = p_swap + (0.25 if cold else 0.06)
        p_close = p_best + (0.0 if cold else 0.02)
        p_open = p_close + (0.0 if cold else 0.005)

        t_beg = now()
        span = max(1e-3, t_end - t_beg)
        T = Ts
        it = 0
        best_snapshot = self.best["E"]
        last_improvement = t_beg
        stagnation = 0.5

        # Локальные ссылки на данные ядра: меньше обращений к self в цикле
        rnd = self.rnd.random
        nm = len(movable)
        pos, allowed, allowed_set, on = self.pos, self.allowed, self.allowed_set, self.on
        cpu, ram = self.service_cpu, self.service_ram
        cap_c, cap_r, Lc, Lr = self.node_cpu, self.node_ram, self.Lc, self.Lr
        accept, attempt = self._accept, self._attempt_reloc
        swap_dE, apply_swap = self._swap_dE, self._apply_swap

        while True:
            it += 1
            if not (it & 31):
                t = now()
                if t >= t_end:
                    break
                T = Ts * (Te / Ts) ** ((t - t_beg) / span) if Ts > Te else Te
                if self.best["E"] < best_snapshot:
                    best_snapshot = self.best["E"]
                    last_improvement = t
                elif t - last_improvement > stagnation and t - t_beg > 0.25:
                    break
                self.flush_best()

            r = rnd()
            if r < p_flow:
                self._flow_move(T)
                continue

            if r < p_swap:
                # Обмен узлами: s (на n) <-> t2 (на m). Оценка без изменения состояния.
                s = movable[int(rnd() * nm)]
                n = pos[s]
                cand = allowed[s]
                m = cand[int(rnd() * len(cand))]
                if m == n:
                    continue
                partners = [t for t in on[m] if t != s and n in allowed_set[t]]
                if not partners:
                    continue
                t2 = partners[int(rnd() * len(partners))]
                if (Lc[m] - cpu[t2] + cpu[s] > cap_c[m]
                        or Lr[m] - ram[t2] + ram[s] > cap_r[m]
                        or Lc[n] - cpu[s] + cpu[t2] > cap_c[n]
                        or Lr[n] - ram[s] + ram[t2] > cap_r[n]):
                    continue

                dE = swap_dE(s, t2)
                if accept(dE, T):
                    apply_swap(s, t2)
                    self.E[0] += dE
                    self.report()
                continue

            if r < p_best:
                self._best_reloc()
                continue
            if r < p_close:
                self._close_node(T)
                continue
            if r < p_open:
                self._open_node(T)
                continue

            s = movable[int(rnd() * nm)]
            cand = allowed[s]
            m = cand[int(rnd() * len(cand))]
            attempt(s, m, T)

        return it

    def annealing(self):
        """[SEARCH] Основные фазы отжига"""
        self.load(self.initial_placement)
        self.best["E"] = self.E[0]
        self.best["pos"] = self.initial_placement[:]

        movable = [s for s in range(self.S) if len(self.allowed[s]) > 1]
        if not movable:
            return

        # Температура оценивается по типичным положительным приращениям ΔE.
        deltas = []
        for _ in range(400):
            s = movable[int(self.rnd.random() * len(movable))]
            allowed = self.allowed[s]
            m = allowed[int(self.rnd.random() * len(allowed))]
            if m == self.pos[s]:
                continue
            if (self.Lc[m] + self.service_cpu[s] > self.node_cpu[m]
                    or self.Lr[m] + self.service_ram[s] > self.node_ram[m]):
                continue
            dE = self._reloc_dE(s, m)
            if 0 < dE < self.P_replica * 0.5:
                deltas.append(dE)

        if len(deltas) >= 20:
            T0 = max(1.0, 0.5 * sum(deltas) / len(deltas))
        else:
            T0 = max(10.0, 0.1 * self.Mscale)
        Te = max(0.02, T0 * 0.002)

        # Фаза 1: отжиг непосредственно от multi-start greedy.
        t1 = min(0.95, SA_END - 0.05)
        self._anneal_segment(movable, t1, T0, Te,
                             kick_count=0, reload=False)

        # Фаза 2: короткие рестарты с сильным kick.
        heat = 0.55
        kick_fraction = 0.12
        while now() < min(2.9, SA_END - 0.4):
            it = self._anneal_segment(
                movable, now() + 0.55, T0 * heat, Te,
                kick_count=max(2, int(self.S * kick_fraction)),
                reload=True)
            if it == 0:
                break

        # Фаза 3: более длинные сегменты, постепенно охлаждаемые.
        while now() < SA_END - 0.8:
            it = self._anneal_segment(
                movable, now() + 1.1, T0 * heat, Te,
                kick_count=max(2, int(self.S * kick_fraction)),
                reload=True)
            if it == 0:
                break
            heat = max(0.12, heat * 0.90)
            kick_fraction *= 0.85

        # Финальная холодная локальная доводка от глобально лучшего состояния.
        if now() < SA_END:
            self._anneal_segment(
                movable, SA_END, max(Te, T0 * 0.04),
                min(Te, 0.5), kick_count=0, reload=True, cold=True)

        if self.best["pos"] is not None and not self.best["printed"]:
            self.emit(self.best["pos"])



if __name__ == "__main__":
    CloudSolver(json.load(sys.stdin))
