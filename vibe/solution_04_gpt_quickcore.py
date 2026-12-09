#!/usr/bin/env python3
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


# Zero-weight extensions cost no iterations. 
# Add _propose_<name> and set its weight to enable an operator.
MOVE_NAMES = ("flow", "swap", "best", "close", "open", "ejection",
              "three_way", "block", "close_ejection", "random")
MOVE_WEIGHTS = (
    (15, 12, 6, 2, 0.5, 0, 0, 0, 0, 64.5),
    (15, 12, 6, 2, 0.5, 0, 0, 0, 0, 64.5),
    (15, 12, 6, 2, 0.5, 0, 0, 0, 0, 64.5),
    (15, 12, 25, 0, 0, 0, 0, 0, 0, 48),
)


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
        """Отдаем решение судье"""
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
        """[GREEDY] Multi-start: несколько порядков сервисов и адаптивный шум."""
        best_pos, best_cost = None, None
        deadline = min(now() + 0.35, 0.6)
        noise = 0.0
        variant = 0
        n_feasible = 0

        while now() < deadline:
            candidate = self.construct_greedy(noise, variant=variant)
            if candidate is not None:
                n_feasible += 1
                cost = self.placement_cost(candidate)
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

        # Если быстрый multi-start не нашёл допустимое состояние, 
        # продолжаем обычные noisy greedy-попытки.
        attempt = 0
        while best_pos is None and now() < SA_END:
            candidate = self.construct_greedy(
                min(1.0, 0.1 * attempt), variant=attempt & 1
            )
            if candidate is not None:
                best_pos = candidate
                best_cost = self.placement_cost(candidate)
                break
            attempt += 1

        if best_pos is None:
            self.emit([self.allowed[s][0] if self.allowed[s] else 0
                       for s in range(self.S)])
            raise ValueError("не найдено допустимое размещение")

        self.initial_placement = best_pos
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
        
        # CPU / RAM: рабочие загрузки, изменяются только при commit/load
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
        self._view = (self.pos, self.cnt, self.Lc, self.Lr, self.group_zone_counts)
        # Immutable selection metadata (no dynamic state to synchronize).
        self._choices = [(a, len(a), c, r) for a, c, r in
                         zip(self.allowed, self.service_cpu, self.service_ram)]
        self._nm = len(self.movable)
        self._rnd = self.rnd.random
        # Integer accumulation is faster and exactly equivalent to the old
        # floating accumulation when all intermediate sums fit in 53 bits.
        integer_flows = (type(self.same) is int and type(self.cross) is int
                         and all(type(v) is int for v in self.volume.values()))
        self._flow_zero = (0 if integer_flows and
                           2 * self.total_volume * (abs(self.same) + abs(self.cross)) <= 2**53
                           else 0.0)
        # Bounded lookup cache: same W[m][q] - W[n][q], computed once.
        self.Wdiff = ([[tuple(b - a for a, b in zip(wn, wm)) for wm in self.W]
                       for wn in self.W] if self.N <= 32 else None)
    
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

    def _reloc_dE(self, s, m, virtual=None):
        """[SEARCH] Точное ΔE QUBO переноса сервиса s на узел m. Состояние не меняется.

        Вызывающий код уже проверил, что сервис помещается на узел m,
        поэтому штраф ресурсов на m остаётся нулём. Штраф источника
        учитывается только в редком случае перегруженного состояния.
        """
        pos, cnt, _, _, groups = self._view if virtual is None else virtual
        n = pos[s]
        dE = 0.0
        if cnt[m] == 0:
            dE += self.activation_cost[m]
        if cnt[n] == 1:
            dE -= self.activation_cost[n]

        d = self._flow_zero
        wd = self.Wdiff
        if wd is not None:
            row = wd[n][m]
            for t, v in self.adjacency[s]:
                d += v * row[pos[t]]
        else:
            Wm, Wn = self.W[m], self.W[n]
            for t, v in self.adjacency[s]:
                q = pos[t]
                d += v * (Wm[q] - Wn[q])
        g = self.group_of_service[s]
        if g >= 0:
            zones = self.zone_of_node
            zn, zm = zones[n], zones[m]
            if zn != zm:
                gz = groups[g]
                dE += self.P_replica * (gz[zm] - gz[zn] + 1)
        dE += d
        if self.n_over:
            # Search starts resource-feasible; keep the exact diagnostic path
            # for a relocation from a manually loaded overloaded state.
            lc, lr = self.Lc, self.Lr
            if virtual is not None:
                _, _, lc, lr, _ = virtual
            dE += (self._node_penalty(n, lc[n] - self.service_cpu[s],
                                      lr[n] - self.service_ram[s])
                   - self._node_penalty(n, lc[n], lr[n])
                   - self._node_penalty(m, lc[m], lr[m]))
        return dE

    def _swap_dE(self, a, b):
        """[SEARCH] Точное ΔE QUBO обмена узлами между сервисами a и b. Состояние не меняется.

        Взаимодействие самой пары (a, b) не меняется (обмен симметричен:
        W[n_a][n_b] = W[n_b][n_a], зоны те же), поэтому суммируются только
        связи a и b с неподвижными сервисами. Оба узла остаются включёнными.
        """
        pos = self.pos
        na, nb = pos[a], pos[b]
        d = self._flow_zero
        wd = self.Wdiff
        if wd is not None:
            ab, ba = wd[na][nb], wd[nb][na]
            for t, v in self.adjacency[a]:
                if t != b:
                    d += v * ab[pos[t]]
            for t, v in self.adjacency[b]:
                if t != a:
                    d += v * ba[pos[t]]
        else:
            Wa, Wb = self.W[na], self.W[nb]
            for t, v in self.adjacency[a]:
                if t != b:
                    q = pos[t]
                    d += v * (Wb[q] - Wa[q])
            for t, v in self.adjacency[b]:
                if t != a:
                    q = pos[t]
                    d += v * (Wa[q] - Wb[q])
        dE = float(d)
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

    def _commit(self, move):
        """Flat proposal (dE, s, m, ...). Validated final plan, unique services.
        Only accepted moves enter here; no intermediate report. All search
        proposals start/end resource-feasible. Cyclic moves may temporarily
        exceed capacities during the private commit, but not at its boundary.
        """
        apply = self._apply_reloc
        apply(move[1], move[2])
        if len(move) > 3:
            for i in range(3, len(move), 2):
                apply(move[i], move[i + 1])
        self.E[0] += move[0]
        self.report()

    def _virtual_reloc(self, state, s, m):
        """Update only the five scratch structures used by CLOSE/OPEN.
        No working sets, y bits, energy, best or resource caches are touched.
        """
        pos, cnt, lc, lr, groups = state
        n = pos[s]
        pos[s] = m
        cnt[n] -= 1
        cnt[m] += 1
        c, r = self.service_cpu[s], self.service_ram[s]
        lc[n] -= c
        lc[m] += c
        lr[n] -= r
        lr[m] += r
        g = self.group_of_service[s]
        if g >= 0:
            zn, zm = self.zone_of_node[n], self.zone_of_node[m]
            if zn != zm:
                gz = groups[g]
                gz[zn] -= 1
                gz[zm] += 1

    def _accept(self, dE, temperature):
        """[SEARCH] Правило принятия хода"""
        return dE <= 0 or self.rnd.random() < math.exp(-dE / max(temperature, 1e-12))

    def _propose_random(self):
        """Random single relocation; called only when movable is nonempty."""
        rnd = self._rnd
        s = self.movable[int(rnd() * self._nm)]
        allowed, count, cpu, ram = self._choices[s]
        m = allowed[int(rnd() * count)]
        if (m == self.pos[s]
                or self.Lc[m] + cpu > self.node_cpu[m]
                or self.Lr[m] + ram > self.node_ram[m]):
            return None
        return self._reloc_dE(s, m), s, m

    def _kick(self, movable, count):
        """Original forced random relocation; uses the same commit."""
        if not movable:
            return
        for _ in range(int(count)):
            move = self._propose_random()
            if move is not None:
                self._commit(move)

    def _propose_flow(self):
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

        if (m == self.pos[s]
                or self.Lc[m] + self.service_cpu[s] > self.node_cpu[m]
                or self.Lr[m] + self.service_ram[s] > self.node_ram[m]):
            return None
        return self._reloc_dE(s, m), s, m

    def _propose_best(self):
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
            return best_d, s, best_m

    def _propose_close(self):
        """Same greedy evacuation order; accumulate exact sequential ΔE."""
        cnt = self.cnt
        used = [k for k in range(self.N) if cnt[k] > 0]
        if len(used) < 2:
            return
        n = used[int(self.rnd.random() * len(used))]
        services = list(self.on[n])
        self.rnd.shuffle(services)
        state = (self.pos[:], cnt[:], self.Lc[:], self.Lr[:],
                 [row[:] for row in self.group_zone_counts])
        _, cnt, Lc, Lr, _ = state
        node_cpu, node_ram = self.node_cpu, self.node_ram
        reloc_dE, virtual_reloc = self._reloc_dE, self._virtual_reloc
        move = [0.0]
        total = 0.0
        for s in services:
            best_m, best_d = -1, None
            cpu, ram = self.service_cpu[s], self.service_ram[s]
            for m in self.allowed[s]:
                if m == n or cnt[m] == 0:
                    continue
                if Lc[m] + cpu > node_cpu[m] or Lr[m] + ram > node_ram[m]:
                    continue
                dE = reloc_dE(s, m, state)
                if best_d is None or dE < best_d:
                    best_d, best_m = dE, m
            if best_m < 0:
                return None
            total += best_d
            virtual_reloc(state, s, best_m)
            move.extend((s, best_m))
        move[0] = total
        return move

    def _propose_open(self):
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

        # Only the compound proposal uses scratch arrays.
        state = (self.pos[:], cnt[:], Lc[:], Lr[:],
                 [row[:] for row in self.group_zone_counts])
        pos, _, Lc, Lr, _ = state
        virtual_reloc, reloc_dE = self._virtual_reloc, self._reloc_dE
        virtual_reloc(state, anchor, m)
        move = [anchor_dE, anchor, m]
        total = anchor_dE
        for s in sample:
            if pos[s] == m:
                continue
            if Lc[m] + cpu_s[s] > cap_c or Lr[m] + ram_s[s] > cap_r:
                continue
            dE = reloc_dE(s, m, state)
            if dE < 0:
                virtual_reloc(state, s, m)
                move.extend((s, m))
                total += dE
        move[0] = total
        return move

    def _propose_swap(self):
        rnd = self._rnd
        s = self.movable[int(rnd() * self._nm)]
        n = self.pos[s]
        cand, count, _, _ = self._choices[s]
        m = cand[int(rnd() * count)]
        if m == n:
            return
        allowed_set = self.allowed_set
        partners = [t for t in self.on[m] if t != s and n in allowed_set[t]]
        if not partners:
            return
        t = partners[int(rnd() * len(partners))]
        cpu, ram = self.service_cpu, self.service_ram
        Lc, Lr, cap_c, cap_r = self.Lc, self.Lr, self.node_cpu, self.node_ram
        if (Lc[m] - cpu[t] + cpu[s] > cap_c[m]
                or Lr[m] - ram[t] + ram[s] > cap_r[m]
                or Lc[n] - cpu[s] + cpu[t] > cap_c[n]
                or Lr[n] - ram[s] + ram[t] > cap_r[n]):
            return
        return self._swap_dE(s, t), s, m, t, n

    def _compile_schedule(self):
        """Four CDFs; disabled operators are never looked up or called."""
        if len(MOVE_WEIGHTS) != 4:
            raise ValueError("four phase weight rows required")
        schedules = []
        for weights in MOVE_WEIGHTS:
            if (len(weights) != len(MOVE_NAMES)
                    or any(not math.isfinite(w) or w < 0 for w in weights)
                    or not math.isclose(sum(weights), 100, rel_tol=0, abs_tol=1e-9)):
                raise ValueError("invalid phase weights")
            limits, moves, total = [], [], 0.0
            for name, weight in zip(MOVE_NAMES, weights):
                if not weight:
                    continue
                method = getattr(self, "_propose_" + name, None)
                if method is None:
                    raise ValueError("unimplemented operator: " + name)
                if name == "flow" and not (self.flow_pairs and self.total_volume > 0):
                    continue  # transferred to RANDOM below
                if name == "random":
                    continue  # random occupies the tail, including missing FLOW
                total += weight / 100
                limits.append(total)
                moves.append(method)
            # A zero RANDOM weight must not gain a floating-point tail.
            if limits and weights[-1] == 0 and (self.flow_pairs and self.total_volume > 0 or weights[0] == 0):
                limits[-1] = 1.0
            schedules.append((limits, moves))
        return schedules

    def _anneal_segment(self, movable, t_end, Ts, Te,
                        kick_count=0, reload=True, phase=0):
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

        limits, moves = self.move_schedule[phase]
        random_cut = limits[-1] if limits else 0.0
        t_beg = now()
        span = max(1e-3, t_end - t_beg)
        T = Ts
        it = 0
        best_snapshot = self.best["E"]
        last_improvement = t_beg
        stagnation = 0.5

        rnd, exp = self.rnd.random, math.exp
        propose_random, commit = self._propose_random, self._commit
        denominator = max(T, 1e-12)

        while True:
            it += 1
            if not (it & 31):
                t = now()
                if t >= t_end:
                    break
                T = Ts * (Te / Ts) ** ((t - t_beg) / span) if Ts > Te else Te
                denominator = max(T, 1e-12)
                if self.best["E"] < best_snapshot:
                    best_snapshot = self.best["E"]
                    last_improvement = t
                elif t - last_improvement > stagnation and t - t_beg > 0.25:
                    break
                self.flush_best()

            r = rnd()
            move = (propose_random() if r >= random_cut
                    else moves[bisect_right(limits, r)]())
            if move is not None:
                dE = move[0]
                if dE <= 0 or rnd() < exp(-dE / denominator):
                    commit(move)

        return it

    def annealing(self):
        """[SEARCH] Основные фазы отжига"""
        self.load(self.initial_placement)
        self.best["E"] = self.E[0]
        self.best["pos"] = self.initial_placement[:]

        movable = [s for s in range(self.S) if len(self.allowed[s]) > 1]
        if not movable:
            return

        self.move_schedule = self._compile_schedule()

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
                             kick_count=0, reload=False, phase=0)

        # Фаза 2: короткие рестарты с сильным kick.
        heat = 0.55
        kick_fraction = 0.12
        while now() < min(2.9, SA_END - 0.4):
            it = self._anneal_segment(
                movable, now() + 0.55, T0 * heat, Te,
                kick_count=max(2, int(self.S * kick_fraction)),
                reload=True, phase=1)
            if it == 0:
                break

        # Фаза 3: более длинные сегменты, постепенно охлаждаемые.
        while now() < SA_END - 0.8:
            it = self._anneal_segment(
                movable, now() + 1.1, T0 * heat, Te,
                kick_count=max(2, int(self.S * kick_fraction)),
                reload=True, phase=2)
            if it == 0:
                break
            heat = max(0.12, heat * 0.90)
            kick_fraction *= 0.85

        # Финальная холодная локальная доводка от глобально лучшего состояния.
        if now() < SA_END:
            self._anneal_segment(
                movable, SA_END, max(Te, T0 * 0.04),
                min(Te, 0.5), kick_count=0, reload=True, phase=3)

        if self.best["pos"] is not None and not self.best["printed"]:
            self.emit(self.best["pos"])



if __name__ == "__main__":
    CloudSolver(json.load(sys.stdin))
