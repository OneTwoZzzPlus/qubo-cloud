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


# Percentages in original selection order. Zero-weight extensions cost no
# iterations. Add _propose_<name> and set its weight to enable an operator.
MOVE_NAMES = ("flow", "swap", "best", "close", "open", "ejection",
              "three_way", "block", "close_ejection", "random")
MOVE_WEIGHTS = (
    (15, 12, 6, 2, 0.5, 0.96, 4.8, 0.0, 0.0, 58.74),
    (15, 12, 6, 2, 0.5, 1.44, 7.2, 0.96, 0.0, 54.9),
    (15, 12, 6, 2, 0.5, 1.92, 7.2, 1.44, 0.0, 53.94),
    (15, 12, 25, 0, 0, 0.96, 4.8, 1.44, 0.0, 40.8),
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

        # Сохраняем исходную страховку: если быстрый multi-start не нашёл
        # допустимое состояние, продолжаем обычные noisy greedy-попытки.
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

    # New moves only: none of these methods runs on an old-operator iteration.
    def _plan_move(self, plan):
        """Strict final feasibility and exact QUBO delta; return flat proposal.
        Precondition: resource-feasible working state (the SA invariant).
        plan contains distinct services, each with a final destination.
        """
        if not plan or self.n_over:
            return None
        pos, cnt = self.pos, self.cnt
        lc, lr = self.Lc[:], self.Lr[:]
        dc = {}
        gz = {}
        conflicts = self.replica_conflict_count[0]
        zones, groups = self.zone_of_node, self.group_of_service
        for s, m in plan.items():
            n = pos[s]
            if n == m or m not in self.allowed_set[s]:
                return None
            c, r = self.service_cpu[s], self.service_ram[s]
            lc[n] -= c; lc[m] += c
            lr[n] -= r; lr[m] += r
            dc[n] = dc.get(n, 0) - 1
            dc[m] = dc.get(m, 0) + 1
            g = groups[s]
            if g >= 0 and zones[n] != zones[m]:
                a, b = (g, zones[n]), (g, zones[m])
                old = gz.get(a, self.group_zone_counts[g][a[1]])
                new = gz.get(b, self.group_zone_counts[g][b[1]])
                conflicts += new - old + 1
                gz[a] = old - 1; gz[b] = new + 1
        if conflicts:
            return None
        dE = -self.P_replica * self.replica_conflict_count[0]
        for n, d in dc.items():
            if lc[n] > self.node_cpu[n] or lr[n] > self.node_ram[n]:
                return None
            dE += self.activation_cost[n] * ((cnt[n] + d > 0) - (cnt[n] > 0))
        # Every changed flow pair once, including pairs internal to the plan.
        # One-hot assignment/link terms cancel; resource penalties are zero.
        W, adj, get = self.W, self.adjacency, plan.get
        for s, m in plan.items():
            old, new = W[pos[s]], W[m]
            for t, v in adj[s]:
                q = get(t)
                if q is None:
                    q = pos[t]
                elif t < s:
                    continue
                dE += v * (new[q] - old[pos[t]])
        move = [dE]
        for s, m in plan.items():
            move.extend((s, m))
        return move

    def _propose_three_way(self):
        """Two services on A exchange with one on B; at most 3 samples."""
        if self._nm < 3 or self.n_over:
            return None
        rnd, pos, on, cnt = self._rnd, self.pos, self.on, self.cnt
        cpu, ram, lc, lr = self.service_cpu, self.service_ram, self.Lc, self.Lr
        ac, ar, allowed = self.node_cpu, self.node_ram, self.allowed_set
        for _ in range(3):
            s = self.movable[int(rnd() * self._nm)]
            a = pos[s]
            if cnt[a] < 2:
                continue
            choices = [b for b in self.allowed[s] if b != a and cnt[b]]
            if not choices:
                continue
            b = choices[int(rnd() * len(choices))]
            ab = [t for t in on[a] if t != s and b in allowed[t]]
            if not ab:
                continue
            t = ab[int(rnd() * len(ab))]
            c, r = cpu[s] + cpu[t], ram[s] + ram[t]
            # Filter the receiving singleton by BOTH net resource changes.
            lowc, highc = lc[b] + c - ac[b], ac[a] - lc[a] + c
            lowr, highr = lr[b] + r - ar[b], ar[a] - lr[a] + r
            ba = [u for u in on[b] if a in allowed[u]
                  and lowc <= cpu[u] <= highc and lowr <= ram[u] <= highr]
            if not ba:
                continue
            u = ba[int(rnd() * len(ba))]
            move = self._plan_move({s: b, t: b, u: a})
            if move is not None:
                return move
        return None

    def _chain_targets(self, s, state, destinations, limit=3, blocked=False, forbidden_zone=-1):
        """Bounded ranked destinations. Prefer direct fits for ejected services."""
        pos, cnt, lc, lr, gz = state
        n = pos[s]
        c, r = self.service_cpu[s], self.service_ram[s]
        g, zones = self.group_of_service[s], self.zone_of_node
        choices = [m for m in self.allowed[s] if m != n
                   and (destinations is None or m in destinations)
                   and zones[m] != forbidden_zone
                   and c <= self.node_cpu[m] and r <= self.node_ram[m]]
        if len(choices) > 10:
            choices = self.rnd.sample(choices, 10)
        scored = []
        for m in choices:
            over = lc[m] + c > self.node_cpu[m] or lr[m] + r > self.node_ram[m]
            if blocked and not over:
                continue
            conflict = g >= 0 and zones[n] != zones[m] and gz[g][zones[m]] > 0
            # Ranking only: exact energy is computed after the whole chain.
            row = self.W[m]
            cost = 0
            for t, v in self.adjacency[s]:
                cost += v * row[pos[t]]
            if not cnt[m]:
                cost += self.activation_cost[m]
            scored.append((over or conflict, cost, m))
        scored.sort()
        return [m for _, _, m in scored[:limit]]

    def _repair_chain(self, plan, state, s, m, max_moves, budget, deadline,
                      destinations=None, min_extra=0, avoid_swap=False):
        """Apply a root to SCRATCH, repair deficits by bounded DFS.
        Success retains scratch changes; failure restores scratch and plan.
        Previously planned services are immutable. Global state is read-only.
        """
        pos, _, lc, lr, gz = state
        cpu, ram, ac, ar = self.service_cpu, self.service_ram, self.node_cpu, self.node_ram
        groups, zones = self.group_of_service, self.zone_of_node
        virtual = self._virtual_reloc
        initial_len = len(plan)
        root_old = pos[s]
        base_conflicts = self.replica_conflict_count[0]

        def visit(a, b):
            if budget[0] <= 0 or now() >= deadline:
                return False
            budget[0] -= 1
            old = pos[a]
            plan[a] = b
            virtual(state, a, b)
            # A capacity violation can only arise at a planned destination.
            bad = -1
            for k in plan.values():
                if lc[k] > ac[k] or lr[k] > ar[k]:
                    bad = k
                    break
            blockers = None
            if bad >= 0:
                dc, dr = max(0, lc[bad] - ac[bad]), max(0, lr[bad] - ar[bad])
                blockers = [t for t in self.on[bad] if t not in plan and len(self.allowed[t]) > 1]
                # Cover both deficits first; no expensive normalization needed.
                blockers.sort(key=lambda t: ((cpu[t] >= dc) + (ram[t] >= dr),
                              min(cpu[t], dc) * max(1, dr) + min(ram[t], dr) * max(1, dc),
                              len(self.allowed[t])), reverse=True)
            else:
                # With a clean initial state only planned destination zones
                # can conflict; otherwise scan all groups (rare hot-state case).
                if base_conflicts:
                    conflict = next(((g, z) for g, row in enumerate(gz)
                                     for z, k in enumerate(row) if k > 1), None)
                else:
                    conflict = None
                    for t, k in plan.items():
                        g, z = groups[t], zones[k]
                        if g >= 0 and gz[g][z] > 1:
                            conflict = g, z
                            break
                if conflict is not None:
                    g, z = conflict
                    if not base_conflicts:
                        # t above is the incoming replica, its neighbors are
                        # exactly the other group members.
                        members = self.replica_neighbors[t]
                    else:
                        members = range(self.S)
                    blockers = [t for t in members if groups[t] == g and t not in plan
                                and zones[pos[t]] == z and len(self.allowed[t]) > 1]
                    blockers.sort(key=lambda t: len(self.allowed[t]), reverse=True)
            if blockers is None:
                extra = len(plan) - initial_len
                swap = avoid_swap and extra == 2 and any(
                    t != s and self.pos[t] == m and k == root_old for t, k in plan.items())
                if extra >= 1 + min_extra and not swap:
                    return True
            elif len(plan) < max_moves:
                for t in blockers[:2]:
                    for k in self._chain_targets(t, state, destinations,
                                                  forbidden_zone=zones[pos[t]] if bad < 0 else -1):
                        if visit(t, k):
                            return True
                        if budget[0] <= 0:
                            break
                    if budget[0] <= 0:
                        break
            virtual(state, a, old)
            del plan[a]
            return False

        result = visit(s, m)
        visit = None  # break recursive closure cycle; release scratch immediately
        return result

    def _propose_ejection(self):
        """Capacity-blocked root, 2–4 relocations; ordinary swaps excluded."""
        if not self._nm or self.n_over:
            return None
        deadline = min(SA_END, now() + 0.0007)
        rnd = self._rnd
        # A flow-biased root half the time, random otherwise.
        if self.total_volume > 0 and rnd() < 0.5:
            i = min(len(self.flow_pairs) - 1, bisect_right(self.cum_volume, rnd() * self.total_volume))
            s, t, _ = self.flow_pairs[i]
            if rnd() < 0.5:
                s = t
            if len(self.allowed[s]) <= 1:
                return None
        else:
            s = self.movable[int(rnd() * self._nm)]
        targets = self._chain_targets(s, self._view, None, blocked=True)
        if not targets:
            return None
        # Cheap two-hop path A->B->C, with no scratch copy or recursion.
        # A->B->A is an ordinary SWAP and is deliberately excluded.
        # Try only the first ranked blocked root and at most two blockers.
        if self.replica_conflict_count[0] == 0:
            m = targets[0]
            old = self.pos[s]
            lc, lr = self.Lc, self.Lr
            cpu, ram = self.service_cpu, self.service_ram
            ac, ar = self.node_cpu, self.node_ram
            dc, dr = lc[m] + cpu[s] - ac[m], lr[m] + ram[s] - ar[m]
            tried = 0
            for u in self.on[m]:
                if cpu[u] < dc or ram[u] < dr or len(self.allowed[u]) <= 1:
                    continue
                tried += 1
                choices = self.allowed[u]
                if len(choices) > 10:
                    choices = self.rnd.sample(choices, 10)
                for k in choices:
                    if (k != m and k != old and lc[k] + cpu[u] <= ac[k]
                            and lr[k] + ram[u] <= ar[k]):
                        move = self._plan_move({s: m, u: k})
                        if move is not None:
                            return move
                if tried >= 2:
                    break
        state = (self.pos[:], self.cnt[:], self.Lc[:], self.Lr[:],
                 [row[:] for row in self.group_zone_counts])
        # On tiny neighborhoods a long failed chain costs more than trying
        # a different root next time. Keep all four depths available.
        plan, budget = {}, [10 if self.S <= 12 else 20]
        for m in targets:
            if self._repair_chain(plan, state, s, m, 4, budget, deadline,
                                  min_extra=1, avoid_swap=True):
                return self._plan_move(plan)
            if budget[0] <= 0 or now() >= deadline:
                break
        return None

    def _select_block(self):
        """Grow a small flow/node/replica neighborhood incrementally."""
        if self._nm < 4:
            return []
        size = min(self._nm, self.rnd.randrange(4, 7))
        mode = self.rnd.randrange(3)
        block = [self.rnd.choice(self.movable)]
        chosen = set(block)
        scores = {}
        while len(block) < size:
            s = block[-1]
            if mode != 1:
                for t, v in self.adjacency[s]:
                    if t not in chosen and len(self.allowed[t]) > 1:
                        scores[t] = scores.get(t, 0) + abs(v) + 1
            if mode != 0:
                for t in self.on[self.pos[s]]:
                    if t not in chosen and len(self.allowed[t]) > 1:
                        scores[t] = scores.get(t, 0) + 5
            if mode == 2:
                for t in self.replica_neighbors[s]:
                    if t not in chosen and len(self.allowed[t]) > 1:
                        scores[t] = scores.get(t, 0) + 10
            if scores:
                t = max(scores, key=scores.get)
                del scores[t]
            else:
                t = self.rnd.choice([t for t in self.movable if t not in chosen])
            block.append(t); chosen.add(t)
        return block

    def _search_block(self, block, deadline, max_states=112):
        """Incremental objective in bounded DFS; exact plan validation ONCE.
        External flow costs cached per service/destination; internal pairs,
        activation and replica feasibility incorporated as assignments are made.
        """
        if not block or self.n_over:
            return None
        pos, W, zones = self.pos, self.W, self.zone_of_node
        cpu, ram, ac, ar = self.service_cpu, self.service_ram, self.node_cpu, self.node_ram
        activation, groups = self.activation_cost, self.group_of_service
        lc, lr, cnt = self.Lc[:], self.Lr[:], self.cnt[:]
        gz = [row[:] for row in self.group_zone_counts]
        selected = set(block)
        for s in block:
            n = pos[s]; lc[n] -= cpu[s]; lr[n] -= ram[s]; cnt[n] -= 1
            if groups[s] >= 0:
                gz[groups[s]][zones[n]] -= 1
        if self.replica_conflict_count[0] and any(k > 1 for row in gz for k in row):
            return None
        # Rank nodes by external flow and a fractional activation proxy.
        choices = {}
        external = {}
        for s in block:
            if now() >= deadline:
                return None
            old = pos[s]
            cand = [m for m in self.allowed[s] if m != old]
            if len(cand) > 10:
                cand = self.rnd.sample(cand, 10)
            cand.append(old)
            edges = [(pos[t], v) for t, v in self.adjacency[s] if t not in selected]
            ext = {m: sum(v * W[m][q] for q, v in edges) for m in cand}
            external[s] = ext
            cand = [m for m in cand if lc[m] + cpu[s] <= ac[m] and lr[m] + ram[s] <= ar[m]
                    and (groups[s] < 0 or not gz[groups[s]][zones[m]])]
            cand.sort(key=lambda m: ext[m] + (activation[m] / len(block) if not cnt[m] else 0))
            top = cand[:4]
            if old in cand and old not in top:
                top[-1] = old
            if not top:
                return None
            choices[s] = top
        order = sorted(block, key=lambda s: (len(choices[s]), -cpu[s] - ram[s]))
        index = {s: i for i, s in enumerate(order)}
        internal = [[(index[t], v) for t, v in self.adjacency[s]
                     if t in index and index[t] < i] for i, s in enumerate(order)]
        original = [pos[s] for s in order]
        baseline = (sum(external[s][pos[s]] for s in order)
                    + sum(activation[m] for m in set(original) if not cnt[m])
                    + sum(v * W[original[i]][original[j]] for i, edges in enumerate(internal) for j, v in edges)
                    + self.P_replica * self.replica_conflict_count[0])
        # Safe lower bound for nonnegative costs. Negative inputs disable it.
        prune = (self.same >= 0 and self.cross >= 0 and min(activation) >= 0
                 and all(v >= 0 for s in block for _, v in self.adjacency[s]))
        size = len(order)
        suffix = [0] * (size + 1)
        for i in range(size - 1, -1, -1):
            s = order[i]
            suffix[i] = suffix[i+1] + min(external[s][m] for m in choices[s])
        current = [0] * size
        best, best_score, visited = None, baseline, 0

        def dfs(i, score):
            nonlocal best, best_score, visited
            if i == size:
                if score < best_score - 1e-9:
                    best_score, best = score, current[:]
                return
            if prune and score + suffix[i] >= best_score - 1e-9:
                return
            s = order[i]; c, r, g = cpu[s], ram[s], groups[s]
            for m in choices[s]:
                if visited >= max_states or (not (visited & 15) and now() >= deadline):
                    return
                visited += 1
                z = zones[m]
                if lc[m] + c > ac[m] or lr[m] + r > ar[m] or (g >= 0 and gz[g][z]):
                    continue
                value = score + external[s][m] + (activation[m] if not cnt[m] else 0)
                row = W[m]
                for j, v in internal[i]:
                    value += v * row[current[j]]
                if prune and value + suffix[i+1] >= best_score - 1e-9:
                    continue
                lc[m] += c; lr[m] += r; cnt[m] += 1
                if g >= 0: gz[g][z] += 1
                current[i] = m
                dfs(i + 1, value)
                if g >= 0: gz[g][z] -= 1
                lc[m] -= c; lr[m] -= r; cnt[m] -= 1

        dfs(0, 0)
        dfs = None  # do not retain the scratch buffers until cyclic GC
        if best is None:
            return None
        move = self._plan_move({s: m for s, m in zip(order, best) if m != pos[s]})
        return move if move is not None and move[0] < -1e-9 else None

    def _propose_block(self):
        deadline = min(SA_END, now() + 0.001)
        return self._search_block(self._select_block(), deadline)

    def _close_ejection_from(self, n, deadline):
        """Evacuate n to previously active nodes, sharing the bounded repair DFS."""
        if self.n_over or not self.cnt[n] or self.cnt[n] > 12:
            return None
        destinations = {m for m in range(self.N) if m != n and self.cnt[m]}
        if not destinations:
            return None
        # Necessary aggregate capacity and allowed-node checks, before copying.
        if (sum(self.node_cpu[m] - self.Lc[m] for m in destinations) < self.Lc[n]
                or sum(self.node_ram[m] - self.Lr[m] for m in destinations) < self.Lr[n]):
            return None
        roots = list(self.on[n])
        if any(not (self.allowed_set[s] & destinations) for s in roots):
            return None
        roots.sort(key=lambda s: (len(self.allowed_set[s] & destinations),
                                  -self.service_cpu[s] - self.service_ram[s]))
        state = (self.pos[:], self.cnt[:], self.Lc[:], self.Lr[:],
                 [row[:] for row in self.group_zone_counts])
        plan, budget = {}, [60]
        for s in roots:
            if s in plan:
                continue  # replica repair may already have evacuated this root
            if budget[0] <= 0 or now() >= deadline:
                return None
            for m in self._chain_targets(s, state, destinations):
                if self._repair_chain(plan, state, s, m, len(plan) + 4, budget,
                                      deadline, destinations):
                    break
            else:
                return None
        if state[1][n] or len(plan) <= len(roots):
            return None  # ordinary CLOSE already handles evacuation without ejections
        return self._plan_move(plan)

    def _propose_close_ejection(self):
        deadline = min(SA_END, now() + 0.0015)
        # Choose from light active nodes; keep randomness rather than always
        # hammering the same impossible evacuation.
        candidates = [n for n in range(self.N) if 0 < self.cnt[n] <= 12]
        if not candidates:
            return None
        sample = self.rnd.sample(candidates, min(3, len(candidates)))
        n = min(sample, key=lambda m: self.cnt[m] / max(1, self.activation_cost[m]))
        return self._close_ejection_from(n, deadline)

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
