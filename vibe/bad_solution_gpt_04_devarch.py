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


MOVE_NAMES = ("flow", "swap", "best", "close", "open", "ejection",
              "three_way", "block", "close_ejection", "random")
MOVE_WEIGHTS = (
    (15, 12, 6, 2, 0.5, 0, 0, 0, 0, 64.5),  # phase 1
    (15, 12, 6, 2, 0.5, 0, 0, 0, 0, 64.5),  # phase 2
    (15, 12, 6, 2, 0.5, 0, 0, 0, 0, 64.5),  # phase 3
    (15, 12, 25, 0, 0, 0, 0, 0, 0, 48),     # phase 4
)
SOFT_REPLICA, STRICT = 0, 1
METROPOLIS, IMPROVING_ONLY, FORCE = 0, 1, 2
COLLECT_MOVE_STATS = os.environ.get("QUBO_MOVE_STATS") == "1"


class PlanState:
    """Private virtual state for sequential construction, never the live state.

    Only fields needed by the relocation energy kernel are copied. The plan
    contains final assignments; intermediate state is discarded after proposal.
    Starting search state is resource-feasible (as in BASE04).
    """
    __slots__ = ("Lc", "Lr", "cnt", "group_zone_counts", "n_over", "pen", "plan", "pos")

    def __init__(self, solver):
        self.pos = solver.pos[:]
        self.cnt = solver.cnt[:]
        self.Lc, self.Lr = solver.Lc[:], solver.Lr[:]
        self.group_zone_counts = [row[:] for row in solver.group_zone_counts]
        self.n_over, self.pen = solver.n_over, solver.pen[:]
        self.plan = {}

    def relocate(self, solver, s, m):
        n = self.pos[s]
        self.pos[s] = m
        self.plan[s] = m
        self.cnt[n] -= 1
        self.cnt[m] += 1
        c, r = solver.service_cpu[s], solver.service_ram[s]
        self.Lc[n] -= c
        self.Lr[n] -= r
        self.Lc[m] += c
        self.Lr[m] += r
        g = solver.group_of_service[s]
        if g >= 0:
            gz = self.group_zone_counts[g]
            gz[solver.zone_of_node[n]] -= 1
            gz[solver.zone_of_node[m]] += 1
        if self.n_over:
            for k in (n, m):
                old = self.pen[k]
                new = solver._node_penalty(k, self.Lc[k], self.Lr[k])
                self.pen[k] = new
                self.n_over += int(new > 0) - int(old > 0)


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

    def _reloc_dE(self, s, m, state=None):
        """[SEARCH] Точное ΔE QUBO переноса сервиса s на узел m. Состояние не меняется.

        Вызывающий код уже проверил, что сервис помещается на узел m,
        поэтому штраф ресурсов на m остаётся нулём. Штраф источника
        учитывается только в редком случае перегруженного состояния.
        """
        state = self if state is None else state
        pos, W = state.pos, self.W
        n = pos[s]
        cnt = state.cnt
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
                gz = state.group_zone_counts[g]
                dE += self.P_replica * (gz[zm] - gz[zn] + 1)
        dE += d
        if state.n_over:
            # редкий случай: состояние перегружено — сервис уходит с узла n
            dE += (self._node_penalty(n, state.Lc[n] - self.service_cpu[s],
                                      state.Lr[n] - self.service_ram[s]) - state.pen[n])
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

    def _accept(self, dE, temperature):
        """Original BASE04 Metropolis rule."""
        return dE <= 0 or self.rnd.random() < math.exp(-dE / max(temperature, 1e-12))

    def _evaluate_reloc(self, s, m, replica_mode=SOFT_REPLICA):
        """Fast path for one relocation; same contract as evaluate_plan."""
        n = self.pos[s]
        if m == n or m not in self.allowed_set[s]:
            return None
        if (self.Lc[m] + self.service_cpu[s] > self.node_cpu[m]
                or self.Lr[m] + self.service_ram[s] > self.node_ram[m]):
            return None
        if replica_mode != SOFT_REPLICA or self.n_over:
            return self._evaluate_compound({s: m}, replica_mode)
        return (((s, m),), self._reloc_dE(s, m), None)

    def _evaluate_swap(self, a, b, replica_mode=SOFT_REPLICA):
        """Fast path for a true pair exchange."""
        n, m = self.pos[a], self.pos[b]
        if n == m or m not in self.allowed_set[a] or n not in self.allowed_set[b]:
            return None
        cpu, ram = self.service_cpu, self.service_ram
        if (self.Lc[m] - cpu[b] + cpu[a] > self.node_cpu[m]
                or self.Lr[m] - ram[b] + ram[a] > self.node_ram[m]
                or self.Lc[n] - cpu[a] + cpu[b] > self.node_cpu[n]
                or self.Lr[n] - ram[a] + ram[b] > self.node_ram[n]):
            return None
        if replica_mode != SOFT_REPLICA or self.n_over:
            return self._evaluate_compound({a: m, b: n}, replica_mode)
        return (((a, m), (b, n)), self._swap_dE(a, b), None)

    def evaluate_plan(self, plan, replica_mode=SOFT_REPLICA):
        """Public evaluator for arbitrary simultaneous one-hot moves.

        SOFT_REPLICA permits replica conflicts with exact QUBO penalties;
        STRICT requires zero final conflicts. Both require allowed nodes and
        globally feasible final CPU/RAM. Invalid or empty plans return None.
        No writes to search state. Fast paths are also used directly by the
        built-in operators to avoid allocating a plan before validation.
        """
        if replica_mode not in (SOFT_REPLICA, STRICT):
            raise ValueError("unknown replica mode")
        if not isinstance(plan, dict):
            raise TypeError("plan must be a dict")
        moves = {}
        for s, m in plan.items():
            if (type(s) is not int or type(m) is not int or not 0 <= s < self.S
                    or m not in self.allowed_set[s]):
                return None
            if m != self.pos[s]:
                moves[s] = m
        if not moves:
            return None
        if len(moves) == 1:
            s, m = next(iter(moves.items()))
            return self._evaluate_reloc(s, m, replica_mode)
        if len(moves) == 2:
            a, b = moves
            if moves[a] == self.pos[b] and moves[b] == self.pos[a]:
                return self._evaluate_swap(a, b, replica_mode)
        return self._evaluate_compound(moves, replica_mode)

    def _evaluate_compound(self, plan, replica_mode):
        """Exact sparse delta of the original QUBO for final assignments.

        Preconditions: nonempty owned plan, allowed assignments, no no-ops.
        One-hot assignment and canonical activation-link terms cancel. Pair
        terms (including replicas) come from rows; each changed pair once.
        """
        nodes, groups = {}, {}
        for s, m in plan.items():
            n = self.pos[s]
            c, r = self.service_cpu[s], self.service_ram[s]
            g = self.group_of_service[s]
            for k, sign in ((n, -1), (m, 1)):
                a = nodes.setdefault(k, [0, 0, 0])
                a[0] += sign * c
                a[1] += sign * r
                a[2] += sign
                if g >= 0:
                    key = (g, self.zone_of_node[k])
                    groups[key] = groups.get(key, 0) + sign
        conflicts = self.replica_conflict_count[0]
        for (g, z), d in groups.items():
            old = self.group_zone_counts[g][z]
            new = old + d
            conflicts += new * (new - 1) // 2 - old * (old - 1) // 2
        if replica_mode == STRICT and conflicts:
            return None
        dE, repaired_over = 0.0, 0
        for n, (dc, dr, dn) in nodes.items():
            if self.Lc[n] + dc > self.node_cpu[n] or self.Lr[n] + dr > self.node_ram[n]:
                return None
            repaired_over += self.pen[n] > 0
            dE -= self.pen[n]
            dE += self.lin[self.yv[n]] * (int(self.cnt[n] + dn > 0) - self.zy[n])
        if repaired_over != self.n_over:
            return None
        for s, m in plan.items():
            old = self.rows[self.xv[s][self.pos[s]]]
            new = self.rows[self.xv[s][m]]
            for t in self.rel[s]:
                if t in plan and t < s:
                    continue
                j0 = self.xv[t][self.pos[t]]
                j1 = self.xv[t][plan.get(t, self.pos[t])]
                dE += new.get(j1, 0) - old.get(j0, 0)
        return tuple(plan.items()), dE, (nodes, groups, conflicts)

    def _commit_plan(self, candidate):
        """Only mutation path for accepted moves; no search or acceptance here.

        Atomic at the search boundary: no observers or report until all caches
        and E are updated. Fast paths use the original low-level cache updates.
        """
        plan, dE, changes = candidate
        if changes is None:
            if len(plan) == 1:
                s, m = plan[0]
                self._apply_reloc(s, m)
            else:
                self._apply_swap(plan[0][0], plan[1][0])
        else:
            nodes, groups, conflicts = changes
            # Preserve plan insertion order, including set update order.
            for s, m in plan:
                n = self.pos[s]
                self.on[n].remove(s)
                self.on[m].add(s)
                self.pos[s] = m
            for n, (dc, dr, dn) in nodes.items():
                self.Lc[n] += dc
                self.Lr[n] += dr
                self.cnt[n] += dn
                self.zy[n] = int(self.cnt[n] > 0)
                self._refresh_pen(n)
            for (g, z), d in groups.items():
                self.group_zone_counts[g][z] += d
            self.replica_conflict_count[0] = conflicts
        self.E[0] += dE
        self.report()

    def _execute_move(self, candidate, temperature, acceptance=METROPOLIS):
        """Single acceptance/commit gateway, including forced kicks."""
        if candidate is None:
            return False
        dE = candidate[1]
        if acceptance == METROPOLIS:
            if not self._accept(dE, temperature):
                return False
        elif acceptance == IMPROVING_ONLY:
            if not dE < 0:
                return False
        elif acceptance != FORCE:
            raise ValueError("unknown acceptance mode")
        self._commit_plan(candidate)
        return True

    def _kick(self, movable, count):
        """[SEARCH] Случайный разогрев от лучшего решения."""
        if not movable:
            return
        for _ in range(int(count)):
            s = movable[int(self.rnd.random() * len(movable))]
            allowed = self.allowed[s]
            m = allowed[int(self.rnd.random() * len(allowed))]
            if m != self.pos[s]:
                self._execute_move(self._evaluate_reloc(s, m), 1.0, FORCE)

    def _propose_flow(self, deadline):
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

        return self._evaluate_reloc(s, m)

    def _propose_best(self, deadline):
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
            return self._evaluate_reloc(s, best_m)

    def _propose_close(self, deadline):
        """[SEARCH] Составной ход: выселить все сервисы с одной активной ноды."""
        cnt = self.cnt
        used = [k for k in range(self.N) if cnt[k] > 0]
        if len(used) < 2:
            return
        n = used[int(self.rnd.random() * len(used))]
        services = list(self.on[n])
        self.rnd.shuffle(services)

        # Same greedy order, but changes are applied only to a virtual state.
        virtual = PlanState(self)
        cnt = virtual.cnt
        for s in services:
            best_m, best_d = -1, None
            cpu, ram = self.service_cpu[s], self.service_ram[s]
            node_cpu, node_ram, Lc, Lr = self.node_cpu, self.node_ram, virtual.Lc, virtual.Lr
            for m in self.allowed[s]:
                if m == n or cnt[m] == 0:
                    continue
                if Lc[m] + cpu > node_cpu[m] or Lr[m] + ram > node_ram[m]:
                    continue
                dE = self._reloc_dE(s, m, virtual)
                if best_d is None or dE < best_d:
                    best_d, best_m = dE, m

            if best_m < 0:
                return None
            virtual.relocate(self, s, best_m)
        return self.evaluate_plan(virtual.plan)

    def _propose_open(self, deadline):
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
        anchor, anchor_score = -1, None
        for s in sample:
            if Lc[m] + cpu_s[s] > cap_c or Lr[m] + ram_s[s] > cap_r:
                continue
            dE = self._reloc_dE(s, m)
            # Активацию может окупить вся группа переносимых сервисов.
            score = dE - cost_m
            if anchor_score is None or score < anchor_score:
                anchor, anchor_score = s, score

        if anchor < 0:
            return

        # Якорь переносится первым; остальные добавляются, пока ΔE < 0.
        virtual = PlanState(self)
        virtual.relocate(self, anchor, m)
        Lc, Lr = virtual.Lc, virtual.Lr
        for s in sample:
            if virtual.pos[s] == m:
                continue
            if Lc[m] + cpu_s[s] > cap_c or Lr[m] + ram_s[s] > cap_r:
                continue
            dE = self._reloc_dE(s, m, virtual)
            if dE < 0:
                virtual.relocate(self, s, m)
        return self.evaluate_plan(virtual.plan)

    def _propose_random(self, deadline):
        movable, rnd = self.movable, self.rnd.random
        if not movable:
            return None
        s = movable[int(rnd() * len(movable))]
        cand = self.allowed[s]
        m = cand[int(rnd() * len(cand))]
        return self._evaluate_reloc(s, m)

    def _propose_swap(self, deadline):
        movable, rnd = self.movable, self.rnd.random
        if not movable:
            return None
        s = movable[int(rnd() * len(movable))]
        n = self.pos[s]
        cand = self.allowed[s]
        m = cand[int(rnd() * len(cand))]
        if m == n:
            return None
        partners = [t for t in self.on[m] if t != s and n in self.allowed_set[t]]
        if not partners:
            return None
        t = partners[int(rnd() * len(partners))]
        return self._evaluate_swap(s, t)

    def _move_registry(self):
        """Register proposal generators and their fixed acceptance policy.

        Replica policy belongs to each generator's evaluator calls. Future
        operators call evaluate_plan(..., STRICT). No placeholder is callable.
        """
        return {
            "flow": (self._propose_flow, METROPOLIS),
            "swap": (self._propose_swap, METROPOLIS),
            "best": (self._propose_best, IMPROVING_ONLY),
            "close": (self._propose_close, METROPOLIS),
            "open": (self._propose_open, METROPOLIS),
            "random": (self._propose_random, METROPOLIS),
        }

    def _compile_move_schedule(self, weights=None):
        if weights is None:
            weights = MOVE_WEIGHTS
        registry = self._move_registry()
        if len(weights) != 4:
            raise ValueError("four phase weight rows required")
        schedules = []
        has_flow = bool(self.flow_pairs and self.total_volume > 0)
        for row in weights:
            if (len(row) != len(MOVE_NAMES) or any(not math.isfinite(w) or w < 0 for w in row)
                    or not math.isclose(sum(row), 100.0, rel_tol=0, abs_tol=1e-9)):
                raise ValueError("phase weights must be nonnegative and total 100")
            limits, moves = [], []
            total = 0.0
            for name, weight in zip(MOVE_NAMES, row):
                if weight and name not in registry:
                    raise ValueError("operator not implemented: " + name)
                if name == "flow" and not has_flow:
                    continue
                if name == "random" and not has_flow:
                    weight += row[0]
                if not weight:
                    continue
                total += weight / 100.0
                limits.append(total)
                moves.append((name, *registry[name]))
            limits[-1] = 1.0
            schedules.append((tuple(limits), tuple(moves)))
        return tuple(schedules)

    def _profile_move(self, phase, name, propose, acceptance, deadline, temperature):
        """Optional profiling; not executed on the normal competition path."""
        stat = self.move_stats.setdefault((phase, name), {
            "calls": 0, "proposed": 0, "accepted": 0, "improving": 0, "new_best": 0,
            "total_time": 0.0, "max_time": 0.0, "delta_sum": 0.0})
        start = time.perf_counter()
        before = self.best["E"]
        candidate = propose(deadline)
        accepted = self._execute_move(candidate, temperature, acceptance)
        elapsed = time.perf_counter() - start
        stat["calls"] += 1
        stat["proposed"] += candidate is not None
        stat["accepted"] += accepted
        if accepted:
            stat["improving"] += candidate[1] < 0
            stat["new_best"] += self.best["E"] < before
            stat["delta_sum"] += candidate[1]
        stat["total_time"] += elapsed
        stat["max_time"] = max(stat["max_time"], elapsed)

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

        t_beg = now()
        span = max(1e-3, t_end - t_beg)
        T = Ts
        it = 0
        best_snapshot = self.best["E"]
        last_improvement = t_beg
        stagnation = 0.5

        rnd = self.rnd.random
        execute = self._execute_move
        profile = self._profile_move if COLLECT_MOVE_STATS else None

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
            name, propose, acceptance = moves[bisect_right(limits, r)]
            if profile is None:
                candidate = propose(t_end)
                if candidate is not None:
                    execute(candidate, T, acceptance)
            else:
                profile(phase, name, propose, acceptance, t_end, T)

        return it

    def annealing(self):
        """[SEARCH] Основные фазы отжига"""
        self.move_schedule = self._compile_move_schedule()
        self.move_stats = {}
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
        if COLLECT_MOVE_STATS:
            for stat in self.move_stats.values():
                stat["mean_time"] = stat["total_time"] / stat["calls"]
            print(json.dumps({f"phase_{p + 1}:{name}": stat
                              for (p, name), stat in self.move_stats.items()}), file=sys.stderr)


if __name__ == "__main__":
    CloudSolver(json.load(sys.stdin))
