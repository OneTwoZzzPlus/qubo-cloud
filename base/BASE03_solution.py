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
        
        # CPU / RAM (представление slack доступных ресурсов числом)
        self.Lc, self.Lr = [0] * self.N, [0] * self.N     # зафиксированная загрузка
        self.Wc, self.Wr = [0] * self.N, [0] * self.N     # рабочая загрузка
        self.suc, self.sur = [0] * self.N, [0] * self.N   # значения слэка
        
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
    
    def group_energy(self, L, su, cap):
        """[MODEL] Энергия ограничения E_CPU / E_RAM для одного ресурса одного узла
        P_res*(sum w x + sum 2^k u - CAP)^2"""
        d = L + su - cap
        return self.P_resources * d * d
    
    def load(self, p):
        """[MODEL] Загрузка состояния поиска из размещения p"""
        
        for n in range(self.N):
            self.cnt[n] = 0
            self.zy[n] = 0
            self.on[n].clear()
            self.Wc[n] = self.Wr[n] = 0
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
            self.Wc[n] += self.service_cpu[s]
            self.Wr[n] += self.service_ram[s]
            if self.group_of_service[s] >= 0:
                self.group_zone_counts[self.group_of_service[s]][self.zone_of_node[n]] += 1
                
        # Фиксируем загрузки CPU / RAM и рассчитываем слэк (доступных ресурсов)
        for n in range(self.N):
            self.Lc[n], self.Lr[n] = self.Wc[n], self.Wr[n]
            self.suc[n] = max(0, self.node_cpu[n] - self.Lc[n])
            self.sur[n] = max(0, self.node_ram[n] - self.Lr[n])
            
        # Подсчитываем конфликты реплик
        vi = 0
        for g in range(self.G):
            for z in range(self.Z):
                k = self.group_zone_counts[g][z]
                vi += k * (k - 1) // 2
        self.replica_conflict_count[0] = vi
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
            e += self.group_energy(self.Lc[n], self.suc[n], self.node_cpu[n])
            e += self.group_energy(self.Lr[n], self.sur[n], self.node_ram[n])
        return e

    def _field_value(self, s, node):
        """[SEARCH] Точное поле QUBO для x[s,node] в one-hot состоянии.

        Взаимодействия QUBO здесь раскрыты по исходной модели:
        потоковые пары volume[s,t] * W[node,pos[t]],
        штраф реплик P_replica за совпадение зон и связь x-y.
        Это эквивалентно строке QUBO, но без словарных поисков коэффициентов.
        """
        i = self.xv[s][node]
        total = self.lin[i] + 2 * self.P_assign
        for t, volume in self.adjacency[s]:
            total += volume * self.W[node][self.pos[t]]
        zone = self.zone_of_node[node]
        for t in self.replica_neighbors[s]:
            if self.zone_of_node[self.pos[t]] == zone:
                total += self.P_replica
        if self.zy[node]:
            total -= self.P_link[node]
        return total

    def _flips(self, s, m):
        """[SEARCH] Перенос сервиса pos[s] -> m; возвращает точное ΔE QUBO без ресурсов."""
        n = self.pos[s]
        dE = 0
        if self.cnt[m] == 0:
            dE += self.lin[self.yv[m]]
            self.zy[m] = 1

        # Оба поля вычисляются до смены pos[s]. Каждое включает парный штраф
        # 2*P_assign между старым и новым x-битом этого сервиса.
        dE += self._field_value(s, m) - self._field_value(s, n)

        self.cnt[m] += 1
        self.cnt[n] -= 1
        if self.cnt[n] == 0:
            dE -= self.lin[self.yv[n]]
            self.zy[n] = 0

        g = self.group_of_service[s]
        if g >= 0:
            zn, zm = self.zone_of_node[n], self.zone_of_node[m]
            if zn != zm:
                self.replica_conflict_count[0] += self.group_zone_counts[g][zm] - (self.group_zone_counts[g][zn] - 1)
                self.group_zone_counts[g][zn] -= 1
                self.group_zone_counts[g][zm] += 1
        self.Wc[n] -= self.service_cpu[s]
        self.Wr[n] -= self.service_ram[s]
        self.Wc[m] += self.service_cpu[s]
        self.Wr[m] += self.service_ram[s]
        self.on[n].discard(s)
        self.on[m].add(s)
        self.pos[s] = m
        return dE

    def _raw_back(self, s, n):
        """[SEARCH] Откат переноса pos[s] -> n без пересчёта энергии."""
        m = self.pos[s]
        self.cnt[n] += 1
        self.cnt[m] -= 1
        self.zy[n] = 1
        if self.cnt[m] == 0:
            self.zy[m] = 0
        g = self.group_of_service[s]
        if g >= 0:
            zn, zm = self.zone_of_node[n], self.zone_of_node[m]
            if zn != zm:
                self.replica_conflict_count[0] += self.group_zone_counts[g][zn] - (self.group_zone_counts[g][zm] - 1)
                self.group_zone_counts[g][zn] += 1
                self.group_zone_counts[g][zm] -= 1
        self.Wc[m] -= self.service_cpu[s]
        self.Wr[m] -= self.service_ram[s]
        self.Wc[n] += self.service_cpu[s]
        self.Wr[n] += self.service_ram[s]
        self.on[m].discard(s)
        self.on[n].add(s)
        self.pos[s] = n

    def _cap_dE(self, touched):
        """[SEARCH] ΔE ресурсного штрафа. У допустимых ходов быстрый нулевой путь."""
        d = 0
        for k in touched:
            if self.Wc[k] <= self.node_cpu[k] and self.Wr[k] <= self.node_ram[k]:
                continue
            sc = self.node_cpu[k] - self.Wc[k]
            sr = self.node_ram[k] - self.Wr[k]
            d += self.group_energy(self.Wc[k], max(0, sc), self.node_cpu[k]) - self.group_energy(self.Lc[k], self.suc[k], self.node_cpu[k])
            d += self.group_energy(self.Wr[k], max(0, sr), self.node_ram[k]) - self.group_energy(self.Lr[k], self.sur[k], self.node_ram[k])
        return d

    def _commit(self, touched):
        """[SEARCH] Фиксация принятого хода"""
        for k in touched:
            self.Lc[k], self.Lr[k] = self.Wc[k], self.Wr[k]
            self.suc[k] = max(0, self.node_cpu[k] - self.Lc[k])
            self.sur[k] = max(0, self.node_ram[k] - self.Lr[k])

    def _accept(self, dE, temperature):
        """[SEARCH] Правило принятия хода"""
        return dE <= 0 or self.rnd.random() < math.exp(-dE / max(temperature, 1e-12))

    def _attempt_reloc(self, s, m, temperature, force=False):
        """[SEARCH] Оценить и применить одиночный перенос с точным ΔE."""
        n = self.pos[s]
        if m == n:
            return False
        if (self.Wc[m] + self.service_cpu[s] > self.node_cpu[m]
                or self.Wr[m] + self.service_ram[s] > self.node_ram[m]):
            return False

        dE = self._flips(s, m) + self._cap_dE((n, m))
        if force or self._accept(dE, temperature):
            self._commit((n, m))
            self.E[0] += dE
            self.report()
            return True

        self._raw_back(s, n)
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
        best_d, best_m = 0, -1

        for m in self.allowed[s]:
            if m == n:
                continue
            if (self.Wc[m] + self.service_cpu[s] > self.node_cpu[m]
                    or self.Wr[m] + self.service_ram[s] > self.node_ram[m]):
                continue
            dE = self._flips(s, m) + self._cap_dE((n, m))
            self._raw_back(s, n)
            if dE < best_d:
                best_d, best_m = dE, m

        if best_m >= 0:
            dE = self._flips(s, best_m) + self._cap_dE((n, best_m))
            self._commit((n, best_m))
            self.E[0] += dE
            self.report()

    def _close_node(self, temperature):
        """[SEARCH] Составной ход: выселить все сервисы с одной активной ноды."""
        used = [k for k in range(self.N) if self.cnt[k] > 0]
        if len(used) < 2:
            return
        n = used[int(self.rnd.random() * len(used))]
        services = list(self.on[n])
        self.rnd.shuffle(services)

        moved, touched, total, ok = [], {n}, 0, True
        for s in services:
            best_m, best_d = -1, None
            for m in self.allowed[s]:
                if m == n or self.cnt[m] == 0:
                    continue
                if (self.Wc[m] + self.service_cpu[s] > self.node_cpu[m]
                        or self.Wr[m] + self.service_ram[s] > self.node_ram[m]):
                    continue
                dE = self._flips(s, m)
                self._raw_back(s, n)
                if best_d is None or dE < best_d:
                    best_d, best_m = dE, m

            if best_m < 0:
                ok = False
                break
            total += self._flips(s, best_m)
            moved.append(s)
            touched.add(best_m)

        if ok:
            total += self._cap_dE(touched)
        if ok and self._accept(total, temperature):
            self._commit(touched)
            self.E[0] += total
            self.report()
        else:
            for s in moved:
                self._raw_back(s, n)

    def _open_node(self, temperature):
        """[SEARCH] Составной ход: открыть пустую ноду и перенести на неё выгодную группу."""
        empty = [n for n in range(self.N) if self.cnt[n] == 0]
        if not empty or not self.S:
            return
        m = empty[int(self.rnd.random() * len(empty))]

        sample = list(range(self.S))
        self.rnd.shuffle(sample)
        sample = [s for s in sample[:40] if m in self.allowed_set[s]]
        if not sample:
            return

        anchor, anchor_score = -1, None
        for s in sample:
            n = self.pos[s]
            if (self.Wc[m] + self.service_cpu[s] > self.node_cpu[m]
                    or self.Wr[m] + self.service_ram[s] > self.node_ram[m]):
                continue
            dE = self._flips(s, m)
            # Активацию может окупить вся группа переносимых сервисов.
            score = dE - self.activation_cost[m]
            self._raw_back(s, n)
            if anchor_score is None or score < anchor_score:
                anchor, anchor_score = s, score

        if anchor < 0:
            return

        moved, touched = [], {m}
        n = self.pos[anchor]
        total = self._flips(anchor, m)
        moved.append((anchor, n))
        touched.add(n)

        for s in sample:
            if self.pos[s] == m:
                continue
            n = self.pos[s]
            if (self.Wc[m] + self.service_cpu[s] > self.node_cpu[m]
                    or self.Wr[m] + self.service_ram[s] > self.node_ram[m]):
                continue
            dE = self._flips(s, m)
            if dE < 0:
                total += dE
                moved.append((s, n))
                touched.add(n)
            else:
                self._raw_back(s, n)

        total += self._cap_dE(touched)
        if self._accept(total, temperature):
            self._commit(touched)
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

            r = self.rnd.random()
            if r < p_flow:
                self._flow_move(T)
                continue

            if r < p_swap:
                s = movable[int(self.rnd.random() * len(movable))]
                n = self.pos[s]
                allowed = self.allowed[s]
                m = allowed[int(self.rnd.random() * len(allowed))]
                if m == n:
                    continue
                partners = [t for t in self.on[m]
                            if t != s and n in self.allowed_set[t]]
                if not partners:
                    continue
                t2 = partners[int(self.rnd.random() * len(partners))]
                if (self.Wc[m] - self.service_cpu[t2] + self.service_cpu[s]
                        > self.node_cpu[m]
                        or self.Wr[m] - self.service_ram[t2] + self.service_ram[s]
                        > self.node_ram[m]
                        or self.Wc[n] - self.service_cpu[s] + self.service_cpu[t2]
                        > self.node_cpu[n]
                        or self.Wr[n] - self.service_ram[s] + self.service_ram[t2]
                        > self.node_ram[n]):
                    continue

                d1 = self._flips(s, m)
                d2 = self._flips(t2, n)
                dE = d1 + d2 + self._cap_dE((n, m))
                if self._accept(dE, T):
                    self._commit((n, m))
                    self.E[0] += dE
                    self.report()
                else:
                    self._raw_back(t2, m)
                    self._raw_back(s, n)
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

            s = movable[int(self.rnd.random() * len(movable))]
            allowed = self.allowed[s]
            m = allowed[int(self.rnd.random() * len(allowed))]
            self._attempt_reloc(s, m, T)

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
            if (self.Wc[m] + self.service_cpu[s] > self.node_cpu[m]
                    or self.Wr[m] + self.service_ram[s] > self.node_ram[m]):
                continue
            n = self.pos[s]
            dE = self._flips(s, m) + self._cap_dE((n, m))
            self._raw_back(s, n)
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
