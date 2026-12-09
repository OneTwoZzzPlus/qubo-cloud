#!/usr/bin/env python3
import json
import math
import os
import random
import sys
import time

SEED = int(os.environ.get("QUBO_SEED", "467335") or 467335)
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
        for (s, t), v in self.volume.items():
            self.adjacency[s].append((t, v))
            self.adjacency[t].append((s, v))
    
    def prepare_penalty(self):
        """Оцениваем масштаб и штрафы на горячую""" 
        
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
    
    def prepare_initial_placement(self):
        """Ищем жадником первое приемлемое состояние"""
        self.initial_placement = None
        attempt = 0
        while self.initial_placement is None and now() < SA_END:
            self.initial_placement = self.construct_greedy(0.0 if attempt == 0 else min(1.0, 0.1 * attempt))
            attempt += 1
        if self.initial_placement is None:  
            # Жадный поиск не нашёл допустимое размещение: fallback random
            self.emit([self.allowed[s][0] if self.allowed[s] else 0 for s in range(self.S)])
            raise ValueError("не нашел допустимых значаний")
        self.emit(self.initial_placement)
        self.best["pos"] = self.initial_placement[:]
        return self.initial_placement   
    
    def construct_greedy(self, noise):
        """Нейрослопный жадник на поиск первого приемлемого состояния"""
        p = [-1] * self.S
        cu = [0] * self.N; ru = [0] * self.N; c = [0] * self.N
        gzz = [[0] * self.Z for _ in range(self.G)]
        mc = max(self.service_cpu + [1]); mr = max(self.service_ram + [1])
        order = sorted(range(self.S), key=lambda s: (
            len(self.allowed[s]) + noise * self.rnd.random() * 4,
            -(self.service_cpu[s] / mc + self.service_ram[s] / mr) * (1 + noise * self.rnd.random())))
        scale = self.Mscale * 0.2 + 1
        for s in order:
            bc, bn = None, -1
            for m in self.allowed[s]:
                if cu[m] + self.service_cpu[s] > self.node_cpu[m] or ru[m] + self.service_ram[s] > self.node_ram[m]:
                    continue
                if self.group_of_service[s] >= 0 and gzz[self.group_of_service[s]][self.zone_of_node[m]]:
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
            cu[bn] += self.service_cpu[s]; ru[bn] += self.service_ram[s]; c[bn] += 1
            if self.group_of_service[s] >= 0:
                gzz[self.group_of_service[s]][self.zone_of_node[bn]] += 1
        return p
    
    def build_qubo(self):
        """Сборка модели QUBO"""
        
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
        # pos[сервисы] = нода, на которой размещен (оптимизация ходов на разборе x-битов)
        self.pos = [-1] * self.S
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
    
    def group_energy(self, L, su, cap):
        """Энергия ограничения E_CPU / E_RAM для одного ресурса одного узла
        P_res*(sum w x + sum 2^k u - CAP)^2"""
        d = L + su - cap
        return self.P_resources * d * d
    
    def load(self, p):
        """Загрузка состояния поиска из размещения p"""
        
        for n in range(self.N):
            self.cnt[n] = 0
            self.zy[n] = 0
            self.Wc[n] = self.Wr[n] = 0
        for g in range(self.G):
            for z in range(self.Z):
                self.group_zone_counts[g][z] = 0
        
        # Заполняем состояние по каждому сервису
        for s in range(self.S):
            n = p[s]
            self.pos[s] = n
            self.cnt[n] += 1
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
        """Полная QUBO-энергия текущего one-hot состояния."""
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

    def field_value(self, s, node):
        """Точное поле QUBO для x[s,node] в one-hot состоянии.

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

    def flips(self, s, m):
        """Перенос сервиса pos[s] -> m; возвращает точное ΔE QUBO без ресурсов."""
        n = self.pos[s]
        dE = 0
        if self.cnt[m] == 0:
            dE += self.lin[self.yv[m]]
            self.zy[m] = 1

        # Оба поля вычисляются до смены pos[s]. Каждое включает парный штраф
        # 2*P_assign между старым и новым x-битом этого сервиса.
        dE += self.field_value(s, m) - self.field_value(s, n)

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
        self.pos[s] = m
        return dE

    def raw_back(self, s, n):
        """Откат переноса pos[s] -> n без пересчёта энергии."""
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
        self.pos[s] = n

    def relocation_delta(self, s, m):
        """Точное ΔE допустимого переноса по изменяемым членам QUBO."""
        n = self.pos[s]
        if m == n:
            return 0
        d = (self.activation_cost[m] if self.cnt[m] == 0 else 0)
        d -= (self.activation_cost[n] if self.cnt[n] == 1 else 0)
        for t, volume in self.adjacency[s]:
            other = self.pos[t]
            d += volume * (self.W[m][other] - self.W[n][other])
        g = self.group_of_service[s]
        if g >= 0:
            zn, zm = self.zone_of_node[n], self.zone_of_node[m]
            if zn != zm:
                d += self.P_replica * (self.group_zone_counts[g][zm] - self.group_zone_counts[g][zn] + 1)
        return d

    def polish_initial(self, seconds=0.12):
        """Короткий best-improvement спуск до запуска стохастического отжига."""
        deadline = min(SA_END - 0.1, now() + seconds)
        movable = [s for s in range(self.S) if len(self.allowed[s]) > 1]
        while now() < deadline:
            order = movable[:]
            self.rnd.shuffle(order)
            changed = False
            for s in order:
                n = self.pos[s]
                best_m, best_d = -1, 0
                for m in self.allowed[s]:
                    if m == n or self.Wc[m] + self.service_cpu[s] > self.node_cpu[m] or self.Wr[m] + self.service_ram[s] > self.node_ram[m]:
                        continue
                    dd = self.relocation_delta(s, m)
                    if dd < best_d:
                        best_d, best_m = dd, m
                if best_m >= 0:
                    d = self.flips(s, best_m) + self.cap_dE((n, best_m))
                    self.commit((n, best_m))
                    self.E[0] += d
                    self.report()
                    changed = True
                    if now() >= deadline:
                        break
            if not changed:
                break

    def cap_dE(self, touched):
        """ΔE ресурсного штрафа. У допустимых ходов быстрый нулевой путь."""
        d = 0
        for k in touched:
            if self.Wc[k] <= self.node_cpu[k] and self.Wr[k] <= self.node_ram[k]:
                continue
            sc = self.node_cpu[k] - self.Wc[k]
            sr = self.node_ram[k] - self.Wr[k]
            d += self.group_energy(self.Wc[k], max(0, sc), self.node_cpu[k]) - self.group_energy(self.Lc[k], self.suc[k], self.node_cpu[k])
            d += self.group_energy(self.Wr[k], max(0, sr), self.node_ram[k]) - self.group_energy(self.Lr[k], self.sur[k], self.node_ram[k])
        return d

    def commit(self, touched):
        """Фиксация принятого хода"""
        for k in touched:
            self.Lc[k], self.Lr[k] = self.Wc[k], self.Wr[k]
            self.suc[k] = max(0, self.node_cpu[k] - self.Lc[k])
            self.sur[k] = max(0, self.node_ram[k] - self.Lr[k])

    def report(self):
        """Сохранение лучшего допустимого размещения"""
        if self.replica_conflict_count[0] == 0 and self.E[0] < self.best["E"] - 1e-9:
            self.best["E"] = self.E[0]
            self.best["pos"] = self.pos[:]
            self.best["printed"] = False
            if self.output_state["count"] < 240 and now() - self.output_state["time"] > 0.03:
                self.emit(self.best["pos"])

    def flush_best(self):
        """Вывод отложенного лучшего решения"""
        if (not self.best["printed"] and self.output_state["count"] < 240
                and now() - self.output_state["time"] > 0.03):
            self.emit(self.best["pos"])

    def annealing(self):
        self.load(self.initial_placement)
        self.best["E"] = self.E[0]
        self.best["pos"] = self.initial_placement[:]

        # Быстрый точный локальный спуск до стохастического отжига.
        self.polish_initial(0.12 if self.S > 64 else 0.06)

        # Подбор температур
        ds = []
        for _ in range(300):
            s = int(self.rnd.random() * self.S)
            al = self.allowed[s]
            if len(al) < 2:
                continue
            m = al[int(self.rnd.random() * len(al))]
            if m == self.pos[s] or self.Wc[m] + self.service_cpu[s] > self.node_cpu[m] or self.Wr[m] + self.service_ram[s] > self.node_ram[m]:
                continue
            n = self.pos[s]
            d = self.flips(s, m)
            self.raw_back(s, n)
            if 0 < d < self.P_replica / 2:
                ds.append(d)
        T0 = (sum(ds) / len(ds)) * 0.5 if ds else 1.0
        Tend = max(0.02, T0 * 0.003)
        
        # Проверяем, что сервисы можно перемещать
        movable = [s for s in range(self.S) if len(self.allowed[s]) > 1]
        if not movable:
            return
        
        # Множитель стартовой температуры по этапам (Q1, Q3, Q10)
        # На финальной фазе reheating зависит от масштаба: на компактных
        # экземплярах допустимо более сильное исследование, на крупных — умеренное.
        final_heat = 4.0 if self.S <= 64 else 2.0
        first_heat = 1.0 if self.S <= 64 else 1.5
        cycles = [(1.0, first_heat), (3.0, 0.35), (SA_END, final_heat)]
        
        # Отжиг
        for (t_end, heat) in cycles:
            if now() >= SA_END:
                break
            self.load(self.best["pos"])
            # Температурный график этапа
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
                    self.flush_best()
                it += 1
                r = self.rnd.random()
                if r < 0.80:        # переместить сервис
                    s = movable[int(self.rnd.random() * len(movable))]
                    al = self.allowed[s]
                    m = al[int(self.rnd.random() * len(al))]
                    n = self.pos[s]
                    if m == n or self.Wc[m] + self.service_cpu[s] > self.node_cpu[m] or self.Wr[m] + self.service_ram[s] > self.node_ram[m]:
                        continue
                    d = self.flips(s, m) + self.cap_dE((n, m))
                    if d <= 0 or self.rnd.random() < math.exp(-d / T):
                        self.commit((n, m))
                        self.E[0] += d
                        self.report()
                    else:
                        self.raw_back(s, n)
                elif r < 0.95:      # обмен двух сервисов
                    s = movable[int(self.rnd.random() * len(movable))]
                    t2 = int(self.rnd.random() * self.S)
                    n, m = self.pos[s], self.pos[t2]
                    if n == m or m not in self.allowed_set[s] or n not in self.allowed_set[t2]:
                        continue
                    if (self.Wc[m] - self.service_cpu[t2] + self.service_cpu[s] > self.node_cpu[m] or
                            self.Wr[m] - self.service_ram[t2] + self.service_ram[s] > self.node_ram[m] or
                            self.Wc[n] - self.service_cpu[s] + self.service_cpu[t2] > self.node_cpu[n] or
                            self.Wr[n] - self.service_ram[s] + self.service_ram[t2] > self.node_ram[n]):
                        continue
                    d = self.flips(s, m)
                    d += self.flips(t2, n)
                    d += self.cap_dE((n, m))
                    if d <= 0 or self.rnd.random() < math.exp(-d / T):
                        self.commit((n, m))
                        self.E[0] += d
                        self.report()
                    else:
                        self.raw_back(t2, m)
                        self.raw_back(s, n)
                else:               # закрыть ноду
                    used = [k for k in range(self.N) if self.cnt[k] > 0]
                    if len(used) < 2:
                        continue
                    n = used[int(self.rnd.random() * len(used))]
                    svc = [s for s in range(self.S) if self.pos[s] == n]
                    self.rnd.shuffle(svc)
                    moved, touched, tot, ok = [], {n}, 0, True
                    for s in svc:
                        bm, bd = -1, None
                        for m in self.allowed[s]:
                            if m == n or self.cnt[m] == 0:
                                continue
                            if self.Wc[m] + self.service_cpu[s] > self.node_cpu[m] or self.Wr[m] + self.service_ram[s] > self.node_ram[m]:
                                continue
                            dd = self.flips(s, m)
                            self.raw_back(s, n)
                            if bd is None or dd < bd:
                                bd, bm = dd, m
                        if bm < 0:
                            ok = False
                            break
                        tot += self.flips(s, bm)
                        moved.append(s)
                        touched.add(bm)
                    if ok:
                        tot += self.cap_dE(touched)
                    if ok and (tot <= 0 or self.rnd.random() < math.exp(-tot / T)):
                        self.commit(touched)
                        self.E[0] += tot
                        self.report()
                    else:
                        for s in moved:
                            self.raw_back(s, n)
    
        if self.best["pos"] is not None and not self.best["printed"]:
            self.emit(self.best["pos"])


if __name__ == "__main__":
    CloudSolver(json.load(sys.stdin))
