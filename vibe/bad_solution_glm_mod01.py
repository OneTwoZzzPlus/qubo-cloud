#!/usr/bin/env python3
# Решение задачи «Размещение сервисов»: QUBO-модель + гибридный отжиг.
#
# Модель QUBO (сборка в build_qubo, энергия в full_energy):
#   x[s,n] = 1, если сервис s стоит на узле n (n из allowed_nodes);
#   y[n]   = 1, если узел n активирован; u — слэк-биты ресурсов (в поиске
#   слэк минимизируется аналитически: min_u (L + su - CAP)^2 = max(0, L-CAP)^2).
#   E = E_activation + E_flows + E_assign + E_link + E_replica + E_resources.
# Поиск считает приращения dE тех же членов двумя способами:
#   - flips()/field()/cap_dE() — канонически по коэффициентам QUBO;
#   - dE_move() — быстрый эквивалент (те же члены, без мутации состояния),
#     при QUBO_CHECK=1 сверяется с каноническим значением assert'ом.
import json
import math
import os
import random
import sys
import time
from bisect import bisect_right

SEED = int(os.environ.get("QUBO_SEED", "467335") or 467335)
T0_PROC = time.perf_counter()
SA_END = 9.45        # дедлайн: чуть до судейской отсечки 10с, успеть отдать лучшее
CHECK = os.environ.get("QUBO_CHECK") not in (None, "", "0")  # сверка энергий (отладка)
now = lambda: time.perf_counter() - T0_PROC

# Расписание ILS (значения подобраны по медианам многопрогонных замеров;
# выравнено под отсечки качества судьи Q1/Q3/Q10)
HEAT0 = 0.55         # стартовый множитель нагрева рестартов фазы 2
HEAT_DECAY = 0.90    # затухание нагрева по фазе 3
HEAT_MIN = 0.12      # нижняя граница нагрева
KICK0 = 0.12         # доля сервисов в kick-возмущении рестартов
STAGNATION = 0.5     # сек без улучшений до выхода из сегмента
SEG_SHORT = 0.55     # длительность сегмента фазы 2 (до ~2.9с)
SEG_LONG = 1.1       # длительность сегмента фазы 3 (до ~8.6с)
P_FLOW = 0.15        # доля потоко-направленных переносов
P_SWAP = 0.12        # доля обменов двух сервисов
P_BEST = 0.06        # доля наилучших переносов одного сервиса
P_CLOSE = 0.02       # доля закрытий узла
P_OPEN = 0.005       # доля открытий узла


class CloudSolver:
    def __init__(self, instance: dict):
        self.rnd = random.Random(SEED)
        self.best = {"E": float("inf"), "pos": None, "printed": True}
        self.output_state = {"count": 0, "time": 0.0}
        self.soft = False            # мягкий режим (ремонт недопустимого состояния)
        self.on_node = None          # списки сервисов по узлам (нужны только ремонту)

        self.prepare_instance(instance)
        self.prepare_penalty()
        self.build_qubo()            # QUBO собираем раньше: ремонт считает dE по её членам
        self.prepare_moves()
        self.init_search_state()
        try:
            self.prepare_initial_placement()
            self.annealing()
        except Exception:  # noqa: BLE001
            # страховка: отдать лучшее, что успели найти
            if self.best["pos"] is not None and self.output_state["count"] < 240:
                self.emit(self.best["pos"])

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
        """Ищем жадником первое приемлемое состояние.
        Лестница шума с двумя порядками сервисов, лучшее из успешных; на
        сверхтесных экземплярах — каскад ремонта (min-conflicts, DFS с
        возвратом, мягкий отжиг по ресурсному штрафу) вместо отказа."""
        best, best_c = None, None
        deadline = min(now() + 0.35, 0.6)
        noise, variant, n_ok = 0.0, 0, 0
        while now() < deadline:
            p = (self.construct_greedy(noise) if variant == 0
                 else self.construct_greedy_deg(noise))
            variant ^= 1
            if p is not None:
                n_ok += 1
                c = self.placement_cost(p)
                if best_c is None or c < best_c:
                    best, best_c = p, c
                if n_ok >= 8:
                    break
                noise = max(0.0, noise - 0.03)   # получилось — снижаем шум
            else:
                noise += 0.05                    # не получилось — поднимаем
            if noise > 1.2:
                noise = 0.3
        if best is not None:
            self.initial_placement = best
            self.emit(best)
            self.best["pos"] = best[:]
            return self.initial_placement

        # Жадный поиск не нашёл допустимое размещение: ремонт
        self.soft = True
        p = self.construct_greedy_relaxed(0.1)
        if p is None:
            p = [self.allowed[s][0] if self.allowed[s] else 0 for s in range(self.S)]
        self.load(p)
        while now() < min(2.0, SA_END - 1.0):
            if self.min_conflicts(now() + 0.6):
                break
            p = self.dfs_construct(now() + 0.25)
            if p is not None:
                self.load(p)
                break
            self.anneal_soft(now() + 0.6)
            if self.replica_conflict_count[0] == 0 and self.cap_ok():
                break
            p = self.construct_greedy_relaxed(self.rnd.random() * 0.5)
            if p is not None:
                self.load(p)
        if self.replica_conflict_count[0] == 0 and self.cap_ok():
            self.soft = False
            self.initial_placement = self.pos[:]
            self.emit(self.initial_placement)
            self.best["pos"] = self.initial_placement[:]
            return self.initial_placement
        # последний шанс: мягкий отжиг до конца
        while self.soft and now() < SA_END - 0.2:
            self.anneal_soft(min(now() + 0.6, SA_END - 0.15))
            if self.replica_conflict_count[0] == 0 and self.cap_ok():
                self.soft = False
                break
        if not self.soft and self.best["pos"] is not None:
            self.initial_placement = self.best["pos"]
            return self.initial_placement
        # не нашли допустимого — больше предложить нечего
        self.initial_placement = None
        return None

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
    
    def construct_greedy_deg(self, noise):
        """Жадник со вторым порядком сервисов: вперёд самые нагруженные потоками
        (если первый порядок в тупике, второй часто находит допустимость)"""
        p = [-1] * self.S
        cu = [0] * self.N; ru = [0] * self.N; c = [0] * self.N
        gzz = [[0] * self.Z for _ in range(self.G)]
        order = sorted(range(self.S), key=lambda s: (
            -sum(abs(v) for _, v in self.adjacency[s]) - noise * self.rnd.random() * 300,
            len(self.allowed[s])))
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

    def construct_greedy_relaxed(self, noise):
        """Жадник без жёстких ограничений (старт для ремонта: нарушения
        штрафуются в целевой функции, потом чинятся)"""
        p = [-1] * self.S
        cu = [0] * self.N; ru = [0] * self.N; c = [0] * self.N
        gzz = [[0] * self.Z for _ in range(self.G)]
        order = sorted(range(self.S), key=lambda s: (
            len(self.allowed[s]) + noise * self.rnd.random() * 4,))
        scale = self.Mscale * 0.2 + 1
        for s in order:
            bc, bn = None, -1
            for m in self.allowed[s]:
                f = 0
                for t, v in self.adjacency[s]:
                    q = p[t]
                    if q >= 0:
                        f += v * self.W[m][q]
                if c[m] == 0:
                    f += self.activation_cost[m]
                # мягкие штрафы за превышение ресурсов и зону группы
                f += 3.0 * (max(0, cu[m] + self.service_cpu[s] - self.node_cpu[m])
                            + max(0, ru[m] + self.service_ram[s] - self.node_ram[m]))
                if self.group_of_service[s] >= 0 and gzz[self.group_of_service[s]][self.zone_of_node[m]]:
                    f += 5.0 * self.Mscale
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

    def placement_cost(self, p):
        """Прямая стоимость размещения (активации + потоки) — без состояния поиска"""
        c = sum(self.activation_cost[n] for n in set(p))
        for (s, t), v in self.volume.items():
            a, b = p[s], p[t]
            if a != b:
                c += v * self.W[a][b]
        return c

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
        
    def init_search_state(self):
        # x-биты (какие биты активны)
        self.onv = [[] for _ in range(self.S)]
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
            self.onv[s] = [self.xv[s][n]]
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
        """Полная энергия E по коэффициентам QUBO"""
        
        # Константа от E_assign
        e = self.P_assign * self.S
        
        # Линейные коэффициенты y от E_activation
        for n in range(self.N):
            if self.zy[n]:
                e += self.lin[self.yv[n]]

        for s in range(self.S):
            for i in self.onv[s]:
                # Линейные коэффициенты x
                e += self.lin[i] 
                # Квадратичные коэффициенты x-y
                ri = self.rows[i]
                n = self.pos[s]
                if self.zy[n]:
                    e += ri.get(self.yv[n], 0)
                # Квадратичные коэффициенты x-x
                for t in self.rel[s]:
                    if t > s:
                        for j in self.onv[t]:
                            e += ri.get(j, 0)
        # Энергия CPU/RAM
        for n in range(self.N):
            e += self.group_energy(self.Lc[n], self.suc[n], self.node_cpu[n])
            e += self.group_energy(self.Lr[n], self.sur[n], self.node_ram[n])
        return e
    
    def field(self, s, i, node):
        """Локальное энергетическое поле бита, 
        приращение энергии при изменении состояния 0->1
        dE_i = lin[i] + sum_{j включён} Q_ij (кроме CPU/RAM)"""
        ri = self.rows[i]
        tot = self.lin[i]
        # взаимодействия с активными битами того же сервиса
        for j in self.onv[s]:
            if j != i:
                tot += ri.get(j, 0)
        # взаимодействия с активными битами других сервисов
        for t in self.rel[s]:
            for j in self.onv[t]:
                tot += ri.get(j, 0)
        # взаимодействие x-бита с y-битом ноды
        if self.zy[node]:
            tot += ri.get(self.yv[node], 0)
        return tot
    
    def flips(self, s, m):
        """Флипы битов хода s: pos -> m, возвращает dE (без CPU/RAM)"""
        n = self.pos[s]
        i_n, i_m = self.xv[s][n], self.xv[s][m]
        dE = 0
        if self.cnt[m] == 0:                            # y[m]: 0 -> 1
            dE += self.lin[self.yv[m]] - self.P_link[m] * self.cnt[m]
            self.zy[m] = 1
        dE += self.field(s, i_m, m)                     # x[s,m]: 0 -> 1
        self.onv[s].append(i_m)
        self.cnt[m] += 1
        dE -= self.field(s, i_n, n)                     # x[s,n]: 1 -> 0
        self.onv[s].remove(i_n)
        self.cnt[n] -= 1
        if self.cnt[n] == 0:                            # y[n]: 1 -> 0
            dE -= self.lin[self.yv[n]] - self.P_link[n] * self.cnt[n]
            self.zy[n] = 0
        g = self.group_of_service[s]
        if g >= 0:
            zn, zm = self.zone_of_node[n], self.zone_of_node[m]
            if zn != zm:
                self.replica_conflict_count[0] += self.group_zone_counts[g][zm] - (self.group_zone_counts[g][zn] - 1)
                self.group_zone_counts[g][zn] -= 1
                self.group_zone_counts[g][zm] += 1
        self.Wc[n] -= self.service_cpu[s]; self.Wr[n] -= self.service_ram[s]
        self.Wc[m] += self.service_cpu[s]; self.Wr[m] += self.service_ram[s]
        self.pos[s] = m
        return dE
    
    def raw_back(self, s, n):
        """Откат флипов: состояние битов без пересчёта энергии"""
        m = self.pos[s]
        i_n, i_m = self.xv[s][n], self.xv[s][m]
        self.onv[s].append(i_n)
        self.onv[s].remove(i_m)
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
    
    def cap_dE(self, touched):
        """Изменение энергии ресурсов CPU/RAM"""
        d = 0
        for k in touched:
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
        """Сохранение лучшего допустимого размещения
        (в мягком режиме — только если нет и нарушений CPU/RAM)"""
        if (self.replica_conflict_count[0] == 0
                and (not self.soft or self.cap_ok())
                and self.E[0] < self.best["E"] - 1e-9):
            if CHECK:   # сверка инкрементной энергии с QUBO при записи лучшего
                assert self.E[0] == self.full_energy(), "energy drift"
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

    def prepare_moves(self):
        """Производные структуры для быстрых ходов поиска"""
        # Сервисы, которые вообще можно двигать
        self.movable = [s for s in range(self.S) if len(self.allowed[s]) > 1]
        # Пары с потоками (для потоко-направленных ходов, выбор пропорционально объёму)
        self.pairs = list(self.volume.items())
        self.cumv = []
        acc = 0
        for _k, v in self.pairs:
            acc += abs(v)
            self.cumv.append(acc)
        self.total_volume = acc
        # Разрешённые узлы сервиса по зонам (куда тащить сервис к партнёру)
        self.allowed_by_zone = []
        for s in range(self.S):
            abz = [[] for _ in range(self.Z)]
            for m in self.allowed[s]:
                abz[self.zone_of_node[m]].append(m)
            self.allowed_by_zone.append(abz)

    def cap_ok(self):
        """Нет нарушений CPU/RAM (проверка мягкого режима)"""
        for n in range(self.N):
            if self.Wc[n] > self.node_cpu[n] or self.Wr[n] > self.node_ram[n]:
                return False
        return True

    def res_pen(self, load, cap):
        """Ресурсный штраф узла при оптимальном слэке: P_res*max(0, L-CAP)^2
        (min_u (L + su - CAP)^2 — тот же член E_res, что в group_energy)"""
        d = load - cap
        return self.P_resources * d * d if d > 0 else 0

    def dE_move(self, s, m, no_cap=False):
        """Быстрое приращение энергии QUBO для переноса s -> m: те же члены,
        что считает flips()+cap_dE() (E_flows + E_activation + E_replica +
        ресурсный штраф), но без мутации состояния. None — ход ломает CPU/RAM
        в жёстком режиме; no_cap=True пропускает проверку (ёмкость итога уже
        проверил вызывающий, напр. обмен двух сервисов)."""
        n = self.pos[s]
        if not self.soft and not no_cap and (self.Wc[m] + self.service_cpu[s] > self.node_cpu[m] or 
                                             self.Wr[m] + self.service_ram[s] > self.node_ram[m]):
            return None
        d = 0
        Wn, Wm = self.W[n], self.W[m]
        pos = self.pos
        for t, v in self.adjacency[s]:
            q = pos[t]
            if q != n:
                d -= v * Wn[q]
            if q != m:
                d += v * Wm[q]
        if self.cnt[m] == 0:
            d += self.activation_cost[m]
        if self.cnt[n] == 1:
            d -= self.activation_cost[n]
        g = self.group_of_service[s]
        if g >= 0:
            zm, zn = self.zone_of_node[m], self.zone_of_node[n]
            if zm != zn:
                gzg = self.group_zone_counts[g]
                d += self.P_replica * (gzg[zm] - gzg[zn] + 1)
        if self.soft:
            # E_res в мягком режиме: штраф по обоим затронутым узлам
            sc, sr = self.service_cpu[s], self.service_ram[s]
            d += (self.res_pen(self.Wc[m] + sc, self.node_cpu[m]) - self.res_pen(self.Wc[m], self.node_cpu[m])
                  + self.res_pen(self.Wc[n] - sc, self.node_cpu[n]) - self.res_pen(self.Wc[n], self.node_cpu[n])
                  + self.res_pen(self.Wr[m] + sr, self.node_ram[m]) - self.res_pen(self.Wr[m], self.node_ram[m])
                  + self.res_pen(self.Wr[n] - sr, self.node_ram[n]) - self.res_pen(self.Wr[n], self.node_ram[n]))
        if CHECK and not no_cap:
            # сверка быстрого пути с каноническим flips()+cap_dE()
            d2 = self.flips(s, m) + self.cap_dE((n, m))
            self.raw_back(s, n)
            assert d == d2, ("dE_move != flips", s, m, d, d2)
        return d

    def apply_move(self, s, m, d, do_report=True):
        """Принять перенос s -> m с уже вычисленным приращением d: обновляет
        биты, загрузки и энергию (итоговое состояние совпадает с
        flips()+commit()) и сразу пишет в best/report"""
        n = self.pos[s]
        sc, sr = self.service_cpu[s], self.service_ram[s]
        self.pos[s] = m
        self.onv[s] = [self.xv[s][m]]
        self.cnt[n] -= 1
        self.cnt[m] += 1
        self.zy[m] = 1
        if self.cnt[n] == 0:
            self.zy[n] = 0
        self.Wc[n] -= sc; self.Wr[n] -= sr
        self.Wc[m] += sc; self.Wr[m] += sr
        # фиксация загрузок (как commit)
        self.Lc[n], self.Lr[n] = self.Wc[n], self.Wr[n]
        self.Lc[m], self.Lr[m] = self.Wc[m], self.Wr[m]
        self.suc[n] = max(0, self.node_cpu[n] - self.Lc[n]); self.sur[n] = max(0, self.node_ram[n] - self.Lr[n])
        self.suc[m] = max(0, self.node_cpu[m] - self.Lc[m]); self.sur[m] = max(0, self.node_ram[m] - self.Lr[m])
        g = self.group_of_service[s]
        if g >= 0:
            zn, zm = self.zone_of_node[n], self.zone_of_node[m]
            if zn != zm:
                gzg = self.group_zone_counts[g]
                self.replica_conflict_count[0] += gzg[zm] - gzg[zn] + 1
                gzg[zn] -= 1
                gzg[zm] += 1
        if self.on_node is not None:
            self.on_node[n].discard(s)
            self.on_node[m].add(s)
        self.E[0] += d
        if do_report:
            self.report()

    def kick(self, k):
        """Возмущение: k случайных переносов (выход из текущего бассейна)"""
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
            d = self.dE_move(s, m)
            if d is not None:
                self.apply_move(s, m, d)

    def close_node(self, T):
        """Составной ход: выселить все сервисы с узла (его деактивация).
        Кандидатов оцениваем быстрым dE_move, откат — с перевычислением dE
        (состояние менялось, брать -d неточно)."""
        rnd = self.rnd
        used = [k for k in range(self.N) if self.cnt[k] > 0]
        if len(used) < 2:
            return
        n = used[int(rnd.random() * len(used))]
        svc = [s for s in range(self.S) if self.pos[s] == n]
        if not svc:
            return
        saved = self.pos[:]
        rnd.shuffle(svc)
        moved = []
        tot = 0
        ok = True
        for s in svc:
            bd, bm = None, -1
            for m in self.allowed[s]:
                if m == n or self.cnt[m] == 0:
                    continue
                d = self.dE_move(s, m)
                if d is not None and (bd is None or d < bd):
                    bd, bm = d, m
            if bm < 0:
                ok = False
                break
            tot += bd
            moved.append((s, n))
            self.apply_move(s, bm, bd)
        if ok and (tot <= 0 or rnd.random() < math.exp(-tot / T)):
            return
        self.rollback(saved, moved)

    def rollback(self, saved, moved):
        """Откат составного хода: каждый обратный перенос оценивается заново"""
        for s, n_old in reversed(moved):
            d = self.dE_move(s, n_old)
            if d is None:    # теоретически невозможно; страховка
                self.load(saved)
                return
            self.apply_move(s, n_old, d)

    def open_node(self, T):
        """Составной ход: активировать пустой узел и сгрузить на него выгодные
        сервисы (окупить активацию может вся партия, не только якорный сервис)"""
        rnd = self.rnd
        empty = [k for k in range(self.N) if self.cnt[k] == 0]
        if not empty:
            return
        m = empty[int(rnd.random() * len(empty))]
        samp = [s for s in range(self.S) if m in self.allowed_set[s]]
        if not samp:
            return
        rnd.shuffle(samp)
        del samp[40:]
        # якорь: максимум выигрыша потоков при переносе на m
        anchor, ad = -1, None
        for s in samp:
            if self.pos[s] == m:
                continue
            d = self.dE_move(s, m)
            if d is None:
                continue
            d0 = d - self.activation_cost[m] if self.cnt[m] == 0 else d
            if ad is None or d0 < ad:
                ad, anchor = d0, s
        if anchor < 0:
            return
        d1 = self.dE_move(anchor, m)
        if d1 is None:
            return
        saved = self.pos[:]
        tot = d1
        moved = [(anchor, self.pos[anchor])]
        self.apply_move(anchor, m, d1)
        rnd.shuffle(samp)
        for s in samp:
            if self.pos[s] == m:
                continue
            d = self.dE_move(s, m)
            if d is not None and d < 0:
                tot += d
                moved.append((s, self.pos[s]))
                self.apply_move(s, m, d)
        if tot < 0 or rnd.random() < math.exp(-tot / T):
            return
        self.rollback(saved, moved)

    def min_conflicts(self, t_end):
        """Ремонт недопустимого состояния: min-conflicts — сервис из нарушения
        переносится туда, где меньше всего новых нарушений (при равенстве —
        дешевле). Обмены важны, когда ёмкость забита и прямой перенос
        нарушение не снимает. Возвращает True при достижении допустимости."""
        rnd = self.rnd
        pos, Wc, Wr = self.pos, self.Wc, self.Wr
        N, S = self.N, self.S
        # списки сервисов на узлах (поддерживаются в apply_move, пока не None)
        self.on_node = [set() for _ in range(N)]
        for s in range(S):
            self.on_node[pos[s]].add(s)

        def nviol(n, dcpu=0, dram=0):
            v = 0
            if Wc[n] + dcpu > self.node_cpu[n]:
                v += 1
            if Wr[n] + dram > self.node_ram[n]:
                v += 1
            return v

        try:
            while True:
                if now() >= t_end:
                    return False
                bad_nodes = [n for n in range(N) if nviol(n)]
                bad_gz = [(g, z) for g in range(self.G) for z in range(self.Z)
                          if self.group_zone_counts[g][z] > 1]
                if not bad_nodes and not bad_gz:
                    return True
                # выбираем виновника нарушения
                if bad_gz and (not bad_nodes or rnd.random() < 0.4):
                    g, z = bad_gz[int(rnd.random() * len(bad_gz))]
                    members = [s for s in range(S)
                               if self.group_of_service[s] == g and self.zone_of_node[pos[s]] == z]
                    if not members:
                        continue
                    s = members[int(rnd.random() * len(members))]
                else:
                    v = bad_nodes[int(rnd.random() * len(bad_nodes))]
                    svc = list(self.on_node[v])
                    if not svc:
                        continue
                    s = svc[int(rnd.random() * len(svc))]
                # лучший ход: (дельта нарушений, дельта стоимости)
                n = pos[s]
                sc, sr = self.service_cpu[s], self.service_ram[s]
                g = self.group_of_service[s]
                W, adjacency, act = self.W, self.adjacency, self.activation_cost
                bv, bc, bkind, barg = None, None, 0, None
                walk = 0.15 if bad_gz or len(bad_nodes) > 2 else 0.05
                for m in self.allowed[s]:
                    if m == n:
                        continue
                    dv = (nviol(m, sc, sr) - nviol(m)
                          + nviol(n, -sc, -sr) - nviol(n))
                    if g >= 0:
                        gzg = self.group_zone_counts[g]
                        zn, zm = self.zone_of_node[n], self.zone_of_node[m]
                        if zn != zm:
                            dv += (1 if gzg[zm] + 1 > 1 else 0) - (1 if gzg[zn] > 1 else 0)
                    dc = 0
                    Wn, Wm = W[n], W[m]
                    for t2, v2 in adjacency[s]:
                        q = pos[t2]
                        if q != n:
                            dc -= v2 * Wn[q]
                        if q != m:
                            dc += v2 * Wm[q]
                    if self.cnt[m] == 0:
                        dc += act[m]
                    if self.cnt[n] == 1:
                        dc -= act[n]
                    if rnd.random() < walk:    # случайное блуждание против тупиков
                        dv += rnd.random() * 0.99
                    if bv is None or (dv, dc) < (bv, bc):
                        bv, bc, bkind, barg = dv, dc, 0, m
                # обмены: s -> m, партнёр t с m -> n
                for m in self.allowed[s]:
                    if m == n:
                        continue
                    for t3 in self.on_node[m]:
                        if t3 == s or n not in self.allowed_set[t3]:
                            continue
                        tc, tr = self.service_cpu[t3], self.service_ram[t3]
                        dv = (nviol(n, -sc + tc, -sr + tr) - nviol(n)
                              + nviol(m, -tc + sc, -tr + sr) - nviol(m))
                        g3 = self.group_of_service[t3]
                        if g >= 0 and self.zone_of_node[n] != self.zone_of_node[m]:
                            gzg = self.group_zone_counts[g]
                            dv += ((1 if gzg[self.zone_of_node[m]] + 1 > 1 else 0)
                                   - (1 if gzg[self.zone_of_node[n]] > 1 else 0))
                        if g3 >= 0 and self.zone_of_node[n] != self.zone_of_node[m]:
                            gzg3 = self.group_zone_counts[g3]
                            dv += ((1 if gzg3[self.zone_of_node[n]] + 1 > 1 else 0)
                                   - (1 if gzg3[self.zone_of_node[m]] > 1 else 0))
                        dc = 0
                        Wn, Wm = W[n], W[m]
                        for t2, v2 in adjacency[s]:
                            q = pos[t2]
                            if q != n:
                                dc -= v2 * Wn[q]
                            if q != m:
                                dc += v2 * Wm[q]
                        for t2, v2 in adjacency[t3]:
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
                    d = self.dE_move(s, barg, no_cap=True)
                    if d is None:
                        continue
                    self.apply_move(s, barg, d)
                else:
                    m, t3 = barg
                    d1 = self.dE_move(s, m, no_cap=True)
                    if d1 is None:
                        continue
                    self.apply_move(s, m, d1, do_report=False)
                    d2 = self.dE_move(t3, n, no_cap=True)
                    if d2 is not None:
                        self.apply_move(t3, n, d2)
                    else:     # теоретически невозможно; откат
                        dr = self.dE_move(s, n, no_cap=True)
                        if dr is not None:
                            self.apply_move(s, n, dr, do_report=False)
        finally:
            self.on_node = None

    def dfs_construct(self, t_end, budget=60000):
        """Конструкция с полным возвратом: самые стеснённые сервисы вперёд,
        значения — по убыванию свободной ёмкости (страховка для сверхтесных
        экземпляров, где жадник и min-conflicts не справились)"""
        rnd = self.rnd
        order = sorted(range(self.S), key=lambda s: (
            len(self.allowed[s]), -(self.service_cpu[s] + self.service_ram[s])))
        cu = [0] * self.N
        ru = [0] * self.N
        gz = set()
        p = [-1] * self.S
        found = [None]
        count = [0]

        def free(m):
            return (self.node_cpu[m] - cu[m]) + (self.node_ram[m] - ru[m]) + self.activation_cost[m] * 0.05

        def rec(i):
            count[0] += 1
            if count[0] > budget or ((count[0] & 1023) == 0 and now() >= t_end):
                raise TimeoutError
            if i == self.S:
                found[0] = p[:]
                return True
            s = order[i]
            cands = [m for m in self.allowed[s]
                     if cu[m] + self.service_cpu[s] <= self.node_cpu[m]
                     and ru[m] + self.service_ram[s] <= self.node_ram[m]]
            g = self.group_of_service[s]
            if g >= 0:
                cands = [m for m in cands if (g, self.zone_of_node[m]) not in gz]
            cands.sort(key=free)
            if rnd.random() < 0.2:
                rnd.shuffle(cands)
            for m in cands:
                p[s] = m
                cu[m] += self.service_cpu[s]
                ru[m] += self.service_ram[s]
                if g >= 0:
                    gz.add((g, self.zone_of_node[m]))
                if rec(i + 1):
                    return True
                p[s] = -1
                cu[m] -= self.service_cpu[s]
                ru[m] -= self.service_ram[s]
                if g >= 0:
                    gz.discard((g, self.zone_of_node[m]))
            return False

        try:
            rec(0)
        except (TimeoutError, RecursionError):
            pass
        return found[0]

    def anneal_soft(self, t_end):
        """Мягкий отжиг по ресурсному штрафу E_res (фолбэк ремонта)"""
        t_end = min(t_end, SA_END - 0.05)
        t_beg = now()
        if not self.movable:
            return
        rnd = self.rnd
        mexp = math.exp
        # подбор температуры по положительным приращениям (штрафы включены)
        ds = []
        for _ in range(100):
            s = self.movable[int(rnd.random() * len(self.movable))]
            al = self.allowed[s]
            m = al[int(rnd.random() * len(al))]
            if m == self.pos[s]:
                continue
            d = self.dE_move(s, m, no_cap=True)
            if d is not None and 0 < d < self.P_replica:
                ds.append(d)
        Ts = max(1.0, (sum(ds) / len(ds)) * 0.5) if ds else 10.0
        Te = max(0.5, Ts * 0.01)
        span = max(1e-3, t_end - t_beg)
        T = Ts
        it = 0
        movable = self.movable
        while True:
            it += 1
            if not (it & 31):
                t = now()
                if t >= t_end:
                    return
                T = Ts * (Te / Ts) ** ((t - t_beg) / span)
                if self.replica_conflict_count[0] == 0 and self.cap_ok():
                    self.soft = False    # допустимость достигнута
                    return
            s = movable[int(rnd.random() * len(movable))]
            al = self.allowed[s]
            m = al[int(rnd.random() * len(al))]
            if m == self.pos[s]:
                continue
            d = self.dE_move(s, m, no_cap=True)
            if d is None:
                continue
            if d <= 0 or rnd.random() < mexp(-d / T):
                self.apply_move(s, m, d)

    def segment(self, t_end, Ts, Te, kick_k=0, reload=True, cold=False):
        """Сегмент отжига по энергии QUBO: геометрическое остывание Ts -> Te,
        рестарт от лучшего (reload), kick-возмущение; стагнация без улучшений
        обрывает сегмент; cold — холодный спуск (без составных ходов, больше
        наилучших переносов)"""
        t_end = min(t_end, SA_END)
        if now() >= t_end:
            return 0
        if reload and self.best["pos"] is not None:
            self.load(self.best["pos"])
        if kick_k:
            self.kick(kick_k)
        rnd = self.rnd
        movable = self.movable
        nmov = len(movable)
        if not nmov:
            return 0
        pairs, cumv, total_volume = self.pairs, self.cumv, self.total_volume
        p_flow = P_FLOW if pairs else 0.0
        p_swap = p_flow + P_SWAP
        p_best = p_swap + (0.25 if cold else P_BEST)
        p_close = p_best + (0.0 if cold else P_CLOSE)
        p_open = p_close + (0.0 if cold else P_OPEN)
        # Температурный график этапа
        t_beg = now()
        span = max(1e-3, t_end - t_beg)
        T = Ts
        it = 0
        best_snap = self.best["E"]
        last_stag = t_beg
        while True:
            if (it & 63) == 0:
                t = now()
                if t >= t_end or t >= SA_END:
                    break
                fr = (t - t_beg) / span
                T = Ts * (Te / Ts) ** fr if Ts > Te else Te
                if self.best["E"] < best_snap - 1e-9:
                    best_snap = self.best["E"]
                    last_stag = t
                elif t - last_stag > STAGNATION and t - t_beg > 0.25:
                    break
                self.flush_best()
                if CHECK and not (it & 0xFFFFF):
                    assert self.E[0] == self.full_energy(), "energy drift"
            it += 1
            r = rnd.random()
            if r < p_flow:        # потоко-направленный перенос: тащим сервис к партнёру
                x = rnd.random() * total_volume
                i = bisect_right(cumv, x)
                if i >= len(pairs):
                    i = len(pairs) - 1
                (s, t2), _v = pairs[i]
                if rnd.random() < 0.5:
                    s, t2 = t2, s
                q = self.pos[t2]
                if q in self.allowed_set[s]:
                    m = q
                else:
                    az = self.allowed_by_zone[s][self.zone_of_node[q]]
                    m = (az[int(rnd.random() * len(az))] if az
                         else self.allowed[s][int(rnd.random() * len(self.allowed[s]))])
                n = self.pos[s]
            elif r < p_swap:      # обмен двух сервисов
                s = movable[int(rnd.random() * nmov)]
                t2 = int(rnd.random() * self.S)
                n, m = self.pos[s], self.pos[t2]
                if n == m or m not in self.allowed_set[s] or n not in self.allowed_set[t2]:
                    continue
                if (self.Wc[m] - self.service_cpu[t2] + self.service_cpu[s] > self.node_cpu[m] or
                        self.Wr[m] - self.service_ram[t2] + self.service_ram[s] > self.node_ram[m] or
                        self.Wc[n] - self.service_cpu[s] + self.service_cpu[t2] > self.node_cpu[n] or
                        self.Wr[n] - self.service_ram[s] + self.service_ram[t2] > self.node_ram[n]):
                    continue
                # ёмкость проверена сразу для итога обмена; промежуточное
                # состояние (s уже на m, партнёр ещё там) может временно
                # выходить за пределы — report для него отключен
                d1 = self.dE_move(s, m, no_cap=True)
                if d1 is None:
                    continue
                self.apply_move(s, m, d1, do_report=False)
                d2 = self.dE_move(t2, n, no_cap=True)
                d = d1 + d2
                if d <= 0 or rnd.random() < math.exp(-d / T):
                    self.apply_move(t2, n, d2)
                else:
                    self.apply_move(s, n, -d1, do_report=False)
                continue
            elif r < p_best:      # наилучший перенос одного сервиса
                s = movable[int(rnd.random() * nmov)]
                bd, bm = 0, -1
                for m in self.allowed[s]:
                    if m == self.pos[s]:
                        continue
                    d = self.dE_move(s, m)
                    if d is not None and d < bd:
                        bd, bm = d, m
                if bm >= 0:
                    self.apply_move(s, bm, bd)
                continue
            elif r < p_close:     # закрыть ноду
                self.close_node(T)
                continue
            elif r < p_open:      # открыть пустую ноду
                self.open_node(T)
                continue
            else:                 # переместить сервис
                s = movable[int(rnd.random() * nmov)]
                al = self.allowed[s]
                m = al[int(rnd.random() * len(al))]
                n = self.pos[s]
            if m == n:
                continue
            d = self.dE_move(s, m)
            if d is None:
                continue
            if d <= 0 or rnd.random() < math.exp(-d / T):
                self.apply_move(s, m, d)
        return it

    def annealing(self):
        if self.initial_placement is None:
            return
        self.load(self.initial_placement)
        self.best["E"] = self.E[0]
        self.best["pos"] = self.initial_placement[:]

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
        if not self.movable:
            return

        # ILS поверх отжига, выравнен под отсечки качества судьи (Q1/Q3/Q10):
        # фаза 1 — полный цикл отжига до отсечки 1с; фаза 2 — короткие
        # рестарты от лучшего с kick-возмущением; фаза 3 — длинные сегменты
        # с затухающим нагревом; финал — холодный спуск от лучшего
        t1 = min(0.95, SA_END - 0.05)
        self.segment(t1, T0, Tend, kick_k=0, reload=False)
        heat, kick_frac = HEAT0, KICK0
        while now() < min(2.9, SA_END - 0.4):
            if self.segment(now() + SEG_SHORT, T0 * heat, Tend,
                            kick_k=max(2, int(self.S * kick_frac))) == 0:
                break
        while now() < SA_END - 0.8:
            if self.segment(now() + SEG_LONG, T0 * heat, Tend,
                            kick_k=max(2, int(self.S * kick_frac))) == 0:
                break
            heat = max(HEAT_MIN, heat * HEAT_DECAY)
            kick_frac *= 0.85
        if now() < SA_END:
            self.segment(SA_END, max(Tend, T0 * 0.04), min(Tend, 0.5),
                         kick_k=0, reload=True, cold=True)

        if self.best["pos"] is not None and not self.best["printed"]:
            self.emit(self.best["pos"])


if __name__ == "__main__":
    # BOM в stdin ломает json.load — читаем байты и срезаем
    data = sys.stdin.buffer.read().removeprefix(b"\xef\xbb\xbf")
    try:
        instance = json.loads(data.decode("utf-8"))
    except Exception:  # noqa: BLE001
        sys.exit(0)          # неразборчивый вход — ответить нечем
    try:
        CloudSolver(instance)
    except Exception:  # noqa: BLE001, S110
        # страховка: класс сам отдаёт лучшее найденное в __init__-обёртке
        pass
