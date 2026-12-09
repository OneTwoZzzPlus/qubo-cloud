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
SA_END = 9.55
now = lambda: time.perf_counter() - T0_PROC


class CloudSolver:
    def __init__(self, instance: dict):
        self.rnd = random.Random(SEED)
        self.best = {"E": float("inf"), "pos": None, "printed": True}
        self.output_state = {"count": 0, "time": 0.0}

        self.prepare_instance(instance)
        self.prepare_penalty()
        self.prepare_initial_placement()
        self.init_search_state()
        self.annealing()

    def emit(self, placement):
        """Отдаём допустимое решение судье."""
        plt = {
            self.services[s]["id"]: self.nodes[placement[s]]["id"]
            for s in range(self.S)
        }
        print(json.dumps({"placement": plt}, separators=(",", ":")), flush=True)
        self.output_state["count"] += 1
        self.output_state["time"] = now()
        self.best["printed"] = True

    def prepare_instance(self, instance: dict):
        """Распаковка данных и построение быстрых структур индексов."""
        self.nodes, self.services = instance["nodes"], instance["services"]
        self.N, self.S = len(self.nodes), len(self.services)
        self.node_index = {n["id"]: i for i, n in enumerate(self.nodes)}
        self.service_index = {s["id"]: i for i, s in enumerate(self.services)}

        self.node_cpu = [n["cpu"] for n in self.nodes]
        self.node_ram = [n["ram"] for n in self.nodes]
        self.activation_cost = [n["activation_cost"] for n in self.nodes]
        self.service_cpu = [s["cpu"] for s in self.services]
        self.service_ram = [s["ram"] for s in self.services]

        self.allowed = [
            [self.node_index[a] for a in s["allowed_nodes"] if a in self.node_index]
            for s in self.services
        ]
        self.allowed_set = [set(a) for a in self.allowed]
        self.movable = [s for s in range(self.S) if len(self.allowed[s]) > 1]

        # Зоны
        self.zones_list = sorted({n["zone"] for n in self.nodes})
        self.zone_index = {z: i for i, z in enumerate(self.zones_list)}
        self.zone_of_node = [self.zone_index[n["zone"]] for n in self.nodes]
        self.Z = len(self.zones_list)

        # Предвычисленные пересечения разрешённых узлов для пар сервисов (для быстрых кластерных ходов)
        self.common_allowed = {}

        # Группы реплик
        self.group_index = {}
        self.group_of_service = []
        for s in self.services:
            g = s.get("replica_group")
            self.group_of_service.append(
                -1 if g is None else self.group_index.setdefault(g, len(self.group_index))
            )
        self.G = len(self.group_index)

        # Матрица тарифов W[n][m]
        self.same, self.cross = instance["same_zone_rate"], instance["cross_zone_rate"]
        self.W = [
            [
                0 if n == m else (self.same if self.zone_of_node[n] == self.zone_of_node[m] else self.cross)
                for m in range(self.N)
            ]
            for n in range(self.N)
        ]

        # Агрегированные потоки между парами сервисов
        self.volume = {}
        for flow in instance["flows"]:
            s, t = self.service_index[flow["from"]], self.service_index[flow["to"]]
            if s == t:
                continue
            st_key = (s, t) if s < t else (t, s)
            self.volume[st_key] = self.volume.get(st_key, 0) + flow["volume"]

        self.adjacency = [[] for _ in range(self.S)]
        self.flow_pairs = []
        self.cum_volume = []
        total_volume = 0
        for (s, t), v in self.volume.items():
            self.adjacency[s].append((t, v))
            self.adjacency[t].append((s, v))
            if v > 0:
                self.flow_pairs.append((s, t, v))
                total_volume += v
                self.cum_volume.append(total_volume)
        self.total_volume = total_volume

        # Сортируем соседей каждого сервиса по убыванию трафика (для умных ходов)
        for s in range(self.S):
            self.adjacency[s].sort(key=lambda item: -item[1])

    def prepare_penalty(self):
        """[MODEL] Масштаб энергии и штрафы QUBO."""
        maxdeg = max([sum(abs(v) for _, v in self.adjacency[s]) for s in range(self.S)] + [0])
        self.Mscale = max(self.activation_cost + [1]) + maxdeg * max(self.same, self.cross, 1)

        base_penalty = int(4 * self.Mscale) + 1
        self.P_replica = base_penalty
        self.P_assign = base_penalty
        self.P_resources_strict = 2 * base_penalty
        # Текущий штраф за перегруз (может плавно расти в ходе отжига)
        self.P_resources = self.P_resources_strict
        self.P_link = [self.activation_cost[n] + 1 for n in range(self.N)]

    def placement_cost(self, placement):
        """Целевая стоимость допустимого размещения."""
        active = set(placement)
        cost = sum(self.activation_cost[n] for n in active)
        for s, t, volume in self.flow_pairs:
            n, m = placement[s], placement[t]
            if n != m:
                cost += volume * self.W[n][m]
        return cost

    def is_strictly_feasible(self, placement):
        """Проверка строгой допустимости решения."""
        cu = [0] * self.N
        ru = [0] * self.N
        gzz = [[0] * self.Z for _ in range(self.G)]
        for s in range(self.S):
            n = placement[s]
            if n not in self.allowed_set[s]:
                return False
            cu[n] += self.service_cpu[s]
            ru[n] += self.service_ram[s]
            if cu[n] > self.node_cpu[n] or ru[n] > self.node_ram[n]:
                return False
            g = self.group_of_service[s]
            if g >= 0:
                z = self.zone_of_node[n]
                if gzz[g][z]:
                    return False
                gzz[g][z] = 1
        return True

    def construct_greedy(self, noise, variant=0):
        """[GREEDY] Разнообразные жадные эвристики для старта."""
        p = [-1] * self.S
        cu = [0] * self.N
        ru = [0] * self.N
        c = [0] * self.N
        gzz = [[0] * self.Z for _ in range(self.G)]

        mc = max(self.service_cpu + [1])
        mr = max(self.service_ram + [1])

        if variant == 0:
            # Узкие по allowed_nodes + тяжёлые по ресурсам
            order = sorted(
                range(self.S),
                key=lambda s: (
                    len(self.allowed[s]) + noise * self.rnd.random() * 3.5,
                    -(self.service_cpu[s] / mc + self.service_ram[s] / mr) * (1.0 + noise * self.rnd.random()),
                ),
            )
        elif variant == 1:
            # Кластерный порядок: начинаем с самых "болтливых" сервисов и идём по графу потоков
            seeds = sorted(
                range(self.S),
                key=lambda s: -sum(v for _, v in self.adjacency[s]) * (1.0 + noise * self.rnd.random()),
            )
            visited = [False] * self.S
            order = []
            for start in seeds:
                if visited[start]:
                    continue
                stack = [start]
                visited[start] = True
                while stack:
                    u = stack.pop()
                    order.append(u)
                    nbrs = [t for t, _ in self.adjacency[u] if not visited[t]]
                    if noise > 0:
                        self.rnd.shuffle(nbrs)
                    for t in reversed(nbrs):
                        visited[t] = True
                        stack.append(t)
        elif variant == 2:
            # Реплики в первую очередь (критично для жёстких ограничений по зонам)
            order = sorted(
                range(self.S),
                key=lambda s: (
                    0 if self.group_of_service[s] >= 0 else 1,
                    len(self.allowed[s]) + noise * self.rnd.random() * 3.0,
                    -(self.service_cpu[s] / mc + self.service_ram[s] / mr),
                ),
            )
        else:
            # Случайная перестановка с весом степени
            order = sorted(
                range(self.S),
                key=lambda s: self.rnd.random() * (1.0 + len(self.allowed[s]) * 0.15),
            )

        scale = self.Mscale * 0.25 + 1.0
        # Удельная стоимость активации узла
        node_unit_cost = [
            self.activation_cost[m] / max(1.0, (self.node_cpu[m] / mc + self.node_ram[m] / mr))
            for m in range(self.N)
        ]

        for s in order:
            bc, bn = None, -1
            sc, sr = self.service_cpu[s], self.service_ram[s]
            g = self.group_of_service[s]

            for m in self.allowed[s]:
                if cu[m] + sc > self.node_cpu[m] or ru[m] + sr > self.node_ram[m]:
                    continue
                if g >= 0 and gzz[g][self.zone_of_node[m]]:
                    continue

                # Сетевая стоимость с уже размещёнными соседями
                f = 0.0
                for t, v in self.adjacency[s]:
                    q = p[t]
                    if q >= 0:
                        f += v * self.W[m][q]

                # Стоимость открытия узла + мягкий штраф за фрагментацию дорогого узла
                if c[m] == 0:
                    f += self.activation_cost[m]
                else:
                    f += 0.05 * node_unit_cost[m] * (sc / mc + sr / mr)

                if noise > 0:
                    f += noise * self.rnd.random() * scale

                if bc is None or f < bc:
                    bc, bn = f, m

            if bn < 0:
                return None

            p[s] = bn
            cu[bn] += sc
            ru[bn] += sr
            c[bn] += 1
            if g >= 0:
                gzz[g][self.zone_of_node[bn]] += 1

        return p

    def prepare_initial_placement(self):
        """[GREEDY] Полноценный multi-start в пределах бюджетного окна для быстрого Q1."""
        best_pos, best_cost = None, None
        # Используем весь бюджет 0.22с для поиска сильного старта до Q1
        deadline = min(now() + 0.22, 0.45)
        noise = 0.0
        variant = 0
        attempts = 0

        while now() < deadline:
            candidate = self.construct_greedy(noise, variant=variant)
            attempts += 1
            if candidate is not None:
                cost = self.placement_cost(candidate)
                if best_cost is None or cost < best_cost:
                    best_pos, best_cost = candidate, cost
                    # Сразу отдаём улучшение судье, чтобы Q1 гарантированно был высоким
                    self.emit(best_pos)
                noise = min(0.85, noise + 0.04) if attempts > 4 else 0.0
            else:
                noise = min(1.2, noise + 0.08)

            variant = (variant + 1) & 3
            if attempts % 16 == 0:
                noise = 0.0

        # Страховка для сверхжёстких тестов (stress-tests в финале)
        attempt = 0
        while best_pos is None and now() < SA_END - 1.0:
            candidate = self.construct_greedy(min(1.5, 0.05 * attempt), variant=attempt & 3)
            if candidate is not None:
                best_pos = candidate
                best_cost = self.placement_cost(candidate)
                self.emit(best_pos)
                break
            attempt += 1

        if best_pos is None:
            fallback = [self.allowed[s][0] if self.allowed[s] else 0 for s in range(self.S)]
            self.initial_placement = fallback
            self.best["pos"] = fallback[:]
            return fallback

        self.initial_placement = best_pos
        self.best["pos"] = best_pos[:]
        return best_pos

    def init_search_state(self):
        """[SEARCH] Инициализация инкрементального QUBO-состояния."""
        self.pos = [-1] * self.S
        self.on = [set() for _ in range(self.N)]
        self.zy = [0] * self.N
        self.cnt = [0] * self.N
        self.Lc = [0] * self.N
        self.Lr = [0] * self.N
        self.pen = [0.0] * self.N
        self.n_over = 0
        self.group_zone_counts = [[0] * self.Z for _ in range(self.G)]
        self.replica_conflict_count = [0]
        self.E = [0.0]

    def _node_penalty(self, n, lc, lr):
        """[MODEL] Квадратичный штраф QUBO E_CPU + E_RAM при оптимальных slack-битах u_k:
        P_res * (max(0, lc - CAP_cpu)^2 + max(0, lr - CAP_ram)^2)."""
        dc = lc - self.node_cpu[n]
        dr = lr - self.node_ram[n]
        p = self.P_resources
        return (p * dc * dc if dc > 0 else 0.0) + (p * dr * dr if dr > 0 else 0.0)

    def _refresh_pen(self, n):
        old = self.pen[n]
        new = self._node_penalty(n, self.Lc[n], self.Lr[n])
        self.pen[n] = new
        if old > 0.0:
            self.n_over -= 1
        if new > 0.0:
            self.n_over += 1

    def full_energy(self):
        """[MODEL] Полная QUBO-энергия текущего состояния."""
        e = 0.0
        for n in range(self.N):
            if self.cnt[n] > 0:
                e += self.activation_cost[n]
            e += self._node_penalty(n, self.Lc[n], self.Lr[n])

        for s, t, v in self.flow_pairs:
            n, m = self.pos[s], self.pos[t]
            if n != m:
                e += v * self.W[n][m]

        for g in range(self.G):
            for z in range(self.Z):
                k = self.group_zone_counts[g][z]
                if k > 1:
                    e += self.P_replica * (k * (k - 1) // 2)
        return e

    def load(self, p):
        """Загрузка состояния поиска из вектора размещения p."""
        Lc, Lr = self.Lc, self.Lr
        for n in range(self.N):
            self.cnt[n] = 0
            self.zy[n] = 0
            self.on[n].clear()
            Lc[n] = 0
            Lr[n] = 0
        for g in range(self.G):
            for z in range(self.Z):
                self.group_zone_counts[g][z] = 0

        for s in range(self.S):
            n = p[s]
            self.pos[s] = n
            self.cnt[n] += 1
            self.on[n].add(s)
            self.zy[n] = 1
            Lc[n] += self.service_cpu[s]
            Lr[n] += self.service_ram[s]
            g = self.group_of_service[s]
            if g >= 0:
                self.group_zone_counts[g][self.zone_of_node[n]] += 1

        vi = 0
        for g in range(self.G):
            for z in range(self.Z):
                k = self.group_zone_counts[g][z]
                vi += k * (k - 1) // 2
        self.replica_conflict_count[0] = vi

        self.n_over = 0
        for n in range(self.N):
            self.pen[n] = self._node_penalty(n, Lc[n], Lr[n])
            if self.pen[n] > 0.0:
                self.n_over += 1

        self.E[0] = self.full_energy()

    def report(self):
        """Сохранение и отправка нового рекорда (только для строго допустимых состояний)."""
        if self.n_over == 0 and self.replica_conflict_count[0] == 0:
            if self.E[0] < self.best["E"] - 1e-9:
                self.best["E"] = self.E[0]
                self.best["pos"] = self.pos[:]
                self.best["printed"] = False
                if self.output_state["count"] < 245 and now() - self.output_state["time"] > 0.025:
                    self.emit(self.best["pos"])

    def flush_best(self):
        if (
            not self.best["printed"]
            and self.output_state["count"] < 245
            and now() - self.output_state["time"] > 0.025
        ):
            self.emit(self.best["pos"])

    def _reloc_dE(self, s, m):
        """[MODEL] Точное приращение ΔE QUBO при переносе сервиса s на узел m (включая E_CPU/E_RAM)."""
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
        dE += d

        g = self.group_of_service[s]
        if g >= 0:
            zones = self.zone_of_node
            zn, zm = zones[n], zones[m]
            if zn != zm:
                gz = self.group_zone_counts[g]
                dE += self.P_replica * (gz[zm] - gz[zn] + 1)

        # Точный учёт квадратичных штрафов E_CPU и E_RAM на обоих узлах
        sc, sr = self.service_cpu[s], self.service_ram[s]
        new_pen_n = self._node_penalty(n, self.Lc[n] - sc, self.Lr[n] - sr)
        new_pen_m = self._node_penalty(m, self.Lc[m] + sc, self.Lr[m] + sr)
        dE += (new_pen_n - self.pen[n]) + (new_pen_m - self.pen[m])
        return dE

    def _swap_dE(self, a, b):
        """[MODEL] Точное приращение ΔE QUBO при обмене узлами сервисов a и b."""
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

        ca, ra = self.service_cpu[a], self.service_ram[a]
        cb, rb = self.service_cpu[b], self.service_ram[b]
        new_pen_a = self._node_penalty(na, self.Lc[na] - ca + cb, self.Lr[na] - ra + rb)
        new_pen_b = self._node_penalty(nb, self.Lc[nb] - cb + ca, self.Lr[nb] - rb + ra)
        dE += (new_pen_a - self.pen[na]) + (new_pen_b - self.pen[nb])
        return dE

    def _apply_reloc(self, s, m):
        pos, cnt, on = self.pos, self.cnt, self.on
        n = pos[s]
        if cnt[m] == 0:
            self.zy[m] = 1
        cnt[m] += 1
        cnt[n] -= 1
        if cnt[n] == 0:
            self.zy[n] = 0

        g = self.group_of_service[s]
        if g >= 0:
            zones = self.zone_of_node
            zn, zm = zones[n], zones[m]
            if zn != zm:
                gz = self.group_zone_counts[g]
                self.replica_conflict_count[0] += gz[zm] - (gz[zn] - 1)
                gz[zn] -= 1
                gz[zm] += 1

        c, r = self.service_cpu[s], self.service_ram[s]
        self.Lc[n] -= c
        self.Lr[n] -= r
        self.Lc[m] += c
        self.Lr[m] += r
        on[n].discard(s)
        on[m].add(s)
        pos[s] = m
        self._refresh_pen(n)
        self._refresh_pen(m)

    def _apply_swap(self, a, b):
        na, nb = self.pos[a], self.pos[b]
        self._apply_reloc(a, nb)
        self._apply_reloc(b, na)

    def _accept(self, dE, temperature):
        return dE <= 0.0 or self.rnd.random() < math.exp(-dE / max(temperature, 1e-12))

    def _attempt_reloc(self, s, m, temperature, allow_over=False):
        n = self.pos[s]
        if m == n:
            return False
        if not allow_over:
            if (
                self.Lc[m] + self.service_cpu[s] > self.node_cpu[m]
                or self.Lr[m] + self.service_ram[s] > self.node_ram[m]
            ):
                return False

        dE = self._reloc_dE(s, m)
        if self._accept(dE, temperature):
            self._apply_reloc(s, m)
            self.E[0] += dE
            self.report()
            return True
        return False

    def _pair_cluster_move(self, temperature, allow_over=False):
        """[SEARCH] Перенос сильно связанной пары сервисов (s, t) на один узел m."""
        if not self.flow_pairs or self.total_volume <= 0:
            return
        x = self.rnd.random() * self.total_volume
        i = bisect_right(self.cum_volume, x)
        if i >= len(self.flow_pairs):
            i = len(self.flow_pairs) - 1
        s, t, _ = self.flow_pairs[i]

        key = (s, t)
        common = self.common_allowed.get(key)
        if common is None:
            common = [m for m in self.allowed[s] if m in self.allowed_set[t]]
            self.common_allowed[key] = common
        if not common:
            return

        m = common[int(self.rnd.random() * len(common))]
        ns, nt = self.pos[s], self.pos[t]
        if ns == m and nt == m:
            return

        # Если один уже на m, переносим второй туда же
        if ns == m:
            self._attempt_reloc(t, m, temperature, allow_over=allow_over)
            return
        if nt == m:
            self._attempt_reloc(s, m, temperature, allow_over=allow_over)
            return

        # Оба переезжают на m
        add_c = self.service_cpu[s] + self.service_cpu[t]
        add_r = self.service_ram[s] + self.service_ram[t]
        if not allow_over:
            if self.Lc[m] + add_c > self.node_cpu[m] or self.Lr[m] + add_r > self.node_ram[m]:
                return

        dE1 = self._reloc_dE(s, m)
        self._apply_reloc(s, m)
        dE2 = self._reloc_dE(t, m)
        tot = dE1 + dE2
        if self._accept(tot, temperature):
            self._apply_reloc(t, m)
            self.E[0] += tot
            self.report()
        else:
            self._apply_reloc(s, ns)

    def _ejection_reloc(self, temperature):
        """[SEARCH] Выталкивающий перенос (Ejection Chain длины 2):
        s -> m, а мешающий сервис u с узла m -> k."""
        if not self.movable:
            return
        s = self.movable[int(self.rnd.random() * len(self.movable))]
        n = self.pos[s]
        cand = self.allowed[s]
        m = cand[int(self.rnd.random() * len(cand))]
        if m == n or not self.on[m]:
            return

        need_c = self.Lc[m] + self.service_cpu[s] - self.node_cpu[m]
        need_r = self.Lr[m] + self.service_ram[s] - self.node_ram[m]
        if need_c <= 0 and need_r <= 0:
            self._attempt_reloc(s, m, temperature, allow_over=False)
            return

        # Ищем сервис u на m, удаление которого освободит место для s
        victims = [
            u for u in self.on[m]
            if self.service_cpu[u] >= need_c and self.service_ram[u] >= need_r and len(self.allowed[u]) > 1
        ]
        if not victims:
            return
        u = victims[int(self.rnd.random() * len(victims))]

        # Ищем лучшую допустимую ноду k для жертвы u
        best_k, best_dE_u = -1, None
        uc, ur = self.service_cpu[u], self.service_ram[u]
        for k in self.allowed[u]:
            if k == m:
                continue
            if self.Lc[k] + uc > self.node_cpu[k] or self.Lr[k] + ur > self.node_ram[k]:
                continue
            d = self._reloc_dE(u, k)
            if best_dE_u is None or d < best_dE_u:
                best_dE_u, best_k = d, k

        if best_k < 0:
            return

        # Оцениваем суммарный сдвиг: u -> best_k, затем s -> m
        dE1 = best_dE_u
        self._apply_reloc(u, best_k)
        dE2 = self._reloc_dE(s, m)
        tot = dE1 + dE2
        if self._accept(tot, temperature):
            self._apply_reloc(s, m)
            self.E[0] += tot
            self.report()
        else:
            self._apply_reloc(u, m)

    def _guided_swap(self, temperature, allow_over=False):
        """[SEARCH] Направленный обмен: меняем сервис s с резидентом узла,
        на котором сидит сильный трафик-партнёр сервиса s."""
        if not self.movable:
            return
        s = self.movable[int(self.rnd.random() * len(self.movable))]
        n = self.pos[s]

        # С вероятностью 60% целевой узел m выбираем рядом с трафик-партнёром s
        if self.adjacency[s] and self.rnd.random() < 0.6:
            t_partner, _ = self.adjacency[s][int(self.rnd.random() * min(3, len(self.adjacency[s])))]
            m = self.pos[t_partner]
            if m == n or m not in self.allowed_set[s]:
                cand = self.allowed[s]
                m = cand[int(self.rnd.random() * len(cand))]
        else:
            cand = self.allowed[s]
            m = cand[int(self.rnd.random() * len(cand))]

        if m == n or not self.on[m]:
            return

        partners = [t for t in self.on[m] if t != s and n in self.allowed_set[t]]
        if not partners:
            return
        t2 = partners[int(self.rnd.random() * len(partners))]

        if not allow_over:
            if (
                self.Lc[m] - self.service_cpu[t2] + self.service_cpu[s] > self.node_cpu[m]
                or self.Lr[m] - self.service_ram[t2] + self.service_ram[s] > self.node_ram[m]
                or self.Lc[n] - self.service_cpu[s] + self.service_cpu[t2] > self.node_cpu[n]
                or self.Lr[n] - self.service_ram[s] + self.service_ram[t2] > self.node_ram[n]
            ):
                return

        dE = self._swap_dE(s, t2)
        if self._accept(dE, temperature):
            self._apply_swap(s, t2)
            self.E[0] += dE
            self.report()

    def _best_reloc(self, allow_over=False):
        """[SEARCH] Жадный best-move по QUBO-энергии для случайного сервиса."""
        if not self.movable:
            return
        s = self.movable[int(self.rnd.random() * len(self.movable))]
        n = self.pos[s]
        cpu, ram = self.service_cpu[s], self.service_ram[s]
        best_d, best_m = -1e-9, -1

        for m in self.allowed[s]:
            if m == n:
                continue
            if not allow_over:
                if self.Lc[m] + cpu > self.node_cpu[m] or self.Lr[m] + ram > self.node_ram[m]:
                    continue
            dE = self._reloc_dE(s, m)
            if dE < best_d:
                best_d, best_m = dE, m

        if best_m >= 0:
            self._apply_reloc(s, best_m)
            self.E[0] += best_d
            self.report()

    def _close_node(self, temperature):
        """[SEARCH] Составной ход: закрытие одного активного узла с расселением сервисов."""
        used = [k for k in range(self.N) if self.cnt[k] > 0]
        if len(used) < 2:
            return
        # Чаще пробуем закрывать дорогие или малозагруженные узлы
        used.sort(key=lambda k: self.activation_cost[k] / max(1, self.cnt[k]), reverse=True)
        n = used[int((self.rnd.random() ** 1.5) * len(used))]

        services = list(self.on[n])
        self.rnd.shuffle(services)

        moved, total, ok = [], 0.0, True
        for s in services:
            best_m, best_d = -1, None
            cpu, ram = self.service_cpu[s], self.service_ram[s]
            for m in self.allowed[s]:
                if m == n or self.cnt[m] == 0:
                    continue
                if self.Lc[m] + cpu > self.node_cpu[m] or self.Lr[m] + ram > self.node_ram[m]:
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
            for s in reversed(moved):
                self._apply_reloc(s, n)

    def _open_node(self, temperature):
        """[SEARCH] Составной ход: открытие пустого узла под связный кластер."""
        empty = [n for n in range(self.N) if self.cnt[n] == 0]
        if not empty:
            return
        # Предпочитаем дешёвые пустые узлы
        empty.sort(key=lambda n: self.activation_cost[n])
        m = empty[int((self.rnd.random() ** 1.5) * len(empty))]

        sample = [s for s in range(self.S) if m in self.allowed_set[s]]
        if not sample:
            return
        self.rnd.shuffle(sample)
        sample = sample[:45]

        cap_c, cap_r = self.node_cpu[m], self.node_ram[m]
        cost_m = self.activation_cost[m]
        anchor, anchor_score, anchor_dE = -1, None, 0.0
        for s in sample:
            if self.Lc[m] + self.service_cpu[s] > cap_c or self.Lr[m] + self.service_ram[s] > cap_r:
                continue
            dE = self._reloc_dE(s, m)
            score = dE - cost_m
            if anchor_score is None or score < anchor_score:
                anchor, anchor_score, anchor_dE = s, score, dE

        if anchor < 0:
            return

        moved = []
        old = self.pos[anchor]
        self._apply_reloc(anchor, m)
        moved.append((anchor, old))
        total = anchor_dE

        # В первую очередь проверяем соседей якоря по потокам!
        neighbors = [t for t, _ in self.adjacency[anchor] if m in self.allowed_set[t]]
        candidates = neighbors + [s for s in sample if s not in neighbors]

        for s in candidates:
            if self.pos[s] == m:
                continue
            if self.Lc[m] + self.service_cpu[s] > cap_c or self.Lr[m] + self.service_ram[s] > cap_r:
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
                self._apply_reloc(s, old_node)

    def _polish_local(self):
        """[SEARCH] Детерминированный 1-opt и 2-opt спуск по QUBO-энергии."""
        improved = True
        passes = 0
        while improved and passes < 4 and now() < SA_END:
            improved = False
            passes += 1
            order = self.movable[:]
            self.rnd.shuffle(order)
            for s in order:
                n = self.pos[s]
                cpu, ram = self.service_cpu[s], self.service_ram[s]
                best_d, best_m = -1e-9, -1
                for m in self.allowed[s]:
                    if m == n:
                        continue
                    if self.Lc[m] + cpu > self.node_cpu[m] or self.Lr[m] + ram > self.node_ram[m]:
                        continue
                    dE = self._reloc_dE(s, m)
                    if dE < best_d:
                        best_d, best_m = dE, m
                if best_m >= 0:
                    self._apply_reloc(s, best_m)
                    self.E[0] += best_d
                    self.report()
                    improved = True

    def _repair_feasibility(self):
        """[SEARCH] Восстановление строгой допустимости из слегка перегруженного QUBO-состояния."""
        steps = 0
        while (self.n_over > 0 or self.replica_conflict_count[0] > 0) and steps < 60:
            steps += 1
            # Выбираем проблемный сервис с перегруженного узла или конфликтующей реплики
            candidates = []
            for n in range(self.N):
                if self.pen[n] > 0:
                    candidates.extend(self.on[n])
            if not candidates and self.replica_conflict_count[0] > 0:
                for s in range(self.S):
                    g = self.group_of_service[s]
                    if g >= 0 and self.group_zone_counts[g][self.zone_of_node[self.pos[s]]] > 1:
                        candidates.append(s)
            if not candidates:
                break

            s = candidates[int(self.rnd.random() * len(candidates))]
            n = self.pos[s]
            best_d, best_m = None, -1
            for m in self.allowed[s]:
                if m == n:
                    continue
                dE = self._reloc_dE(s, m)
                if best_d is None or dE < best_d:
                    best_d, best_m = dE, m
            if best_m >= 0:
                self._apply_reloc(s, best_m)
                self.E[0] += best_d
                self.report()

    def _kick(self, count):
        """Возмущение с сохранением допустимости или минимальным перегрузом."""
        if not self.movable:
            return
        for _ in range(int(count)):
            if self.rnd.random() < 0.5:
                self._ejection_reloc(self.Mscale * 0.5)
            else:
                s = self.movable[int(self.rnd.random() * len(self.movable))]
                cand = self.allowed[s]
                m = cand[int(self.rnd.random() * len(cand))]
                if m != self.pos[s]:
                    self._attempt_reloc(s, m, self.Mscale * 0.4, allow_over=False)

    def _anneal_segment(self, t_end, Ts, Te, kick_count=0, reload=True, allow_over=False, cold=False):
        t_end = min(t_end, SA_END)
        if now() >= t_end:
            return 0
        if reload and self.best["pos"] is not None:
            self.load(self.best["pos"])
        if kick_count > 0:
            self._kick(kick_count)

        if not self.movable:
            return 0

        t_beg = now()
        span = max(1e-3, t_end - t_beg)
        T = Ts
        it = 0
        best_snapshot = self.best["E"]
        last_improvement = t_beg
        stagnation = 0.75 if not cold else 1.2

        rnd = self.rnd.random
        nm = len(self.movable)
        movable = self.movable
        allowed = self.allowed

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
                elif t - last_improvement > stagnation and t - t_beg > 0.3:
                    break
                self.flush_best()

            r = rnd()
            if cold:
                # Холодная фаза: точная локальная доводка (best-reloc, guided-swap, ejection, cluster)
                if r < 0.35:
                    self._best_reloc(allow_over=False)
                elif r < 0.65:
                    self._guided_swap(T, allow_over=False)
                elif r < 0.82:
                    self._ejection_reloc(T)
                elif r < 0.94:
                    self._pair_cluster_move(T, allow_over=False)
                else:
                    s = movable[int(rnd() * nm)]
                    cand = allowed[s]
                    self._attempt_reloc(s, cand[int(rnd() * len(cand))], T, allow_over=False)
            else:
                # Основной отжиг: комбинация всех операторов + контролируемый заход в перегруз
                over_flag = allow_over and (rnd() < 0.25)
                if r < 0.14:
                    self._pair_cluster_move(T, allow_over=over_flag)
                elif r < 0.30:
                    self._guided_swap(T, allow_over=over_flag)
                elif r < 0.42:
                    self._ejection_reloc(T)
                elif r < 0.50:
                    self._best_reloc(allow_over=False)
                elif r < 0.525:
                    self._close_node(T)
                elif r < 0.535:
                    self._open_node(T)
                else:
                    s = movable[int(rnd() * nm)]
                    cand = allowed[s]
                    self._attempt_reloc(s, cand[int(rnd() * len(cand))], T, allow_over=over_flag)

        if allow_over and (self.n_over > 0 or self.replica_conflict_count[0] > 0):
            self._repair_feasibility()
        self._polish_local()
        return it

    def annealing(self):
        """[SEARCH] Многофазный QUBO-отжиг с адаптивным штрафом и детерминированной доводкой."""
        self.load(self.initial_placement)
        self._polish_local()
        if self.n_over == 0 and self.replica_conflict_count[0] == 0:
            self.best["E"] = self.E[0]
            self.best["pos"] = self.pos[:]
            if not self.best["printed"]:
                self.emit(self.best["pos"])

        if not self.movable:
            return

        # Оценка начальной температуры по реальным приращениям QUBO
        deltas = []
        for _ in range(400):
            s = self.movable[int(self.rnd.random() * len(self.movable))]
            cand = self.allowed[s]
            m = cand[int(self.rnd.random() * len(cand))]
            if m == self.pos[s]:
                continue
            if self.Lc[m] + self.service_cpu[s] > self.node_cpu[m] or self.Lr[m] + self.service_ram[s] > self.node_ram[m]:
                continue
            dE = self._reloc_dE(s, m)
            if 0 < dE < self.P_replica * 0.5:
                deltas.append(dE)

        T0 = max(2.0, 0.55 * sum(deltas) / len(deltas)) if len(deltas) >= 20 else max(10.0, 0.1 * self.Mscale)
        Te = max(0.02, T0 * 0.002)

        # Фаза 1 (до 0.92с — прямо перед отсечкой Q1!): быстрый отжиг с мягким штрафом за ресурсы
        self.P_resources = max(T0 * 1.5, self.Mscale * 0.35)
        self.load(self.pos)
        self._anneal_segment(0.90, T0, Te, kick_count=0, reload=False, allow_over=True)
        self.P_resources = self.P_resources_strict
        self.load(self.pos)
        self._repair_feasibility()
        self._polish_local()
        self.flush_best()

        # Фаза 2 (до 2.85с — перед отсечкой Q3): серия перезапусков с умеренным перегрузом и ejection-холами
        heat = 0.65
        kick_frac = 0.08
        while now() < min(2.85, SA_END - 0.5):
            self.P_resources = max(T0 * 2.0, self.Mscale * 0.5)
            it = self._anneal_segment(
                now() + 0.65,
                T0 * heat,
                Te,
                kick_count=max(2, int(self.S * kick_frac)),
                reload=True,
                allow_over=True,
            )
            self.P_resources = self.P_resources_strict
            if self.best["pos"] is not None:
                self.load(self.best["pos"])
            if it == 0:
                break
            heat = max(0.25, heat * 0.92)

        # Фаза 3 (до 8.4с): глубокий отжиг со строгими штрафами и длинными траекториями
        self.P_resources = self.P_resources_strict
        while now() < SA_END - 1.1:
            it = self._anneal_segment(
                now() + 1.35,
                T0 * heat,
                Te,
                kick_count=max(2, int(self.S * kick_frac)),
                reload=True,
                allow_over=False,
            )
            if it == 0:
                break
            heat = max(0.10, heat * 0.88)
            kick_frac = max(0.03, kick_frac * 0.85)

        # Фаза 4 (финал до 9.55с): холодная локальная доводка вокруг глобального минимума
        if now() < SA_END:
            self._anneal_segment(
                SA_END,
                max(Te, T0 * 0.05),
                min(Te, 0.3),
                kick_count=0,
                reload=True,
                allow_over=False,
                cold=True,
            )
            self._polish_local()

        if self.best["pos"] is not None and not self.best["printed"]:
            self.emit(self.best["pos"])


if __name__ == "__main__":
    CloudSolver(json.load(sys.stdin))