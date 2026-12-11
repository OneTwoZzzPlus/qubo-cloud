#!/usr/bin/env python3
import itertools
import json
import math
import os
import random
import sys
import time
from bisect import bisect_right

# [INIT] Один поток BLAS в соответствии с лимитом судьи.
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'
T0_PROC = time.perf_counter()
import numpy as np

SEED = int(os.environ.get("QUBO_SEED") or os.environ.get("SOLVER_SEED") or "467335")
SA_END = 9.15
now = lambda: time.perf_counter() - T0_PROC


# Проценты в исходном порядке выбора. Операторы с нулевым весом не расходуют
# итерации. Для включения оператора добавьте _propose_<name> и задайте его вес.
MOVE_NAMES = ("flow", "swap", "best", "close", "open", "ejection",
              "three_way", "block", "close_ejection", "random")
MOVE_WEIGHTS = (
    (15, 12,  6, 2, .5, .16, .8,  0,   0, 63.54),
    (15, 12,  6, 2, .5, .24, 1.2, .16, 0, 62.90),
    (15, 12,  6, 2, .5, .32, 1.2, .24, 0, 62.74),
    (15, 12, 25, 0,  0, .16, .8,  .24, 0, 46.80),
)

class PopulationCloudSolver:
    """[INIT]
    Блочная heat-bath QUBO: one-hot биты размещения, биты активации и двоичные
    остатки CPU/RAM. Остатки и активация минимизируются аналитически; целые
    группы реплик меняются одновременно. Реплики занимают разные зоны, поэтому
    внутренние потоки группы постоянны. Адаптивные ресурсные штрафы допускают
    временные нарушения; выводятся только независимо проверенные решения.
    """

    def __init__(self, instance: dict):
        """[INIT] Инициализация и последовательный запуск исходных стадий POP01."""
        self.rnd = random.Random(SEED)
        self.best = {"E": float("inf"), "pos": None, "printed": True}
        self.output_state = {"count": 0, "time": 0.0}

        self.prepare_instance(instance)
        self.prepare_penalty()
        if self.prepare_initial_placement() is None:
            return
        self.build_qubo()
        self.init_search_state()
        self.initial_descent()
        self.annealing()

    def emit(self, placement):
        """[OUTPUT] Отдаём решение судье."""
        plt = {
            self.services[s]["id"]: self.nodes[placement[s]]["id"]
            for s in range(self.S)
        }
        print(json.dumps({"placement": plt}), flush=True)
        self.output_state["count"] += 1
        self.output_state["time"] = now()
        self.best["printed"] = True

    def prepare_instance(self, instance: dict):
        """[INPUT] Распаковочка данных (словари -> матрицы, массивы и индексы)."""

        # Ноды и сервисы
        self.nodes, self.services = instance["nodes"], instance["services"]
        self.N, self.S = len(self.nodes), len(self.services)
        self.node_index = {n["id"]: i for i, n in enumerate(self.nodes)}        # ID->index по нодам
        self.service_index = {s["id"]: i for i, s in enumerate(self.services)}  # ID->index по сервисам
        self.node_cpu = [n["cpu"] for n in self.nodes]                          # индекс ноды -> CPU
        self.node_ram = [n["ram"] for n in self.nodes]                          # индекс ноды -> RAM
        self.activation_cost = [n["activation_cost"] for n in self.nodes]       # индекс ноды -> activation_cost
        self.service_cpu = [s["cpu"] for s in self.services]                    # индекс сервиса -> CPU
        self.service_ram = [s["ram"] for s in self.services]                    # индекс сервиса -> RAM

        # индекс сервиса -> список индексов допустимых нод
        self.allowed = [[self.node_index[a] for a in s["allowed_nodes"] if a in self.node_index] for s in self.services]
        self.allowed_set = [set(a) for a in self.allowed]   # хешовая версия под in
        self.movable = [s for s in range(self.S) if len(self.allowed[s]) > 1]

        # Зоны
        self.zones_list = sorted({n["zone"] for n in self.nodes})
        self.zone_index = {z: i for i, z in enumerate(self.zones_list)}         # ID->index по зонам
        self.zone_of_node = [self.zone_index[n["zone"]] for n in self.nodes]         # индекс ноды -> индекс зоны
        self.Z = len(self.zones_list)

        # Группы реплик
        self.group_index = {}             # ID->index по группам
        self.group_of_service = []        # индекс сервиса -> индекс группы или -1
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

    def _init_domains(self):
        """[GREEDY] Внутренние данные инициализации; домены QUBO не меняются."""
        ac, ar = self.node_cpu, self.node_ram
        c, r = self.service_cpu, self.service_ram
        self._idom = [tuple(n for n in self.allowed[s] if c[s] <= ac[n]
                            and r[s] <= ar[n]) for s in range(self.S)]
        self._izmask = [sum(1 << z for z in {self.zone_of_node[n] for n in a})
                        for a in self._idom]
        self._izones = [mask.bit_count() for mask in self._izmask]
        ca = max(1, sum(ac) / max(1, self.N))
        ra = max(1, sum(ar) / max(1, self.N))
        self._isize = [c[s] / ca + r[s] / ra for s in range(self.S)]
        self._ideg = [sum(abs(v) for _, v in a) for a in self.adjacency]
        self._igroups = [[] for _ in range(self.G)]
        for s, g in enumerate(self.group_of_service):
            if g >= 0:
                self._igroups[g].append(s)

    def _initial_valid(self, p):
        """[GREEDY] Проверка допустимости полного размещения."""
        if p is None or len(p) != self.S:
            return False
        c, r = [0] * self.N, [0] * self.N
        masks = [0] * self.G
        for s, n in enumerate(p):
            if n not in self.allowed_set[s]:
                return False
            c[n] += self.service_cpu[s]
            r[n] += self.service_ram[s]
            if c[n] > self.node_cpu[n] or r[n] > self.node_ram[n]:
                return False
            g = self.group_of_service[s]
            if g >= 0:
                b = 1 << self.zone_of_node[n]
                if masks[g] & b:
                    return False
                masks[g] |= b
        return True

    def construct_greedy(self, noise, variant=0):
        """[GREEDY] Портфель с учётом стоимости: ограниченный порядок, фронт потоков или упаковка."""
        p = [-1] * self.S
        c, r = self.node_cpu[:], self.node_ram[:]
        counts = [0] * self.N
        masks = [0] * self.G
        dom, size, deg = self._idom, self._isize, self._ideg
        cpu, ram, zone, group = self.service_cpu, self.service_ram, self.zone_of_node, self.group_of_service
        rnd = self.rnd.random
        # Масштаб стоимости отдельного сервиса, а не самого дорогого сервиса экземпляра.
        typical = max(1, (sum(self.activation_cost) + self.total_volume * max(abs(self.same), abs(self.cross))) / max(1, self.S))
        dmax = max(deg, default=1) or 1
        frontier = [0] * self.S
        jitter = [rnd() for _ in range(self.S)]
        order = list(range(self.S))
        mode = variant % 4
        # Приоритет сервисам с единственным назначением; резервируем дефицитные зоны реплик.
        def priority(s):
            g = group[s]
            z = self._izones[s] if g >= 0 else self.N + 1
            scarcity = len(dom[s]) / max(1, self.N)
            if mode == 0:
                k = -2 * scarcity + size[s] + deg[s] / dmax
            elif mode == 1:
                k = -scarcity + .3 * size[s] + 3 * deg[s] / dmax
            elif mode == 2:
                k = -2 * scarcity + 2.5 * size[s]
            else:
                k = -3 * scarcity + .7 * size[s] + deg[s] / dmax
            if g >= 0:
                k += len(self._igroups[g]) / max(1, z)
            return k + noise * jitter[s]
        pri = [priority(s) for s in order]
        order.sort(key=lambda s: (len(dom[s]) != 1, -pri[s]))
        # Давление упаковки слабее при свободных ресурсах и сильнее при дефиците.
        util = max(sum(cpu) / max(1, sum(c)), sum(ram) / max(1, sum(r)))
        pressure = (max(0., util - .55) * typical * (1.5 if mode == 2 else .5))
        for i in range(self.S):
            if mode == 1 and len(dom[order[i]]) != 1:
                j = max(range(i, self.S), key=lambda j: pri[order[j]] + 2 * frontier[order[j]] / dmax)
                order[i], order[j] = order[j], order[i]
            s = order[i]
            g = group[s]
            cs, rs = cpu[s], ram[s]
            used_mask = masks[g] if g >= 0 else 0
            # Кэшируем потоки размещённых соседей по нодам и зонам.
            nf, zf = {}, {}
            for t, v in self.adjacency[s]:
                q = p[t]
                if q >= 0:
                    nf[q] = nf.get(q, 0) + v
                    z = zone[q]
                    zf[z] = zf.get(z, 0) + v
            best, bn = float('inf'), -1
            for n in dom[s]:
                if c[n] < cs or r[n] < rs or used_mask & (1 << zone[n]):
                    continue
                if g >= 0:
                    # Не занимаем последнюю доступную зону другой ещё не размещённой реплики.
                    taken = used_mask | (1 << zone[n])
                    if any(t != s and p[t] < 0 and not (self._izmask[t] & ~taken)
                           for t in self._igroups[g]):
                        continue
                # Опущенное слагаемое cross*sum(volume) одинаково для всех нод-кандидатов.
                f = (self.same - self.cross) * zf.get(zone[n], 0) - self.same * nf.get(n, 0)
                if not counts[n]:
                    # Амортизированная активация способствует выбору полезных крупных нод;
                    # в портфеле есть также консервативный вариант с полной стоимостью.
                    opening = self.activation_cost[n]
                    if mode != 0:
                        fill = max(cs / max(1, c[n]), rs / max(1, r[n]))
                        opening *= .25 + .75 * fill
                    f += opening
                if pressure:
                    # Защищаем дефицитный ресурс; сочетаем нагрузки с высоким CPU и RAM.
                    fc = (c[n] - cs) / max(1, self.node_cpu[n])
                    fr = (r[n] - rs) / max(1, self.node_ram[n])
                    f += pressure * (abs(fc - fr) + (.2 * (fc + fr) if mode == 2 else 0))
                if noise:
                    f += noise * typical * rnd()
                if f < best:
                    best, bn = f, n
            if bn < 0:
                return None
            p[s] = bn
            c[bn] -= cs
            r[bn] -= rs
            counts[bn] += 1
            if g >= 0:
                masks[g] |= 1 << zone[bn]
            for t, v in self.adjacency[s]:
                if p[t] < 0:
                    frontier[t] += abs(v)
        return p

    def _exact_slack_start(self, deadline):
        """[GREEDY] Ограниченный поиск точного покрытия при полном исчерпании CPU и RAM.
        Генерация наборов через индекс суммы последней пары; битовый Algorithm X
        с первичными ограничениями нод/сервисов и вторичными ограничениями группа–зона.
        """
        if (sum(self.service_cpu)!=sum(self.node_cpu) or sum(self.service_ram)!=sum(self.node_ram)
                or self.S>85 or self.N>24 or any(c<=0 or r<=0 for c,r in zip(self.service_cpu,self.service_ram))):
            return None
        cpu,ram,group,zone=self.service_cpu,self.service_ram,self.group_of_service,self.zone_of_node
        rows=[];ticks=0;limit=18000
        def node_packs(n):
            nonlocal ticks
            if now()>=deadline:return None
            order=sorted((s for s,a in enumerate(self._idom) if n in a),key=lambda s:(-cpu[s],-ram[s]))
            C=[cpu[s] for s in order];R=[ram[s] for s in order]
            B=[1<<s for s in order];G=[0 if group[s]<0 else 1<<(group[s]*self.Z+zone[n]) for s in order]
            k=len(order);pairs={};singles={}
            if not k:return None
            for i in range(k):
                singles.setdefault((C[i],R[i]),[]).append(i)
                for j in range(i+1,k):
                    if G[i]&G[j]:continue
                    c,r=C[i]+C[j],R[i]+R[j]
                    if c<=self.node_cpu[n] and r<=self.node_ram[n]:
                        pairs.setdefault((c,r),[]).append((i,B[i]|B[j],G[i]|G[j]))
            mn_c,mn_r=min(C),min(R);packs=[];aborted=False
            def enum(i,c,r,mask,gm):
                nonlocal ticks,aborted
                ticks+=1
                if not(ticks&255) and now()>=deadline:aborted=True;return
                if not mask:
                    for j in singles.get((c,r),()):
                        packs.append((B[j],G[j]))
                for j,b,g in pairs.get((c,r),()):
                    if j>=i and not gm&g:packs.append((mask|b,gm|g))
                if len(packs)>limit:aborted=True;return
                if c<3*mn_c or r<3*mn_r:return
                for j in range(i,k-2):
                    if C[j]>c-2*mn_c or R[j]>r-2*mn_r or gm&G[j]:continue
                    # Рекурсивно строим наборы минимум из трёх сервисов;
                    # на следующих уровнях достаточно ветки поиска последней пары.
                    enum(j+1,c-C[j],r-R[j],mask|B[j],gm|G[j])
                    if aborted:return
            # Одиночные сервисы только в корне, пары на каждом префиксе: каждый набор
            # генерируется ровно один раз, в порядке возрастания индексов.
            if self.node_cpu[n]==0 and self.node_ram[n]==0:packs=[(0,0)]
            else:enum(0,self.node_cpu[n],self.node_ram[n],0,0)
            enum=None
            if aborted or not packs:return None
            return packs

        for n in range(self.N):
            packs=node_packs(n)
            if packs is None:return None
            self.rnd.shuffle(packs)
            rows.extend((n,mask,gm) for mask,gm in packs)
            if len(rows)>60000:return None
        # Битовые множества инцидентности: первичные (ноды, сервисы), вторичные (группа, зона).
        primary=[0]*(self.N+self.S);secondary={};rowkeys=[]
        for i,(n,mask,gm) in enumerate(rows):
            bit=1<<i;keys=[n];b=mask;gkeys=[]
            while b:
                x=b&-b;b-=x;keys.append(self.N+x.bit_length()-1)
            for k in keys:primary[k]|=bit
            b=gm
            while b:
                x=b&-b;b-=x;secondary[x]=secondary.get(x,0)|bit;gkeys.append(x)
            rowkeys.append((keys,gkeys))
            if not(i&255) and now()>=deadline:return None
        chosen=[];visits=0
        def cover(active,uncovered):
            nonlocal visits
            visits+=1
            if not uncovered:return True
            if now()>=deadline:return False
            best=0;bc=len(rows)+1;b=uncovered
            while b:
                x=b&-b;b-=x;k=x.bit_length()-1
                cand=primary[k]&active;nc=cand.bit_count()
                if not nc:return False
                if nc<bc:best,bc=cand,nc
                if bc==1:break
            while best:
                x=best&-best;best-=x;i=x.bit_length()-1
                keys,gkeys=rowkeys[i];conflicts=0;done=0
                for k in keys:conflicts|=primary[k];done|=1<<k
                for k in gkeys:conflicts|=secondary[k]
                chosen.append(i)
                if cover(active&~conflicts,uncovered&~done):return True
                chosen.pop()
                if now()>=deadline:return False
            return False
        ok=cover((1<<len(rows))-1,(1<<len(primary))-1);cover=None
        if not ok:return None
        p=[-1]*self.S
        for i in chosen:
            n,mask,_=rows[i]
            while mask:
                bit=mask&-mask;mask-=bit;p[bit.bit_length()-1]=n
        return p if self._initial_valid(p) else None

    def _feasibility_start(self, deadline):
        """[GREEDY] Отдельный min-conflicts поиск на полных назначениях.
        Нет вывода и состояния отжига, пока не выполнены все три жёстких ограничения.
        """
        dom, cpu, ram = self._idom, self.service_cpu, self.service_ram
        ac, ar, zone, group = self.node_cpu, self.node_ram, self.zone_of_node, self.group_of_service
        rnd = self.rnd
        if any(not a for a in dom):
            return None
        # Нормируем перегрузку типичным запросом сервиса, а не стоимостью.
        wc = self.S / max(1, sum(cpu))
        wr = self.S / max(1, sum(ram))
        def pen(n, c, r):
            x, y = max(0, c - ac[n]) * wc, max(0, r - ar[n]) * wr
            return x + y + .25 * (x*x + y*y)
        best_p, best_v = None, float('inf')
        restart = 0
        while now() < deadline:
            p = [-1] * self.S
            lc, lr = [0]*self.N, [0]*self.N
            on = [set() for _ in range(self.N)]
            gz = [[0]*self.Z for _ in range(self.G)]
            def put(s, n, p=p, lc=lc, lr=lr, on=on, gz=gz):
                a = p[s]; g = group[s]
                if a >= 0:
                    lc[a] -= cpu[s]; lr[a] -= ram[s]; on[a].remove(s)
                    if g >= 0: gz[g][zone[a]] -= 1
                p[s] = n; on[n].add(s); lc[n] += cpu[s]; lr[n] += ram[s]
                if g >= 0: gz[g][zone[n]] += 1
            # Стартуем со сбалансированной полной упаковки или возмущаем лучшее почти допустимое состояние.
            if best_p is not None and restart % 3:
                for s,n in enumerate(best_p): put(s,n)
                for s in rnd.sample(range(self.S), min(self.S, max(2, self.S//12))):
                    put(s, rnd.choice(dom[s]))
            else:
                order = sorted(range(self.S), key=lambda s: (len(dom[s]) != 1,
                    len(dom[s]) / max(1,self.N) - self._isize[s] - (1 if group[s]>=0 else 0) + rnd.random()*.4))
                for s in order:
                    g=group[s]; cs,rs=cpu[s],ram[s]
                    n=min(dom[s], key=lambda n: pen(n,lc[n]+cs,lr[n]+rs)-pen(n,lc[n],lr[n])
                        + (2*gz[g][zone[n]] if g>=0 else 0)
                        + .1*abs((lc[n]+cs)/max(1,ac[n])-(lr[n]+rs)/max(1,ar[n])) + rnd.random()*.15)
                    put(s,n)
            tabu = [-1]*self.S; until=[0]*self.S
            stale=0; local_best=float('inf')
            for it in range(max(500, 35*self.S)):
                if not (it & 15) and now() >= deadline: return None
                badn = [n for n in range(self.N) if lc[n]>ac[n] or lr[n]>ar[n]]
                badg = [(g,z) for g,row in enumerate(gz) for z,k in enumerate(row) if k>1]
                if not badn and not badg:
                    return p if self._initial_valid(p) else None
                value = sum(pen(n,lc[n],lr[n]) for n in badn) + 2*sum(gz[g][z]*(gz[g][z]-1)//2 for g,z in badg)
                if value < best_v - 1e-10:
                    best_v, best_p = value, p[:]
                if value < local_best - 1e-10:
                    local_best=value;stale=0
                else: stale+=1
                if stale>max(180, 5*self.S): break
                bad=[]
                if badn:
                    n=rnd.choice(badn);bad.extend(s for s in on[n] if len(dom[s])>1)
                if badg:
                    g,z=rnd.choice(badg);bad.extend(s for s in self._igroups[g] if zone[p[s]]==z and len(dom[s])>1)
                if not bad: break
                s=rnd.choice(bad); a=p[s]; cs,rs=cpu[s],ram[s]; g=group[s]; za=zone[a]
                pa=pen(a,lc[a],lr[a]); chosen=None; bd=float('inf')
                # Перенос и обмен двух сервисов, включая промежуточные перегрузки.
                for b in dom[s]:
                    if b==a: continue
                    zb=zone[b]; pb=pen(b,lc[b],lr[b]); samezone=za==zb
                    gd=0 if g<0 or samezone else 2*(gz[g][zb]-gz[g][za]+1)
                    d=pen(a,lc[a]-cs,lr[a]-rs)+pen(b,lc[b]+cs,lr[b]+rs)-pa-pb+gd
                    if (b!=tabu[s] or it>=until[s] or value+d<best_v-1e-9) and d<bd:
                        bd=d;chosen=(b,-1)
                    # Обмены устраняют перегрузки без необходимости свободного места для переноса.
                    if len(on[b])>12: others=rnd.sample(tuple(on[b]),12)
                    else: others=on[b]
                    for t in others:
                        if a not in dom[t]: continue
                        ct,rt=cpu[t],ram[t]; h=group[t]
                        dd=pen(a,lc[a]-cs+ct,lr[a]-rs+rt)+pen(b,lc[b]+cs-ct,lr[b]+rs-rt)-pa-pb
                        if not samezone and g!=h:
                            dd+=gd
                            if h>=0: dd+=2*(gz[h][za]-gz[h][zb]+1)
                        if (b==tabu[s] and it<until[s] or a==tabu[t] and it<until[t]) and value+dd>=best_v-1e-9:continue
                        if dd<bd:bd=dd;chosen=(b,t)
                if chosen is None:break
                b,t=chosen
                put(s,b);tabu[s]=a;until[s]=it+rnd.randrange(5,13)
                if t>=0:put(t,a);tabu[t]=b;until[t]=it+rnd.randrange(5,13)
            if self._initial_valid(p):return p
            restart+=1
        return None

    def prepare_initial_placement(self):
        """[GREEDY] Сразу выводим ответ, затем используем ограниченный бюджет для улучшения стартов."""
        self._init_domains()
        best, cost = None, float('inf')
        self.greedy_pool=[]
        deadline = min(now() + .10, .20, SA_END - .05)
        def consider(p):
            nonlocal best,cost
            if self._initial_valid(p):
                v=self.placement_cost(p)
                self.greedy_pool.append((v,p[:]))
                if v < cost:
                    best,cost=p,v
                    self.emit(p)
        attempt=0
        while now()<deadline and attempt<64:
            # Четыре различных детерминированных старта, затем старты с шумом.
            noise=0 if attempt<4 else (.08,.20,.45,.8)[(attempt//4)%4]
            consider(self.construct_greedy(noise,attempt))
            attempt+=1
        if best is None:
            consider(self._exact_slack_start(min(SA_END-.10, max(now()+.5, 1.0))))
        if best is None:
            consider(self._feasibility_start(min(SA_END-.10, max(now()+.5, 1.1))))
        if best is None:
            # Другой стохастический процесс вместо тысяч одинаковых жадных запусков.
            consider(self._feasibility_start(SA_END-.10))
        if best is None:
            return None
        self.initial_placement=best
        self.best['pos']=best[:]
        return best

    def initial_descent(self):
        """[COLD] Строго нисходящая доводка по QUBO перед исходным расписанием SA."""
        self.load(self.initial_placement)
        self.best['E']=self.E[0]
        self.best['pos']=self.pos[:]
        if not self.movable:return
        deadline=min(.42, now()+.17, SA_END-.05)
        if now()>=deadline:return
        # Используем существующие операторы; принимаем только строгие улучшения, без тепловых ходов.
        moves=(self._propose_best,self._propose_swap,self._propose_flow,
               self._propose_best,self._propose_close,self._propose_three_way,
               self._propose_best,self._propose_block,self._propose_ejection)
        i=0; last=now(); record=self.best['E']
        while now()<deadline:
            if not(i&31):
                if self.best['E']<record-1e-9:record=self.best['E'];last=now()
                elif now()-last>.045:break
            fn=moves[i%len(moves)];i+=1
            if fn==self._propose_flow and not self.flow_pairs:continue
            p=fn()
            if p is not None and p[0]<-1e-9:self._commit(p)
        self.initial_placement=self.best['pos'][:]
        if not self.best['printed'] and self.output_state['count']<240:
            self.emit(self.initial_placement)

    def build_qubo(self):
        """[MODEL] Неявная QUBO: коэффициенты потоков хранятся в volume и W.
        Назначение one-hot, y и slack минимизированы аналитически. Состав
        модели и вычисление ΔE не меняются; матрица Q не материализуется.
        """
        members = {}
        for s, g in enumerate(self.group_of_service):
            if g >= 0:
                members.setdefault(g, []).append(s)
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
        """[MODEL] Точная энергия QUBO на one-hot с оптимальными y и slack."""
        return (self.placement_cost(self.pos)
                + self.P_replica * self.replica_conflict_count[0]
                + sum(self._node_penalty(n, self.Lc[n], self.Lr[n]) for n in range(self.N)))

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
        # Неизменяемые данные выбора (синхронизация динамического состояния не нужна).
        self._choices = [(a, len(a), c, r) for a, c, r in
                         zip(self.allowed, self.service_cpu, self.service_ram)]
        self._nm = len(self.movable)
        self._rnd = self.rnd.random
        # Целочисленное суммирование быстрее и точно эквивалентно прежнему
        # суммированию с плавающей точкой, если промежуточные суммы помещаются в 53 бита.
        integer_flows = (type(self.same) is int and type(self.cross) is int
                         and all(type(v) is int for v in self.volume.values()))
        self._flow_zero = (0 if integer_flows and
                           2 * self.total_volume * (abs(self.same) + abs(self.cross)) <= 2**53
                           else 0.0)
        # Ограниченный кэш разностей W[m][q] - W[n][q], вычисляемых один раз.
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
            # Поиск начинается в допустимом по ресурсам состоянии; сохраняем точный диагностический расчёт
            # для переноса из загруженного вручную перегруженного состояния.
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
        """[SEARCH] Плоский план (dE, s, m, ...). Итог проверен, сервисы уникальны.
        Фиксируются только принятые ходы, без промежуточного отчёта. Начало и конец
        каждого хода допустимы по ресурсам. Циклические ходы могут временно
        превышать ресурсы внутри commit, но не на его границах.
        """
        apply = self._apply_reloc
        apply(move[1], move[2])
        if len(move) > 3:
            for i in range(3, len(move), 2):
                apply(move[i], move[i + 1])
        self.E[0] += move[0]
        self.report()

    def _virtual_reloc(self, state, s, m):
        """[SEARCH] Обновляем только пять временных структур CLOSE/OPEN.
        Рабочие множества, y-биты, энергия, best и кэши ресурсов не затрагиваются.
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
        """[SEARCH] Случайный перенос одного сервиса; вызывается только при непустом movable."""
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
        """[SEARCH] Исходное принудительное случайное возмущение через тот же commit."""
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
        """[SEARCH] Тот же жадный порядок выселения; суммируем точные последовательные ΔE."""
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

        # Временные массивы используются только составным ходом.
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
        """[SEARCH] Предложение обмена двух сервисов."""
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

    def _plan_move(self, plan):
        """[SEARCH] Строгая проверка итоговой допустимости и точное ΔE QUBO; плоский план.
        Предусловие: рабочее состояние допустимо по ресурсам (инвариант SA).
        План содержит различные сервисы, каждый со своим конечным назначением.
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
        # Каждую изменённую пару потоков считаем один раз, включая пары внутри плана.
        # Слагаемые one-hot назначения и связи сокращаются; ресурсные штрафы нулевые.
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
        """[SEARCH] Обмен двух сервисов на A с одним на B; не более трёх проб."""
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
            # Проверяем принимающий одиночный сервис по ОБОИМ изменениям ресурсов.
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
        """[SEARCH] Ограниченный список ранжированных назначений. Предпочитаем прямые размещения вытесняемых сервисов."""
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
            # Только ранжирование: точная энергия вычисляется после построения всей цепочки.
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
        """[SEARCH] Применяем корневой ход к временному состоянию, устраняем дефициты ограниченным DFS.
        При успехе сохраняем временные изменения, при неудаче восстанавливаем состояние и план.
        Уже запланированные сервисы неизменяемы. Глобальное состояние только для чтения.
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
            # Перегрузка возможна только в ноде назначения из плана.
            bad = -1
            for k in plan.values():
                if lc[k] > ac[k] or lr[k] > ar[k]:
                    bad = k
                    break
            blockers = None
            if bad >= 0:
                dc, dr = max(0, lc[bad] - ac[bad]), max(0, lr[bad] - ar[bad])
                blockers = [t for t in self.on[bad] if t not in plan and len(self.allowed[t]) > 1]
                # Сначала покрываем оба дефицита; дорогая нормировка не нужна.
                blockers.sort(key=lambda t: ((cpu[t] >= dc) + (ram[t] >= dr),
                              min(cpu[t], dc) * max(1, dr) + min(ram[t], dr) * max(1, dc),
                              len(self.allowed[t])), reverse=True)
            else:
                # При исходном состоянии без конфликтов конфликт возможен только в зонах
                # назначения из плана; иначе проверяем все группы (редкое горячее состояние).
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
                        # t выше — входящая реплика; её соседи —
                        # остальные сервисы той же группы.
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
        visit = None  # разрываем цикл рекурсивного замыкания; сразу освобождаем временные данные
        return result

    def _propose_ejection(self):
        """[SEARCH] Заблокированный ресурсами корневой ход, 2–4 переноса; обычные обмены исключены."""
        if not self._nm or self.n_over:
            return None
        deadline = min(SA_END, now() + 0.0007)
        rnd = self._rnd
        # В половине случаев корневой ход направлен по потоку, иначе случаен.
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
        # Дешёвая цепочка A->B->C без копирования временного состояния и рекурсии.
        # A->B->A — обычный SWAP, намеренно исключённый здесь.
        # Пробуем только первый заблокированный корневой ход и максимум два мешающих сервиса.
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
        # В маленькой окрестности длинная неудачная цепочка дороже, чем попытка
        # с другим корнем на следующей итерации. Сохраняем все четыре глубины.
        plan, budget = {}, [10 if self.S <= 12 else 20]
        for m in targets:
            if self._repair_chain(plan, state, s, m, 4, budget, deadline,
                                  min_extra=1, avoid_swap=True):
                return self._plan_move(plan)
            if budget[0] <= 0 or now() >= deadline:
                break
        return None

    def _select_block(self):
        """[SEARCH] Постепенно расширяем малую окрестность потоков, нод и реплик."""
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
        """[SEARCH] Инкрементальная стоимость в ограниченном DFS; точная проверка плана ОДИН раз.
        Внешние потоки кэшируются по сервису и назначению; внутренние пары, активация
        и допустимость реплик учитываются при построении назначений.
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
        # Ранжируем ноды по внешним потокам и дробной оценке активации.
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
        # Корректная нижняя граница при неотрицательных стоимостях. Отрицательные входы её отключают.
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
        dfs = None  # не удерживаем временные буферы до циклической сборки мусора
        if best is None:
            return None
        move = self._plan_move({s: m for s, m in zip(order, best) if m != pos[s]})
        return move if move is not None and move[0] < -1e-9 else None

    def _propose_block(self):
        """[SEARCH] Выбор и локальная переоптимизация блока сервисов."""
        deadline = min(SA_END, now() + 0.001)
        return self._search_block(self._select_block(), deadline)

    def _close_ejection_from(self, n, deadline):
        """[SEARCH] Выселяем n на ранее активные ноды с общим ограниченным DFS восстановления."""
        if self.n_over or not self.cnt[n] or self.cnt[n] > 12:
            return None
        destinations = {m for m in range(self.N) if m != n and self.cnt[m]}
        if not destinations:
            return None
        # Необходимые проверки суммарных ресурсов и допустимых нод до копирования.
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
                continue  # исправление репликации могло уже выселить этот корневой сервис
            if budget[0] <= 0 or now() >= deadline:
                return None
            for m in self._chain_targets(s, state, destinations):
                if self._repair_chain(plan, state, s, m, len(plan) + 4, budget,
                                      deadline, destinations):
                    break
            else:
                return None
        if state[1][n] or len(plan) <= len(roots):
            return None  # обычный CLOSE уже обрабатывает выселение без вытеснений
        return self._plan_move(plan)

    def _propose_close_ejection(self):
        """[SEARCH] Предложение закрытия ноды с вытеснениями."""
        deadline = min(SA_END, now() + 0.0015)
        # Выбираем среди слабо загруженных активных нод; сохраняем случайность вместо
        # постоянных попыток одного и того же невозможного выселения.
        candidates = [n for n in range(self.N) if 0 < self.cnt[n] <= 12]
        if not candidates:
            return None
        sample = self.rnd.sample(candidates, min(3, len(candidates)))
        n = min(sample, key=lambda m: self.cnt[m] / max(1, self.activation_cost[m]))
        return self._close_ejection_from(n, deadline)

    def _compile_schedule(self):
        """[SEARCH] Четыре CDF; отключённые операторы не ищутся и не вызываются."""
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
                    continue  # вес переносится в RANDOM ниже
                if name == "random":
                    continue  # RANDOM занимает хвост, включая отсутствующий FLOW
                total += weight / 100
                limits.append(total)
                moves.append(method)
            # Нулевой вес RANDOM не должен получать хвост из-за округления.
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

    def _annealing_base(self):
        """[SEARCH] Исходные фазы отжига BASE; резервная ветка POP01."""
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

    def _repack_pair(self, a, b, cache):
        """[MODEL][SEARCH] Условная QUBO двух узлов, до 14 бинарных переменных.
        Бит 0 назначает сервис на a, бит 1 — на b. Сервисы вне блока фиксированы.
        Перебираем назначения с учётом CPU, RAM, доменов и реплик; затем
        оцениваем точную условную энергию потоков и активации.
        """
        if a == b or not (self.cnt[a] or self.cnt[b]):
            return None
        pos = self.pos
        zone = self.zone_of_node
        za, zb = zone[a], zone[b]
        if self.replica_conflict_count[0] or self.n_over:
            return None
        choices = [s for s in sorted(self.on[a] | self.on[b])
                   if a in self.allowed_set[s] and b in self.allowed_set[s]]
        if len(choices) > 14:
            choices = self.rnd.sample(choices, 14)
        k = len(choices)
        if k < 2:
            return None
        idx = {s: i for i, s in enumerate(choices)}
        if k not in cache:
            masks = np.arange(1 << k, dtype=np.uint32)
            bits = ((masks[:, None] >> np.arange(k, dtype=np.uint32)) & 1).astype(float)
            cache[k] = (masks, bits)
        masks, bits = cache[k]
        cpu = np.array([self.service_cpu[s] for s in choices], dtype=float)
        ram = np.array([self.service_ram[s] for s in choices], dtype=float)
        old = np.array([pos[s] == b for s in choices], dtype=bool)
        fc_b = self.Lc[b] - cpu[old].sum()
        fr_b = self.Lr[b] - ram[old].sum()
        fc_a = self.Lc[a] - cpu[~old].sum()
        fr_a = self.Lr[a] - ram[~old].sum()
        cb, rb = bits @ cpu, bits @ ram
        valid = ((cb + fc_b <= self.node_cpu[b]) & (cpu.sum() - cb + fc_a <= self.node_cpu[a])
                 & (rb + fr_b <= self.node_ram[b]) & (ram.sum() - rb + fr_a <= self.node_ram[a]))
        # Разделение реплик: фиксированные соседи исключают одну из зон,
        # две свободные реплики одной группы должны получить разные биты.
        linear = np.zeros(k)
        internal = []
        W = self.W
        for i, s in enumerate(choices):
            for t in self.replica_neighbors[s]:
                j = idx.get(t)
                if j is not None:
                    if j > i:
                        if za == zb:
                            return None
                        valid &= bits[:, i] != bits[:, j]
                else:
                    zz = zone[pos[t]]
                    if zz == za:
                        valid &= bits[:, i] == 1
                    if zz == zb:
                        valid &= bits[:, i] == 0
            for t, v in self.adjacency[s]:
                j = idx.get(t)
                if j is None:
                    linear[i] += v * (W[b][pos[t]] - W[a][pos[t]])
                elif j > i:
                    internal.append((i, j, v * W[a][b]))
        ids = np.flatnonzero(valid)
        if len(ids) <= 1:
            return None
        X = bits[ids]
        val = X @ linear
        for i, j, weight in internal:
            val += weight * (X[:, i] != X[:, j])
        # y аналитически определяется числом сервисов на узле.
        if self.cnt[a] == int((~old).sum()):
            val += self.activation_cost[a] * (masks[ids] != (1 << k) - 1)
        if self.cnt[b] == int(old.sum()):
            val += self.activation_cost[b] * (masks[ids] != 0)
        best_bits = X[int(val.argmin())]
        plan = {s: b if bit else a for s, bit in zip(choices, best_bits)
                if pos[s] != (b if bit else a)}
        move = self._plan_move(plan)
        return move if move is not None and move[0] < -1e-9 else None

    def _repack_descent(self, deadline):
        """[COLD] Точные блочные улучшения: связанные и случайные пары узлов."""
        if self.N < 2 or now() >= deadline:
            return
        self.load(self.best['pos'])
        cache = {}
        missed = 0
        while now() < deadline:
            if self.total_volume > 0 and self.rnd.random() < .65:
                i = min(len(self.flow_pairs)-1, bisect_right(self.cum_volume, self.rnd.random()*self.total_volume))
                s, t, _ = self.flow_pairs[i]
                a, b = self.pos[s], self.pos[t]
                if a == b:
                    b = self.rnd.randrange(self.N)
            else:
                a, b = self.rnd.sample(range(self.N), 2)
            move = self._repack_pair(a, b, cache)
            if move is not None:
                self._commit(move)
                missed = 0
            else:
                missed += 1
            if missed >= max(24, self.N * 3):
                break

    def annealing(self):
        """[POPULATION] Блочный heat-bath поиск POP01 с сохранённым ранним SA и резервными ветками."""
        if self.S < 12 or self.S > 400 or self.N > 70 or (not self.movable):
            return self._annealing_base()

        # Ранний сегмент исходного SA.
        self.move_schedule = self._compile_schedule()
        self._anneal_segment(self.movable, min(0.78, SA_END - 0.2), max(5.0, self.Mscale * 0.035), 0.1, phase=0)

        # Исходные настройки переменных окружения для потоков NumPy.
        os.environ['OPENBLAS_NUM_THREADS'] = '1'
        os.environ['OMP_NUM_THREADS'] = '1'
        os.environ['MKL_NUM_THREADS'] = '1'

        # Матрицы модели и размер популяции.
        rng = np.random.default_rng(SEED)
        S, N, Z = (self.S, self.N, self.Z)
        B = 128
        ii = np.arange(B)
        V = np.zeros((S, S))
        W = np.array(self.W, dtype=float)
        z = np.array(self.zone_of_node)
        C = np.array(self.service_cpu, dtype=float)
        R = np.array(self.service_ram, dtype=float)
        NC = np.array(self.node_cpu, dtype=float)
        NR = np.array(self.node_ram, dtype=float)
        A = np.array(self.activation_cost, dtype=float)
        for s, t, v in self.flow_pairs:
            V[s, t] = V[t, s] = v
        ns = [np.flatnonzero(V[:, s]) for s in range(S)]
        allowed = np.zeros((S, N), bool)
        for s, a in enumerate(self._idom):
            allowed[s, list(a)] = True

        # Блоки отдельных сервисов и групп реплик.
        groups = [[] for _ in range(self.G)]
        singles = []
        for s, g in enumerate(self.group_of_service):
            if g >= 0:
                groups[g].append(s)
            else:
                singles.append(s)
        blocks = []
        zmask = z[None, :] == np.arange(Z)[:, None]
        for ss in groups + [[s] for s in singles]:
            if not ss:
                continue
            zd = [np.flatnonzero([np.any(allowed[s] & m) for m in zmask]) for s in ss]
            if math.prod(map(len, zd)) > 20000:
                return self._annealing_base()
            opts = np.array([p for p in itertools.product(*zd) if len(set(p)) == len(p)], dtype=int)
            if not len(opts):
                return self._annealing_base()
            blocks.append((np.array(ss), opts))

        # Популяция из лидера и уникальных жадных стартов.
        P = np.tile(self.best['pos'], (B, 1))
        starts = []
        seen = set()
        for v, p in sorted(self.greedy_pool, key=lambda x: x[0]):
            key = tuple(p)
            if key not in seen:
                seen.add(key)
                starts.append(p)
        for k in range(1, B):
            if k % 3 and starts:
                P[k] = starts[k // 3 % len(starts)]

        # Восстановление загрузок, счётчиков и условных потоковых энергий.
        def state():
            """[POPULATION] Пересчёт загрузок, счётчиков и потоковой энергии."""
            lc = np.zeros((B, N))
            lr = lc.copy()
            cnt = lc.copy()
            np.add.at(lc, (ii[:, None], P), C)
            np.add.at(lr, (ii[:, None], P), R)
            np.add.at(cnt, (ii[:, None], P), 1)
            F = np.einsum('st,btn->bsn', V, W[P], optimize=True)
            return (lc, lr, cnt, F)
        lc, lr, cnt, F = state()

        # Исходная стоимость, масштаб и ресурсные штрафы.
        eidx = np.array([(s, t) for s, t, v in self.flow_pairs], dtype=int).reshape(-1, 2)
        ev = np.array([v for s, t, v in self.flow_pairs])
        raw = lambda: (cnt > 0) @ A + (W[P[:, eidx[:, 0]], P[:, eidx[:, 1]]] * ev).sum(axis=1)
        unit = max(1.0, self.total_volume * 2 / max(1, S) * max(abs(self.same), abs(self.cross)) * 0.3)
        pc = unit / max(1.0, float(C.mean()) ** 2)
        pr = unit / max(1.0, float(R.mean()) ** 2)

        # Регистрация допустимого лидера.
        def record():
            """[POPULATION] Проверка и регистрация допустимого лидера."""
            valid = (lc <= NC + 1e-08).all(axis=1) & (lr <= NR + 1e-08).all(axis=1)
            vi = ii[valid]
            if not len(vi):
                return valid
            pp = P[vi]
            v = (cnt[vi] > 0) @ A + (W[pp[:, eidx[:, 0]], pp[:, eidx[:, 1]]] * ev).sum(axis=1)
            j = int(v.argmin())
            k = vi[j]
            if v[j] < self.best['E'] - 1e-08:
                p = P[k].tolist()
                if self._initial_valid(p):
                    self.best['E'] = self.placement_cost(p)
                    self.best['pos'] = p
                    if self.output_state['count'] < 240:
                        self.emit(p)
            return valid

        # Температуры и адаптивные множители.
        pen = lambda x: np.maximum(x, 0.0) ** 2
        baseT = unit * 0.24
        factors = np.geomspace(0.12, 2.5, B)
        mul = np.geomspace(0.6, 2.0, B)
        sweep = 0
        last_reset = now()
        order = list(range(len(blocks)))
        record()

        # Основной цикл популяционного поиска.
        while now() < SA_END - 1.15:
            sweep += 1
            rng.shuffle(order)
            cyc = (now() - last_reset) / 2.1
            T = baseT * factors * max(0.12, 1 - min(1.0, cyc) * 0.88)
            PC = pc * mul[:, None]
            PR = pr * mul[:, None]
            for step, k in enumerate(order):
                ss, opts = blocks[k]
                old = P[:, ss].copy()
                m = len(ss)
                for j, s in enumerate(ss):
                    a = old[:, j]
                    lc[ii, a] -= C[s]
                    lr[ii, a] -= R[s]
                    cnt[ii, a] -= 1
                xc = lc - NC
                xr = lr - NR
                ec = pen(xc)
                er = pen(xr)
                vals = []
                nodes = []
                for j, s in enumerate(ss):
                    f = F[:, s, :].copy()
                    for h, t in enumerate(ss):
                        if j != h and V[s, t]:
                            f -= V[s, t] * W[old[:, h]]
                    d = f + (cnt == 0) * A + PC * (pen(xc + C[s]) - ec) + PR * (pen(xr + R[s]) - er)
                    d[:, ~allowed[s]] = np.inf
                    d -= T[:, None] * rng.gumbel(size=(B, N))
                    if m == 1:
                        nodes.append(d.argmin(axis=1)[:, None])
                        break
                    dz = np.where(zmask[None, :, :], d[:, None, :], np.inf)
                    a = dz.argmin(axis=2)
                    nodes.append(a)
                    vals.append(np.take_along_axis(dz, a[:, :, None], axis=2)[:, :, 0])
                if m == 1:
                    new = nodes[0]
                else:
                    scores = sum((v[:, opts[:, j]] for j, v in enumerate(vals)))
                    choice = opts[scores.argmin(axis=1)]
                    new = np.stack([a[ii, choice[:, j]] for j, a in enumerate(nodes)], axis=1)
                for j, s in enumerate(ss):
                    a = new[:, j]
                    b = old[:, j]
                    lc[ii, a] += C[s]
                    lr[ii, a] += R[s]
                    cnt[ii, a] += 1
                    changed = ii[a != b]
                    if len(changed):
                        ix = ns[s]
                        if len(changed) > B * .65:
                            F[:, ix, :] += V[ix, s][None, :, None] * (W[a] - W[b])[:, None, :]
                        else:
                            F[changed[:, None], ix[None, :], :] += V[ix, s][None, :, None] * (W[a[changed]] - W[b[changed]])[:, None, :]
                    P[:, s] = a
                if step % 12 == 11:
                    record()
                if now() >= SA_END - 1.15:
                    break
            feasible = record()
            if sweep % 3 == 0:
                mul = np.clip(mul * np.where(feasible, 0.91, 1.12), 0.4, 12.0)
            if now() - last_reset >= 2.1:
                rank = raw() + pc * pen(lc - NC).sum(axis=1) * mul + pr * pen(lr - NR).sum(axis=1) * mul
                # [SEARCH] Доводим лидера перед очередным заселением популяции.
                if now() < SA_END - 1.55:
                    self._repack_descent(min(now()+.22, SA_END-1.45))
                    self._anneal_segment(self.movable, min(now()+.12, SA_END-1.2),
                                         max(1., self.Mscale*.012), .04, phase=3)
                inds = np.argsort(rank)[B // 2:]
                P[inds] = self.best['pos']
                lc, lr, cnt, F = state()
                mul = np.clip(mul, 0.65, 2.5)
                last_reset = now()
        self.load(self.best['pos'])
        if now() < SA_END - .55:
            self._repack_descent(SA_END - .50)
        if now() < SA_END - .05:
            self._anneal_segment(self.movable, SA_END - .03, max(.5, self.Mscale*.012), .04, phase=3)
        if not self.best['printed'] and self.output_state['count'] < 240:
            self.emit(self.best['pos'])


if __name__ == '__main__':
    PopulationCloudSolver(json.load(sys.stdin))
