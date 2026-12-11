#!/usr/bin/env python3
"""POP01 — популяционная оптимизация QUBO для размещения сервисов.
Модель: x[s,n] — one-hot назначение, y[n] — активация, u — двоичный slack.
Энергия: activation + flows + assign + link + CPU + RAM + replicas.
Назначение и репликация соблюдаются построением блока; y и u минимизируются
аналитически. Для целочисленных ресурсов штраф равен P*max(0,load-cap)**2.
Коэффициенты CPU/RAM адаптируются отдельно для каждого состояния.
Поиск минимизирует условную энергию QUBO с шумом Гумбеля.
При реализации использовался ИИ. Венгерский метод: H. W. Kuhn (1955).
"""
import itertools
import json
import math
import os
import random
import sys
import time

SEED = int(os.environ.get("QUBO_SEED") or os.environ.get("SOLVER_SEED") or "467335")
T0_PROC = time.perf_counter()
SEARCH_END = 9.0
now = lambda: time.perf_counter() - T0_PROC


class PopulationCloudSolver:
    def __init__(self, instance: dict):
        """[INIT] Подготовка экземпляра, стартовых размещений и популяционного поиска."""
        self.rnd = random.Random(SEED)
        self.best = {"E": float("inf"), "pos": None}
        self.output_count = 0
        self.prepare_instance(instance)
        if self.prepare_initial_placement() is None or not self.movable:
            return
        if now() >= SEARCH_END - .15:
            return
        # Импорт после первого допустимого ответа; одно ядро для NumPy/BLAS.
        for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
            os.environ[name] = '1'
        import numpy as np
        self.np = np
        self.prepare_model()
        self.prepare_blocks()
        self.init_population()
        self.annealing()

    def emit(self, placement):
        """[OUTPUT] Отдаём решение судье."""
        plt = {
            self.services[s]["id"]: self.nodes[placement[s]]["id"] 
            for s in range(self.S)
        }
        print(json.dumps({"placement": plt}), flush=True)
        self.output_count += 1
    
    def prepare_instance(self, instance: dict):
        """[INPUT] Распаковочка данных (словари -> матрицы, массивы и индексы)."""
        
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
        total_volume = 0
        for (s, t), v in self.volume.items():
            self.adjacency[s].append((t, v))
            self.adjacency[t].append((s, v))
            self.flow_pairs.append((s, t, v))
            total_volume += abs(v)
        self.total_volume = total_volume
    
    def placement_cost(self, placement):
        """[MODEL] Целевая стоимость допустимого размещения: activation + flows."""
        active = set(placement)
        cost = sum(self.activation_cost[n] for n in active)
        for s, t, volume in self.flow_pairs:
            n, m = placement[s], placement[t]
            if n != m:
                cost += volume * self.W[n][m]
        return cost

    def _init_domains(self):
        """[GREEDY] Домены инициализации; исключаем узлы, куда сервис не помещается."""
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
        """[VALIDATE] Независимая проверка назначения, ресурсов и реплик."""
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
        """[GREEDY] Портфель порядков размещения: ограничения, потоки или упаковка."""
        p = [-1] * self.S
        c, r = self.node_cpu[:], self.node_ram[:]
        counts = [0] * self.N
        masks = [0] * self.G
        dom, size, deg = self._idom, self._isize, self._ideg
        cpu, ram, zone, group = self.service_cpu, self.service_ram, self.zone_of_node, self.group_of_service
        rnd = self.rnd.random
        # Масштаб стоимости на сервис, а не стоимость самого дорогого сервиса.
        typical = max(1, (sum(self.activation_cost) + self.total_volume * max(abs(self.same), abs(self.cross))) / max(1, self.S))
        dmax = max(deg, default=1) or 1
        frontier = [0] * self.S
        jitter = [rnd() for _ in range(self.S)]
        order = list(range(self.S))
        mode = variant % 4
        # Сначала обязательные назначения; резервируем дефицитные зоны реплик.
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
            # Кэш потоков к уже размещённым соседям по узлам и зонам.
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
                # Опущенное cross*sum(volume) постоянно для всех узлов-кандидатов.
                f = (self.same - self.cross) * zf.get(zone[n], 0) - self.same * nf.get(n, 0)
                if not counts[n]:
                    # Амортизированная активация поощряет вместительные узлы;
                    # один вариант портфеля учитывает полную стоимость.
                    opening = self.activation_cost[n]
                    if mode != 0:
                        fill = max(cs / max(1, c[n]), rs / max(1, r[n]))
                        opening *= .25 + .75 * fill
                    f += opening
                if pressure:
                    # Бережём дефицитный ресурс; сочетаем CPU- и RAM-нагрузки.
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
        """[GREEDY] Ограниченный поиск точного покрытия при полном исчерпании CPU/RAM.
        Наборы узлов генерируются через индекс сумм последней пары; Algorithm X
        с битовыми масками: узлы/сервисы — первичные, реплика-зона — вторичные ограничения."""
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
                    # Рекурсия для наборов из >=3 сервисов;
                    # на следующих уровнях достаточно ветки последней пары.
                    enum(j+1,c-C[j],r-R[j],mask|B[j],gm|G[j])
                    if aborted:return
            # Одиночные элементы только в корне, пары в каждом префиксе:
            # каждый набор генерируется один раз по возрастанию индексов.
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
        # Битовые маски инцидентности: первичные (узлы, сервисы), вторичные (группа, зона).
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
        """[GREEDY] Отдельный min-conflicts поиск по полным назначениям.
        Нет вывода или состояния поиска до выполнения всех трёх ограничений."""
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
            # Начинаем со сбалансированной упаковки или возмущаем лучшее почти допустимое состояние.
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
                # Переносы и обмены двух сервисов, включая перегруженные промежуточные состояния.
                for b in dom[s]:
                    if b==a: continue
                    zb=zone[b]; pb=pen(b,lc[b],lr[b]); samezone=za==zb
                    gd=0 if g<0 or samezone else 2*(gz[g][zb]-gz[g][za]+1)
                    d=pen(a,lc[a]-cs,lr[a]-rs)+pen(b,lc[b]+cs,lr[b]+rs)-pa-pb+gd
                    if (b!=tabu[s] or it>=until[s] or value+d<best_v-1e-9) and d<bd:
                        bd=d;chosen=(b,-1)
                    # Обмены исправляют дефицит ресурсов без необходимости свободного места.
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
        """[GREEDY] Сразу выводим решения, собираем портфель стартов за ограниченное время."""
        self._init_domains()
        best, cost = None, float('inf')
        self.greedy_pool=[]
        deadline = min(now() + .10, .20, SEARCH_END - .05)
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
            # Четыре разных детерминированных старта, затем старты с шумом.
            noise=0 if attempt<4 else (.08,.20,.45,.8)[(attempt//4)%4]
            consider(self.construct_greedy(noise,attempt))
            attempt+=1
        if best is None:
            consider(self._exact_slack_start(min(SEARCH_END-.10, max(now()+.5, 1.0))))
        if best is None:
            consider(self._feasibility_start(min(SEARCH_END-.10, max(now()+.5, 1.1))))
        if best is None:
            # Другой стохастический процесс вместо тысяч одинаковых greedy.
            consider(self._feasibility_start(SEARCH_END-.10))
        if best is None:
            return None
        self.best['pos']=best[:]
        self.best['E']=cost
        return best

    def prepare_model(self):
        """[MODEL] QUBO: матрицы потоков, тарифов, доменов и штрафы ресурсов."""
        np = self.np
        S, N, Z = self.S, self.N, self.Z
        # Ограничиваем память популяции на случай больших экземпляров.
        self.B = min(128, max(1, 4_000_000 // max(1, S*N)))
        self.ii = np.arange(self.B)
        self.rng = np.random.default_rng(SEED)
        self.V = np.zeros((S,S))
        self.W = np.array(self.W, dtype=float)
        self.z = np.array(self.zone_of_node)
        self.C = np.array(self.service_cpu, dtype=float)
        self.R = np.array(self.service_ram, dtype=float)
        self.NC = np.array(self.node_cpu, dtype=float)
        self.NR = np.array(self.node_ram, dtype=float)
        self.A = np.array(self.activation_cost, dtype=float)
        for s,t,v in self.flow_pairs:
            self.V[s,t] = self.V[t,s] = v
        self.ns = [np.flatnonzero(self.V[:,s]) for s in range(S)]
        self.allowed_mask = np.zeros((S,N), bool)
        for s,a in enumerate(self._idom):
            self.allowed_mask[s,list(a)] = True
        self.zmask = self.z[None,:] == np.arange(Z)[:,None]
        self.eidx = np.array([(s,t) for s,t,v in self.flow_pairs], dtype=int).reshape(-1,2)
        self.ev = np.array([v for s,t,v in self.flow_pairs])
        # Масштаб как в FPOP: средняя интенсивность потоков на сервис.
        self.unit = max(1., self.total_volume*2/max(1,S)*max(abs(self.same),abs(self.cross))*.30)
        self.pc = self.unit/max(1.,float(self.C.mean())**2)
        self.pr = self.unit/max(1.,float(self.R.mean())**2)

    def prepare_blocks(self):
        """[MODEL] Блоки — целые группы реплик и отдельные сервисы без группы."""
        np = self.np
        self.blocks = []
        groups = self._igroups + [[s] for s,g in enumerate(self.group_of_service) if g<0]
        for ss in groups:
            if not ss or all(len(self._idom[s])==1 for s in ss):
                continue
            zd = [np.flatnonzero([np.any(self.allowed_mask[s]&m) for m in self.zmask]) for s in ss]
            # Небольшие домены: полный перебор различных зон. Большие: точное назначение.
            opts = None
            if len(ss)>1 and math.prod(map(len,zd))<=20000:
                opts = np.array([p for p in itertools.product(*zd) if len(set(p))==len(p)],dtype=int)
            self.blocks.append((np.array(ss), opts))

    def init_population(self):
        """[SEARCH] Формируем популяцию из лучших и различных greedy-размещений."""
        np = self.np
        self.P = np.tile(self.best['pos'],(self.B,1))
        starts=[]; seen=set()
        for v,p in sorted(self.greedy_pool,key=lambda x:x[0]):
            key=tuple(p)
            if key not in seen:
                seen.add(key); starts.append(p)
        for k in range(1,self.B):
            if k%3 and starts:
                self.P[k]=starts[(k//3)%len(starts)]
        self.rebuild_state()

    def rebuild_state(self):
        """[SEARCH] Пересчёт загрузок, числа сервисов и условных сетевых стоимостей."""
        np=self.np; B,N,S=self.B,self.N,self.S
        self.lc=np.zeros((B,N)); self.lr=self.lc.copy(); self.cnt=self.lc.copy()
        np.add.at(self.lc,(self.ii[:,None],self.P),self.C)
        np.add.at(self.lr,(self.ii[:,None],self.P),self.R)
        np.add.at(self.cnt,(self.ii[:,None],self.P),1)
        # F[b,s,n] — стоимость всех связей сервиса s с текущим размещением соседей.
        self.F=np.zeros((B,S,N))
        for s,ix in enumerate(self.ns):
            if ix.size:
                self.F[:,s,:]=np.einsum('t,btn->bn',self.V[s,ix],self.W[self.P[:,ix]])

    def raw_cost(self):
        """[MODEL] Стоимость без штрафов для каждого состояния популяции."""
        cost=(self.cnt>0)@self.A
        # Порции ограничивают временные массивы даже при плотном графе.
        for i in range(0,len(self.ev),4096):
            e=self.eidx[i:i+4096]
            cost+=(self.W[self.P[:,e[:,0]],self.P[:,e[:,1]]]*self.ev[i:i+4096]).sum(axis=1)
        return cost

    def resource_penalty(self,x):
        """[MODEL] Квадрат перегрузки после аналитической минимизации slack."""
        return self.np.maximum(x,0.)**2

    def record(self):
        """[OUTPUT] Отбираем лучшие допустимые состояния и независимо проверяем вывод."""
        np=self.np
        valid=(self.lc<=self.NC+1e-8).all(axis=1)&(self.lr<=self.NR+1e-8).all(axis=1)
        if valid.any():
            v=self.raw_cost(); v[~valid]=np.inf
            k=int(v.argmin())
            if v[k]<self.best['E']-1e-8:
                p=self.P[k].tolist()
                if self._initial_valid(p):
                    self.best['E']=self.placement_cost(p); self.best['pos']=p
                    if self.output_count<240:
                        self.emit(p)
        return valid

    def assign_zones(self, vals, opts):
        """[SEARCH] Минимальная сумма условных энергий при различных зонах реплик."""
        np=self.np
        if opts is not None:
            scores=sum(v[:,opts[:,j]] for j,v in enumerate(vals))
            return opts[scores.argmin(axis=1)]
        # Большие группы: прямоугольная задача назначений (венгерский метод).
        # Это точная минимизация той же блочной энергии без факториального перебора.
        return np.array([self._hungarian(a) for a in np.stack(vals,axis=1).tolist()],dtype=int)

    @staticmethod
    def _hungarian(a):
        """[SEARCH] Минимальное инъективное назначение строк зонам; запрещённые пары = inf."""
        m,n=len(a),len(a[0]); u=[0.]*(m+1); v=[0.]*(n+1)
        p=[0]*(n+1); way=[0]*(n+1)
        for i in range(1,m+1):
            p[0]=i; j0=0; used=[False]*(n+1); d=[float('inf')]*(n+1)
            while True:
                used[j0]=True; i0=p[j0]; delta=float('inf'); j1=0
                for j in range(1,n+1):
                    if used[j]: continue
                    cur=a[i0-1][j-1]-u[i0]-v[j]
                    if cur<d[j]: d[j]=cur; way[j]=j0
                    if d[j]<delta: delta=d[j]; j1=j
                if not math.isfinite(delta):
                    raise ValueError('Нет допустимого назначения зон')
                for j in range(n+1):
                    if used[j]: u[p[j]]+=delta; v[j]-=delta
                    else: d[j]-=delta
                j0=j1
                if p[j0]==0: break
            while j0:
                j1=way[j0]; p[j0]=p[j1]; j0=j1
        ans=[-1]*m
        for j in range(1,n+1):
            if p[j]: ans[p[j]-1]=j-1
        return ans

    def update_block(self, ss, opts, T, PC, PR):
        """[SEARCH] Минимизируем возмущённую условную энергию QUBO для целого блока."""
        np=self.np; ii=self.ii; P=self.P; C,R=self.C,self.R
        lc,lr,cnt,F=self.lc,self.lr,self.cnt,self.F
        old=P[:,ss].copy(); m=len(ss)
        # Убираем весь блок; промежуточное состояние не является ответом.
        for j,s in enumerate(ss):
            a=old[:,j]; lc[ii,a]-=C[s]; lr[ii,a]-=R[s]; cnt[ii,a]-=1
        xc=lc-self.NC; xr=lr-self.NR
        pen=self.resource_penalty; ec=pen(xc); er=pen(xr)
        vals=[]; nodes=[]
        for j,s in enumerate(ss):
            f=F[:,s,:].copy()
            # Связи внутри группы имеют постоянную межзонную стоимость.
            for h,t in enumerate(ss):
                if j!=h and self.V[s,t]:
                    f-=self.V[s,t]*self.W[old[:,h]]
            # Точная условная энергия (без констант): flows + activation + CPU + RAM.
            d=f+(cnt==0)*self.A+PC*(pen(xc+C[s])-ec)+PR*(pen(xr+R[s])-er)
            d[:,~self.allowed_mask[s]]=np.inf
            # Возмущение Гумбеля: при T=0 получаем холодную минимизацию энергии.
            d-=T[:,None]*self.rng.gumbel(size=(self.B,self.N))
            if m==1:
                nodes.append(d.argmin(axis=1)[:,None]); break
            dz=np.where(self.zmask[None,:,:],d[:,None,:],np.inf)
            a=dz.argmin(axis=2); nodes.append(a)
            vals.append(np.take_along_axis(dz,a[:,:,None],axis=2)[:,:,0])
        if m==1: new=nodes[0]
        else:
            choice=self.assign_zones(vals,opts)
            new=np.stack([a[ii,choice[:,j]] for j,a in enumerate(nodes)],axis=1)
        # Атомарно возвращаем блок и обновляем кэш сетевых стоимостей.
        for j,s in enumerate(ss):
            a=new[:,j]; b=old[:,j]
            lc[ii,a]+=C[s]; lr[ii,a]+=R[s]; cnt[ii,a]+=1
            if np.any(a!=b):
                ix=self.ns[s]
                F[:,ix,:]+=self.V[ix,s][None,:,None]*(self.W[a]-self.W[b])[:,None,:]
            P[:,s]=a

    def restart_population(self,mul):
        """[SEARCH] Заменяем худшую половину глобально лучшим допустимым размещением."""
        np=self.np; pen=self.resource_penalty
        rank=self.raw_cost()+mul*(self.pc*pen(self.lc-self.NC).sum(axis=1)+self.pr*pen(self.lr-self.NR).sum(axis=1))
        inds=np.argsort(rank)[self.B//2:]
        self.P[inds]=self.best['pos']; self.rebuild_state()
        return np.clip(mul,.65,2.5)

    def annealing(self):
        """[SEARCH] Популяционный отжиг: блочные обновления, адаптация штрафов и рестарты."""
        np=self.np
        if not self.blocks: return
        baseT=self.unit*.24; factors=np.geomspace(.12,2.5,self.B)
        mul=np.geomspace(.6,2.,self.B); sweep=0; last_reset=now()
        order=list(range(len(self.blocks))); self.record()
        while now()<SEARCH_END-.12:
            sweep+=1; self.rng.shuffle(order)
            cyc=(now()-last_reset)/2.1
            T=baseT*factors*max(.12,1-min(1.,cyc)*.88)
            PC=self.pc*mul[:,None]; PR=self.pr*mul[:,None]
            for k in order:
                self.update_block(*self.blocks[k],T,PC,PR)
                if now()>=SEARCH_END-.12: break
            feasible=self.record()
            # Один множитель на состояние, разные базовые коэффициенты CPU и RAM.
            if sweep%3==0:
                mul=np.clip(mul*np.where(feasible,.91,1.12),.40,12.)
            if now()-last_reset>=2.1 and now()<SEARCH_END-.15:
                mul=self.restart_population(mul); last_reset=now()


if __name__ == '__main__':
    PopulationCloudSolver(json.load(sys.stdin))
