#!/usr/bin/env python3
"""Deterministic, feasible cloud benchmark. Never imports a solver."""
from __future__ import annotations
import argparse, hashlib, json, math, random
from collections import Counter, defaultdict
from pathlib import Path
from itertools import product
from validate import cloud, read_json

ROOT = Path(__file__).resolve().parents[1]
VERSION = 1
# Each family changes a specific feature. Independent train/holdout seeds and sizes.
# n_nodes, services per occupied node, target used fraction, CPU load, RAM load,
# allowed fraction, replica fraction, graph, traffic/activation, heterogeneous caps.
FAMILIES = {
    'balanced':       (16, 5, .76, .77, .77, .75, .24, 'random', 1.5, False),
    'cpu_tight':      (15, 5, 1., .96, .58, .85, .20, 'random', 1., False),
    'ram_tight':      (15, 5, 1., .58, .96, .85, .20, 'random', 1., False),
    'dual_tight':     (16, 5, 1., .93, .93, .80, .30, 'cluster', 2., False),
    'zero_slack':     (12, 4, 1., 1., 1., 1., .20, 'random', 1., False),
    'resource_skew':  (18, 5, .94, .88, .88, .80, .15, 'random', 1., True),
    'restricted':     (20, 5, .85, .85, .85, .23, .15, 'cluster', 2., False),
    'replica':        (18, 5, .85, .80, .80, .85, .82, 'cluster', 2., False),
    'replica_domains':(18, 5, .94, .91, .88, .30, .75, 'random', 2., True),
    'activation':     (22, 4, .85, .61, .65, .90, 0., 'random', .08, True),
    'traffic':        (16, 6, .75, .76, .76, .90, .20, 'random', 12., False),
    'clustered':      (20, 5, .80, .83, .78, .85, .30, 'cluster', 3., False),
    'hubs':           (20, 5, .80, .80, .80, .80, .25, 'hub', 2., False),
    'dense':          (14, 5, .86, .80, .80, .85, .20, 'dense', 2., False),
    'heterogeneous':  (22, 4, .85, .83, .83, .78, .25, 'cluster', 1., True),
    'scale':          (32, 5, .85, .80, .80, .72, .25, 'random', 2., True),
    'no_flow':        (24, 4, .85, .72, .72, .92, .35, 'none', 0., True),
    'mixed':          (27, 5, .93, .91, .85, .50, .60, 'hub', 3., True),
    'zone_bottleneck':(20, 5, .95, .88, .86, .50, .80, 'cluster', 2., True),
    'many_zones':     (24, 4, .85, .80, .80, .70, .85, 'random', 2., False),
    'compact':        (9, 4, .78, .77, .77, .85, .20, 'cluster', 1.5, False),
}
QUICK = {'balanced','dual_tight','replica_domains','activation','clustered','scale'}


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_instance(name, nodes, services, flows, rates=(2,7)):
    return dict(version=1, task='cloud', id=name, nodes=nodes, services=services,
                flows=flows, same_zone_rate=rates[0], cross_zone_rate=rates[1])


def partition(total, weights):
    # Positive integer parts, no rejection sampler, exact requested total.
    k = len(weights)
    assert total >= k
    weights = [w / sum(weights) * (total-k) for w in weights]
    result = [1+int(w) for w in weights]
    for i in sorted(range(k), key=lambda i: weights[i]-int(weights[i]), reverse=True)[:total-sum(result)]:
        result[i] += 1
    assert sum(result) == total
    return result


def generated(family, split, seed):
    r = random.Random(seed)
    n,k,active,uc,ur,domain,rep,graph,ratio,hetero = FAMILIES[family]
    if split == 'holdout':
        n += 4 if family != 'scale' else 12
        k += 1
        # Same general family, not a byte-permuted train instance.
        domain = min(1., domain * r.uniform(.86, 1.12))
        if family != 'zero_slack':
            uc = min(.98, uc*r.uniform(.94,1.04)); ur = min(.98,ur*r.uniform(.94,1.04))
        ratio *= r.uniform(.65, 1.55)
    z = min(n, (8 if split=='train' else 12) if family=='many_zones' else (3 if family=='zone_bottleneck' else (4 if split=='train' else 5)))
    # Shuffled zone assignment keeps node order unrelated to zone.
    zones = [f'z{j%z}' for j in range(n)]
    if family=='zone_bottleneck': zones = ['z0']*(n-5)+['z1']*3+['z2']*2
    r.shuffle(zones)
    nodes = []
    for j in range(n):
        c, m = (r.randint(36,120),r.randint(44,150)) if hetero else (r.randint(60,75),r.randint(80,100))
        if family == 'resource_skew':
            c,m = ((44,120) if j%2 else (110,48))
        nodes.append(dict(id=f'n{j:03}',zone=zones[j],cpu=c,ram=m,activation_cost=r.randint(70,170)))
    by_node = {a['id']:a for a in nodes}
    occupied = r.sample(nodes, max(z,round(active*n)))
    services, witness = [], {}
    service_ids = r.sample(range(100000,1000000), n*(k+1))
    for node in occupied:
        count = max(2,k+r.randint(-1,1))
        ctotal = max(count,round(node['cpu']*uc)); mtotal = max(count,round(node['ram']*ur))
        weights = [r.uniform(.35,2.0) for _ in range(count)]
        other = ([2.2-w for w in weights] if family=='resource_skew' else [w*r.uniform(.5,1.6) for w in weights])
        for c,m in zip(partition(ctotal,weights), partition(mtotal,other)):
            sid=f's{service_ids.pop()}'
            fitting = [a['id'] for a in nodes if a['cpu']>=c and a['ram']>=m and a['id']!=node['id']]
            # Domains are sampled from all individually fitting nodes, not only witness neighbors.
            width = max(2,round(n*domain*r.uniform(.75,1.25)))
            if family in ('replica_domains','zone_bottleneck'):
                other_zones = sorted(set(zones)-{node['zone']})
                eligible_zones = {node['zone'], *r.sample(other_zones, r.randint(1,min(2,len(other_zones))))}
                fitting = [a for a in fitting if by_node[a]['zone'] in eligible_zones]
            if family in ('restricted','replica_domains') and r.random()<.14: width=1
            allowed = [node['id']]+r.sample(fitting,min(len(fitting),width-1)); r.shuffle(allowed)
            services.append(dict(id=sid,cpu=c,ram=m,replica_group=None,allowed_nodes=allowed))
            witness[sid]=node['id']
    # Replica groups of size 2..number of zones; all group members have different witness zones.
    remaining=services[:]; r.shuffle(remaining)
    target=round(rep*len(services)); assigned=0; group=0
    while assigned<target and len(remaining)>=2:
        s=remaining.pop(); used={by_node[witness[s['id']]]['zone']}; members=[s]
        desired=r.randint(2,z) if rep>.5 else r.randint(2,min(3,z))
        for t in remaining[:]:
            zone=by_node[witness[t['id']]]['zone']
            if zone not in used:
                members.append(t); used.add(zone); remaining.remove(t)
                if len(members)==desired: break
        if len(members)<2: continue
        for t in members:t['replica_group']=f'g{group:03}'
        assigned+=len(members);group+=1
    # Communities are independent of planted placement; no witness-index encoding in IDs/order.
    ids=[s['id'] for s in services]; r.shuffle(ids); S=len(ids)
    community={}; i=0; group=0
    while i<S:
        size=r.randint(4,8)
        community.update((s,group) for s in ids[i:i+size]);i+=size;group+=1
    pairs=set()
    if graph=='dense':
        pairs={(a,b) for a,b in product(ids,repeat=2) if a!=b and r.random()<.20}
    elif graph!='none':
        hubs=r.sample(ids,min(4,S))
        for a in ids:
            pool=[b for b in ids if a!=b]
            local=[b for b in pool if community[a]==community[b]]
            for _ in range(r.randint(2,6)):
                if graph=='cluster' and local and r.random()<.83:b=r.choice(local)
                elif graph=='hub' and r.random()<.68:b=r.choice(hubs)
                else:b=r.choice(pool)
                if a!=b:pairs.add((a,b))
    flows=[]
    for a,b in sorted(pairs):
        vol=r.randint(1,24)
        if graph=='cluster' and community[a]==community[b]:vol*=r.randint(3,8)
        if graph=='hub' and b in hubs:vol*=r.randint(2,6)
        flows.append(dict(**{'from':a,'to':b},volume=vol))
    rates = ((1,9) if family in ('clustered','replica') else
             (3,3) if family=='activation' else (2,7) if split=='train' else (r.randint(1,4),r.randint(5,12)))
    if family=='traffic' and split=='holdout':rates=(1,18)
    name=f'{family}_{split}'
    data=make_instance(name,nodes,services,flows,rates)
    traffic=cloud(data,{'placement':witness})['traffic_cost']
    if traffic and ratio:
        ac=sum(by_node[n]['activation_cost'] for n in set(witness.values()))
        factor=traffic/(ratio*ac)
        for node in nodes:node['activation_cost']=max(1,round(node['activation_cost']*factor))
    r.shuffle(nodes);r.shuffle(services);r.shuffle(flows)
    return data,witness


def edge(name, caps, services, flows=(), rates=(2,7), zones=None, costs=None):
    nodes=[dict(id=f'n{i}',zone=f'z{zones[i] if zones is not None else i}',cpu=c,ram=m,
                activation_cost=(costs[i] if costs is not None else 10)) for i,(c,m) in enumerate(caps)]
    sv=[dict(id=f's{i}',cpu=c,ram=m,allowed_nodes=[f'n{n}' for n in domain],replica_group=g)
        for i,(c,m,domain,g) in enumerate(services)]
    fl=[{'from':f's{a}','to':f's{b}','volume':v} for a,b,v in flows]
    return make_instance(name,nodes,sv,fl,rates)


def edge_cases():
    # All numbers positive, except an explicitly diagnostic zero tariff/volume variant.
    yield edge('single',[(4,4)],[(4,4,[0],None)])
    yield edge('all_fixed',[(4,5),(5,4)],[(3,4,[0],'g'),(4,3,[1],'g')],[(0,1,5)])
    yield edge('one_zone',[(4,4)]*3,[(2,2,[0,1,2],f'g{i}') for i in range(4)],[(0,1,3),(2,3,7)],zones=[0,0,0])
    yield edge('no_flows',[(4,4),(4,4),(8,8)],[(2,2,[0,1,2],None)]*4,costs=[6,6,9])
    yield edge('two_for_one',[(7,7)]*2,[(1,1,[0],None),(1,1,[1],None),
               (2,2,[0,1],None),(4,4,[0,1],None),(6,6,[0,1],None)],[(2,1,10),(3,1,10),(4,0,20)])
    for k in (3,4):
        yield edge(f'cycle_{k}',[(2,2)]*k,[(1,1,[i],None) for i in range(k)]+
                   [(1,1,[i,(i+1)%k],None) for i in range(k)],[(i+k,(i+1)%k,20) for i in range(k)])
    yield edge('cluster_barrier',[(4,4),(5,5)],[(1,1,[1],None)]+[(1,1,[0,1],None)]*4,
               [(i,j,15) for i in range(1,5) for j in range(i+1,5)],costs=[30,5])
    yield edge('close_ejection',[(2,2),(4,4),(4,4)],[(2,2,[0,1],None),(2,2,[1],None),
               (2,2,[1,2],None),(2,2,[2],None)],[(2,1,2)],costs=[40,8,8])
    yield edge('replica_hall',[(6,6)]*4,[(1,1,[0], 'g'),(1,1,[1,2],'g'),(1,1,[2,3],'g'),
               (2,4,[1,2,3],None),(4,2,[1,2,3],None)],[(1,3,20),(2,4,20)],zones=[0,0,1,2])
    yield edge('complementary',[(7,7)]*2,[(5,2,[0,1],None),(2,5,[0,1],None),
               (5,2,[0,1],None),(2,5,[0,1],None)],[(0,3,10),(1,2,10)])
    yield edge('nonfitting_domain',[(2,9),(9,2),(6,6)],[(4,4,[0,1,2],None),(2,2,[0,1,2],None)])
    # Directed records, parallel edges, reverse edges and self loops are additive.
    d=edge('parallel_flows',[(4,4)]*3,[(2,2,[0,1,2],None)]*4,
           [(0,1,3),(0,1,5),(1,0,7),(0,0,99),(2,3,12)],zones=[0,0,1])
    yield d
    # Isomorphic input: renaming/reordering plus equivalent aggregated edges.
    import copy
    p=copy.deepcopy(d);p['id']='parallel_permuted'
    ns={x['id']:'node Ω '+str(i*13) for i,x in enumerate(p['nodes'])}
    ss={x['id']:'service Ж '+str(i*17) for i,x in enumerate(p['services'])}
    for x in p['nodes']:x['id']=ns[x['id']]
    for x in p['services']:x['id']=ss[x['id']];x['allowed_nodes']=[ns[n] for n in reversed(x['allowed_nodes'])]
    p['flows']=[{'from':ss[a],'to':ss[b],'volume':v} for a,b,v in [('s1','s0',15),('s2','s3',12)]]
    p['nodes'].reverse();p['services'].reverse();yield p
    p=copy.deepcopy(d);p['id']='parallel_scaled'
    for x in p['nodes']:x['activation_cost']*=10000
    p['same_zone_rate']*=10000;p['cross_zone_rate']*=10000;yield p
    yield edge('zero_tariff',[(4,4)]*2,[(2,2,[0,1],None)]*3,[(0,1,5),(1,2,0)],rates=(0,0),costs=[7,12])


def exact(data):
    """Independent exhaustive enumeration; only for tiny diagnostics."""
    nodes={n['id']:n for n in data['nodes']}; sv=data['services']; best=math.inf; witness=None; count=0
    for p in product(*(s['allowed_nodes'] for s in sv)):
        lc=Counter();lr=Counter();groups=set();ok=True
        for s,n in zip(sv,p):
            lc[n]+=s['cpu'];lr[n]+=s['ram'];gz=(s['replica_group'],nodes[n]['zone'])
            if lc[n]>nodes[n]['cpu'] or lr[n]>nodes[n]['ram'] or (gz[0] is not None and gz in groups):ok=False;break
            if gz[0] is not None:groups.add(gz)
        if not ok:continue
        count+=1;pos=dict(zip((s['id'] for s in sv),p));cost=sum(nodes[n]['activation_cost'] for n in set(p))
        for f in data['flows']:
            a,b=pos[f['from']],pos[f['to']]
            if a!=b:cost+=f['volume']*data['same_zone_rate' if nodes[a]['zone']==nodes[b]['zone'] else 'cross_zone_rate']
        if cost<best:best=cost;witness=pos
    assert witness is not None
    assert sum(cloud(data,{'placement':witness}).values())==best
    return best,witness,count


def describe(d,w):
    n=d['nodes'];s=d['services'];a={x['id']:x for x in n};groups=Counter(x['replica_group'] for x in s if x['replica_group'] is not None)
    comp=cloud(d,{'placement':w});domain=[len(x['allowed_nodes']) for x in s]
    # Upper estimate of coefficient insertions, not measured RAM.
    widths={x['id']:len(x['allowed_nodes']) for x in s}
    interactions=sum(widths[x['from']]*widths[x['to']] for x in d['flows'] if x['from']!=x['to'])+sum(k*(k-1)//2 for k in domain)
    grouped=defaultdict(list)
    for x in s:
        if x['replica_group'] is not None:grouped[x['replica_group']].append(len(x['allowed_nodes']))
    interactions+=sum(sum(a*b for i,a in enumerate(g) for b in g[i+1:]) for g in grouped.values())
    return dict(services=len(s),nodes=len(n),zones=len({x['zone'] for x in n}),flows=len(d['flows']),
                cpu_util=round(sum(x['cpu'] for x in s)/sum(x['cpu'] for x in n),4),ram_util=round(sum(x['ram'] for x in s)/sum(x['ram'] for x in n),4),
                mean_domain=round(sum(domain)/len(domain),3),fixed=sum(x==1 for x in domain),replica_groups=len(groups),
                replica_services=sum(groups.values()),max_replica_size=max(groups.values(),default=0),witness_nodes=len(set(w.values())),
                witness_activation=comp['activation_cost'],witness_traffic=comp['traffic_cost'],qubo_pair_upper=interactions)


TRAP_STARTS = {
    'two_for_one': ([0,1,0,0,1],3),
    'cycle_3': ([0,1,2,0,1,2],3),
    'cycle_4': ([0,1,2,3,0,1,2,3],4),
    'cluster_barrier': ([1,0,0,0,0],4),
    'close_ejection': ([0,1,1,2],2),
}


def trap_certificate(d):
    start, expected=TRAP_STARTS[d['id']];sv=d['services'];start={s['id']:f'n{n}' for s,n in zip(sv,start)}
    cost=sum(cloud(d,{'placement':start}).values());min_change=len(sv)+1;best=None
    for p in product(*(s['allowed_nodes'] for s in sv)):
        placement=dict(zip((s['id'] for s in sv),p))
        try:c=sum(cloud(d,{'placement':placement}).values())
        except ValueError:continue
        if c<cost:
            h=sum(start[s]!=n for s,n in placement.items())
            if h<min_change:min_change=h;best={'placement':placement,'cost':c}
    assert min_change==expected,(d['id'],min_change,expected)
    return dict(start={'placement':start},start_cost=cost,min_changed_for_improvement=min_change,example=best)


def generate(root):
    cases=[];witnesses={};traps={}
    for split,seed0 in [('train',781000),('holdout',913000)]:
        for i,family in enumerate(FAMILIES):
            seed=seed0+137*i;d,w=generated(family,split,seed);name=d['id'];p=root/split/(name+'.json');dump(p,d)
            desc=describe(d,w);b=sum(cloud(d,{'placement':w}).values());assert b>0
            cases.append(dict(id=name,split=split,family=family,quick=split=='train' and family in QUICK,seed=seed,
                              path=str(p.relative_to(root)),sha256=digest(p),reference=b,reference_kind='planted_feasible',**desc))
            witnesses[name]={'placement':w}
    for d in edge_cases():
        b,w,count=exact(d);name=d['id'];p=root/'edges'/(name+'.json');dump(p,d)
        cases.append(dict(id=name,split='edges',family='diagnostic',quick=False,path=str(p.relative_to(root)),sha256=digest(p),
                          reference=b,reference_kind='exact_optimum',optimum=b,feasible_assignments=count,**describe(d,w)))
        witnesses[name]={'placement':w}
        if name in TRAP_STARTS:traps[name]=trap_certificate(d)
    dump(root/'traps.json',traps)
    dump(root/'witnesses.json',witnesses);dump(root/'manifest.json',dict(version=VERSION,cases=cases))
    return cases


def verify(root):
    man=read_json(root/'manifest.json');w=read_json(root/'witnesses.json');seen=set()
    for c in man['cases']:
        name=c['id'];assert name not in seen;seen.add(name);p=root/c['path'];d=read_json(p)
        assert digest(p)==c['sha256'] and d['id']==name
        assert d['version']==1 and d['task']=='cloud' and d['nodes'] and d['services']
        nodes={x['id'] for x in d['nodes']};services={x['id'] for x in d['services']}
        assert len(nodes)==len(d['nodes']) and len(services)==len(d['services'])
        for s in d['services']:assert s['allowed_nodes'] and len(s['allowed_nodes'])==len(set(s['allowed_nodes'])) and set(s['allowed_nodes'])<=nodes and s['cpu']>0 and s['ram']>0
        for n in d['nodes']:assert n['cpu']>0 and n['ram']>0 and n['activation_cost']>0
        for f in d['flows']:assert f['from'] in services and f['to'] in services and f['volume']>=0
        assert sum(cloud(d,w[name]).values())==c['reference']>0
        if c['split']=='edges':assert exact(d)[0]==c['optimum']
        for key,val in describe(d,w[name]['placement']).items():assert c[key]==val,(name,key)
    assert seen==set(w)
    traps=read_json(root/'traps.json')
    assert set(traps)==set(TRAP_STARTS)
    for name in traps:assert traps[name]==trap_certificate(read_json(root/'edges'/(name+'.json')))
    opts={c['id']:c.get('optimum') for c in man['cases']}
    assert opts['parallel_flows']==opts['parallel_permuted'] and opts['parallel_scaled']==10000*opts['parallel_flows']
    return man['cases']


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=ROOT/'datasets');p.add_argument('--check',action='store_true');p.add_argument('--force',action='store_true');a=p.parse_args()
    if not a.check:
        if (a.out/'manifest.json').exists() and not a.force:p.error('manifest exists; --force to regenerate or --check to verify')
        generate(a.out)
    cases=verify(a.out);print(f'verified {len(cases)} instances: {dict(Counter(c["split"] for c in cases))}')

if __name__=='__main__':main()
