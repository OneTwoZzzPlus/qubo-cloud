#!/usr/bin/env python3
"""Paired cloud benchmark: public cases, synthetic train/holdout, exact diagnostics.
Run from anywhere; solver paths are relative to the current directory.
"""
from __future__ import annotations
import argparse, concurrent.futures, fnmatch, hashlib, json, math, os, platform
import random, re, shutil, statistics as st, subprocess, sys, tempfile, threading, time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from validate import cloud, read_json, unique_keys

ROOT=Path(__file__).resolve().parents[1]
CHECKPOINTS=(.25,.5,1.,3.,10.)
NAMES=('Q0.25','Q0.5','Q1','Q3','Q10')
WEIGHTS=(.25,.25,.5)
MAX_BYTES=2*1024*1024;MAX_LINE=128*1024;MAX_LINES=256
PROFILE_PREFIX='QUBO_PROFILE '


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def cpus_for(n,reserve):
    if not hasattr(os,'sched_getaffinity'):return [None]*n
    cpus=sorted(os.sched_getaffinity(0)); first=[]; extra=[];seen=set()
    for c in cpus:
        try:key=Path(f'/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list').read_text().strip()
        except OSError:key=str(c)
        (extra if key in seen else first).append(c);seen.add(key)
    ordered=first+extra
    pool=ordered[:max(1,len(ordered)-reserve)]
    if n>len(pool):raise ValueError(f'--n {n} exceeds {len(pool)} CPUs after reserve; reduce --n or --cpu-reserve')
    # Container CPU quota can be much smaller than its affinity mask.
    try:
        q,p=Path('/sys/fs/cgroup/cpu.max').read_text().split()
        if q!='max' and n>float(q)/float(p):print(f'WARNING: n={n} exceeds cgroup CPU quota {float(q)/float(p):g}',file=sys.stderr)
    except (OSError,ValueError):pass
    return pool[:n]


def load_cases(root,cloud_dir,suite,patterns=()):
    man=read_json(root/'manifest.json')['cases']
    public=[]
    for name,b in [('small',2380),('medium',7800),('large',17000)]:
        p=(cloud_dir/(name+'.json')).resolve()
        if suite in ('cloud','quick','train','all'):
            d=read_json(p)
            public.append(dict(id=name,split='cloud',family='public',path=str(p),sha256=sha(p),reference=b,
                               reference_kind='published_control' if name=='small' else 'fixed_approximate_control',
                               services=len(d['services']),nodes=len(d['nodes']),flows=len(d['flows']),
                               **({'optimum':1955} if name=='small' else {})))
    cases=public[:]
    for c in man:
        take=(suite=='all' or (suite=='quick' and c['quick']) or c['split']==suite)
        if take:cases.append(dict(c,path=str((root/c['path']).resolve())))
    if patterns:
        cases=[c for c in cases if any(fnmatch.fnmatchcase(c['id'],p) or fnmatch.fnmatchcase(c['family'],p) for p in patterns)]
    if not cases:raise ValueError('no matching cases')
    for c in cases:
        if sha(Path(c['path']))!=c['sha256']:raise ValueError('dataset hash mismatch: '+c['id'])
    return cases


def parse_cost(line,instance):
    obj=json.loads(line,object_pairs_hook=unique_keys)
    parts=cloud(instance,obj);cost=sum(parts.values())
    if not isinstance(cost,(int,float)) or not math.isfinite(cost) or cost<0:raise ValueError('invalid cost')
    return cost


def run_one(sid,solver,case,data,instance,seed,repeat,cpu,limit,as_limit,affinity,batch):
    """Drain bounded stdout without validation latency in the timestamp path.
    Stderr goes to a temporary file, parsed only after the process stops.
    """
    result=dict(solver_id=sid,dataset=case['id'],seed=seed,repeat=repeat,batch=batch,cpu=cpu,
                first_cost=None,first_feasible_s=None,best_at={k:None for k in NAMES},final_best=None,
                runtime_s=0.,valid_candidates=0,invalid_candidates=0,improvements=0,timed_out=False,
                return_code=None,first_problem=None,launch_error=None,output_limit=None,profile=None)
    env=os.environ.copy();env['QUBO_SEED']=str(seed);env['PYTHONHASHSEED']=str(seed%2**32)
    env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    cmd=[sys.executable,'-u',str(solver)]
    if affinity and cpu is not None:cmd=['taskset','-c',str(cpu)]+cmd
    if as_limit:cmd=['prlimit',f'--as={512*1024*1024}:{512*1024*1024}','--']+cmd
    lines=[]
    with tempfile.TemporaryFile() as err:
        start=time.monotonic()
        try:
            p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,env=env,bufsize=0)
        except OSError as e:
            result['launch_error']=str(e);return result
        def writer():
            try:
                view=memoryview(data)
                while view:
                    written=p.stdin.write(view)
                    if not written:break
                    view=view[written:]
            except (OSError,ValueError):pass
            finally:
                try:p.stdin.close()
                except OSError:pass
        def reader():
            total=count=0;pending=bytearray();stopped=False
            try:
                while True:
                    chunk=os.read(p.stdout.fileno(),65536)
                    if not chunk:break
                    at=time.monotonic()-start
                    if stopped:continue
                    remaining=MAX_BYTES-total
                    if len(chunk)>remaining:
                        chunk=chunk[:remaining];stopped=True;result['output_limit']='bytes'
                    total+=len(chunk);pending.extend(chunk)
                    while True:
                        end=pending.find(b'\n')
                        if end<0:break
                        if count>=MAX_LINES or end+1>MAX_LINE:
                            stopped=True;result['output_limit']='lines' if count>=MAX_LINES else 'line_bytes';pending.clear();break
                        count+=1
                        lines.append((at,bytes(pending[:end+1])));del pending[:end+1]
                    if len(pending)>MAX_LINE:
                        stopped=True;result['output_limit']='line_bytes';pending.clear()
                # Judge protocol requires a complete JSON per line; a complete final
                # line without LF is accepted at EOF, but partial JSON is invalid.
                if pending and not stopped and count<MAX_LINES and len(pending)<=MAX_LINE:
                    lines.append((time.monotonic()-start,bytes(pending)))
                elif pending and not stopped:result['output_limit']='lines'
            except OSError as e:result['first_problem']='stdout read: '+str(e)
        wt=threading.Thread(target=writer,daemon=True);rt=threading.Thread(target=reader,daemon=True)
        rt.start();wt.start()
        try:
            p.wait(timeout=max(0,limit-(time.monotonic()-start)))
        except subprocess.TimeoutExpired:
            result['timed_out']=True;p.kill();p.wait()
        finally:
            result['runtime_s']=time.monotonic()-start;result['return_code']=p.returncode
            wt.join(timeout=1);rt.join(timeout=1)
            if rt.is_alive():result['first_problem']='stdout did not close';p.stdout.close()
            else:p.stdout.close()
        # Bounded captured stderr. The dev profiler writes one JSON record at exit.
        size=err.seek(0,2);err.seek(max(0,size-2*1024*1024));stderr=err.read().decode('utf-8','replace')
        for line in stderr.splitlines():
            if line.startswith(PROFILE_PREFIX):
                try:result['profile']=json.loads(line[len(PROFILE_PREFIX):])
                except ValueError:result['profile_error']='invalid profile JSON'
        other_stderr='\n'.join(line for line in stderr.splitlines() if not line.startswith(PROFILE_PREFIX))
        if other_stderr:result['stderr_tail']=other_stderr[-4000:]
    for at,line in lines:
        if at>limit:continue
        try:cost=parse_cost(line,instance)
        except (ValueError,TypeError,KeyError,RecursionError,UnicodeError,OverflowError) as e:
            result['invalid_candidates']+=1
            if result['first_problem'] is None:result['first_problem']=str(e)
            continue
        result['valid_candidates']+=1
        if result['first_cost'] is None:result['first_cost']=cost;result['first_feasible_s']=at
        if result['final_best'] is None or cost<result['final_best']:
            if result['final_best'] is not None:result['improvements']+=1
            result['final_best']=cost
        for k,t in zip(NAMES,CHECKPOINTS):
            if at<=t and t<=limit and (result['best_at'][k] is None or cost<result['best_at'][k]):result['best_at'][k]=cost
    return result


def quality(b,c):return 0. if c is None else 100*b/(b+c)


def seed_scores(rows,b,limit):
    """Median quality at each checkpoint for repeated identical seeds."""
    groups=defaultdict(list)
    for r in rows:groups[r['seed']].append(r)
    out={}
    for seed,rs in groups.items():
        if limit<10:continue
        q=[st.median(quality(b,r['best_at'][k]) for r in rs) for k in NAMES[2:]]
        out[seed]=sum(w*v for w,v in zip(WEIGHTS,q))
    return out


def summarize(raw,against=None):
    cfg=raw['configuration'];ids=list(cfg['solvers']);base=against or cfg['baseline_id'];assert base in ids
    limit=cfg['time_limit_s'];cases=raw['cases'];results=raw['results'];detail={}
    diagnostic=cfg.get('profile_mode',False) or any(r.get('profile') for ss in results.values() for rr in ss.values() for r in rr)
    for c in cases:
        name=c['id'];b=c['reference'];rs=results.get(name,{})
        if any(len(rs.get(sid,[]))!=cfg['n']*cfg['m']*cfg['repeats'] for sid in ids):continue
        score_limit=0 if diagnostic or c['split']=='edges' else limit
        base_scores=seed_scores(rs[base],b,score_limit);detail[name]={}
        for sid in ids:
            rr=rs[sid];sc=seed_scores(rr,b,score_limit);deltas=[sc[s]-base_scores[s] for s in sorted(sc)]
            costs=[r['final_best'] for r in rr if r['final_best'] is not None]
            by_seed=defaultdict(list)
            for r in rr:by_seed[r['seed']].append(r)
            passed=sum(sum(r['final_best'] is not None for r in g)>len(g)//2 for g in by_seed.values())
            d=dict(passed_seeds=passed,total_seeds=len(by_seed),runs=len(rr),valid=len(costs),timeouts=sum(r['timed_out'] for r in rr),
                   crashes=sum(r['return_code'] not in (0,None) and not r['timed_out'] for r in rr),
                   launch_errors=sum(r['launch_error'] is not None for r in rr),invalid=sum(r['invalid_candidates'] for r in rr),
                   output_limits=sum(r['output_limit'] is not None for r in rr),
                   mean_cost=st.mean(costs) if costs else None,median_cost=st.median(costs) if costs else None,
                   sd_cost=st.stdev(costs) if len(costs)>1 else None,best=min(costs,default=None),
                   first_feasible=st.mean(r['first_feasible_s'] for r in rr if r['first_feasible_s'] is not None) if costs else None,
                   score=st.mean(sc.values()) if sc else None,delta=st.mean(deltas) if deltas else None,
                   seed_deltas=deltas,wins=sum(x>1e-10 for x in deltas),ties=sum(abs(x)<=1e-10 for x in deltas),losses=sum(x< -1e-10 for x in deltas),
                   checkpoint_quality={k:st.mean(st.median(quality(b,r['best_at'][k]) for r in g) for g in by_seed.values()) if t<=limit else None for k,t in zip(NAMES,CHECKPOINTS)},
                   checkpoint_cost={k:st.mean(v) if (v:=[r['best_at'][k] for r in rr if r['best_at'][k] is not None]) else None for k in NAMES})
            if 'optimum' in c:
                d['optimal_runs']=sum(v==c['optimum'] for v in costs)
                d['below_optimum']=sum(v<c['optimum'] for v in costs)
            detail[name][sid]=d
    # Equal weight per INSTANCE; split reports separate. Case bootstrap, not seed-only pseudoreplication.
    splits={}
    for split in ('cloud','train','holdout','edges'):
        chosen=[c for c in cases if c['split']==split and c['id'] in detail]
        if not chosen:continue
        splits[split]={}
        for sid in ids:
            ds=[detail[c['id']][sid] for c in chosen];v=[d['delta'] for d in ds if d['delta'] is not None]
            ci=None
            if len(v)>1 and split in ('train','holdout'):
                rng=random.Random(74321); samples=sorted(st.mean(rng.choices(v,k=len(v))) for _ in range(3000));ci=[samples[75],samples[2924]]
            splits[split][sid]=dict(cases=len(ds),runs=sum(d['runs'] for d in ds),valid=sum(d['valid'] for d in ds),
                 timeouts=sum(d['timeouts'] for d in ds),crashes=sum(d['crashes'] for d in ds),invalid=sum(d['invalid'] for d in ds),
                 launch_errors=sum(d['launch_errors'] for d in ds),output_limits=sum(d['output_limits'] for d in ds),
                 passed_seeds=sum(d['passed_seeds'] for d in ds),total_seeds=sum(d['total_seeds'] for d in ds),
                 checkpoint_quality={k:st.mean(d['checkpoint_quality'][k] for d in ds) if ds[0]['checkpoint_quality'][k] is not None and not diagnostic else None for k in NAMES},
                 score=st.mean(d['score'] for d in ds) if v and split!='edges' else None,
                 delta=st.mean(v) if v and split!='edges' else None,case_bootstrap95=ci,
                 case_wins=sum(x>1e-10 for x in v),case_ties=sum(abs(x)<=1e-10 for x in v),case_losses=sum(x< -1e-10 for x in v),
                 optimal_runs=sum(d.get('optimal_runs',0) for d in ds),below_optimum=sum(d.get('below_optimum',0) for d in ds))
    return dict(against=base,splits=splits,detail=detail,diagnostic=diagnostic)


def fmt(v,n=3):return '—' if v is None else f'{v:.{n}f}'
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(map(str,row))+' |' for row in rows])


def report(raw,against=None):
    s=summarize(raw,against);cfg=raw['configuration'];ids=list(cfg['solvers']);lines=['# Cloud benchmark',
        f"\nAgainst: {s['against']}; suite={cfg['suite']}; n={cfg['n']}, m={cfg['m']}, repeats={cfg['repeats']}; limit={cfg['time_limit_s']}s; seeds={cfg['seed_start']}..{cfg['seed_start']+cfg['n']*cfg['m']-1}",
        f"Python {cfg['python']}; CPU affinity={cfg['cpus']}; RLIMIT_AS={cfg['as_limit']}; profile runs={s['diagnostic']}; complete={raw.get('complete',False)}",
        'Scores are local proxies, never judge predictions. Fixed reference per case; missing checkpoint = 0. Median per checkpoint across repeats, then mean across seeds, then equal mean across instances. Train/holdout/cloud separate. Exact diagnostics excluded. Bootstrap resamples instances within split, exploratory only.',
        'Timed-out process retains valid candidates emitted before cutoff. Averages of costs are conditional on valid output; ranking includes missing outputs as zero. Short-limit runs have no contest score. Profile runs are diagnostic only; scoring disabled when profiling is detected.']
    for split,ss in s['splits'].items():
        lines.append('\n## '+split)
        if split=='edges':
            lines.append(table(['Solver','Valid','Optimal','Below optimum','Timeout','Crash','Invalid lines','Output limits'],[[i,f"{d['valid']}/{d['runs']}",d['optimal_runs'],d['below_optimum'],d['timeouts'],d['crashes'],d['invalid'],d['output_limits']] for i,d in ss.items()]))
        else:
            ranked=sorted(ss,key=lambda i:(ss[i]['delta'] is not None,ss[i]['delta'] or 0),reverse=True)
            lines.append(table(['Solver','Proxy Q','ΔQ','Q1','Q3','Q10','Case W/T/L','Case bootstrap95','Valid','Passed seeds','Timeout','Crash','Invalid','Limits'],[[i,fmt(d['score']),fmt(d['delta'],4),*[fmt(d['checkpoint_quality'][k]) for k in NAMES[2:]],f"{d['case_wins']}/{d['case_ties']}/{d['case_losses']}",str([round(v,4) for v in d['case_bootstrap95']]) if d['case_bootstrap95'] else '—',f"{d['valid']}/{d['runs']}",f"{d['passed_seeds']}/{d['total_seeds']}",d['timeouts'],d['crashes'],d['invalid'],d['output_limits']] for i in ranked for d in [ss[i]]]))
        lines.append('')
        rows=[]
        for c in raw['cases']:
            name=c['id']
            if c['split']!=split or name not in s['detail']:continue
            for i in ids:
                d=s['detail'][name][i];rows.append([name,i,f"{d['valid']}/{d['runs']}",fmt(d['first_feasible'],3),fmt(d['checkpoint_cost']['Q1'],1),fmt(d['checkpoint_cost']['Q3'],1),fmt(d['mean_cost'],1),fmt(d['best'],0),fmt(d['delta'],4),f"{d['wins']}/{d['ties']}/{d['losses']}",str(d.get('optimal_runs','—'))])
        lines.append(table(['Case','Solver','Valid','First feasible s','C1 mean','C3 mean','Final mean','Best','ΔQ','Seed W/T/L','Exact hits'],rows))
    lines.extend(['\n## Solver hashes',table(['ID','SHA-256','Path'],[[i,x['sha256'],x['path']] for i,x in cfg['solvers'].items()])])
    return '\n\n'.join(lines)+'\n'


def profile_report(raw):
    rows=[]; groups=defaultdict(list)
    for case,solvers in raw['results'].items():
        for sid,rs in solvers.items():
            for r in rs:
                p=r.get('profile')
                if not p:continue
                for phase,ops in p['operators'].items():
                    for op,d in ops.items():groups[case,sid,phase,op].append(d)
    for (case,sid,phase,op),ds in sorted(groups.items()):
        get=lambda k:sum(d.get(k,0) for d in ds)
        calls=get('calls');cand=get('candidates');samples=get('proposal_samples');commit_samples=get('commit_samples');accepted=get('accepted');avg=get('proposal_ns')/samples/1000 if samples else None
        rows.append([case,sid,phase,op,calls,fmt(100*cand/max(1,calls),1),fmt(100*accepted/max(1,cand),1),fmt(avg,2),fmt(get('commit_ns')/commit_samples/1000 if commit_samples else None,2),samples,fmt(avg*calls/1000 if avg is not None else None,1),get('best_updates'),fmt(get('best_gain'),1),fmt(get('negative_de'),1)])
    stages=[];initial=[];segments=[]
    for case,solvers in raw['results'].items():
        for sid,rs in solvers.items():
            ps=[r['profile'] for r in rs if r.get('profile')]
            if not ps:continue
            initial.append([case,sid,len(ps),sum(p['greedy_attempts'] for p in ps),sum(p['greedy_feasible'] for p in ps),fmt(st.mean(p.get('peak_rss_bytes',0)/2**20 for p in ps),1),fmt(st.mean(p.get('qubo_row_entries',0) for p in ps),0)])
            for phase in range(1,5):
                ss=[seg for p in ps for seg in p['segments'] if seg['phase']==phase]
                if ss:
                    it=sum(seg['iterations'] for seg in ss);elapsed=sum(seg['wall_s'] for seg in ss)
                    segments.append([case,sid,phase,len(ss),it,fmt(elapsed,3),fmt(it/max(1e-9,elapsed),0),sum(seg['reason']=='stagnation' for seg in ss)])
            for stage in sorted({k for p in ps for k in p['stages']}):
                vals=[p['stages'][stage]['cpu_ns']/1e6 for p in ps if stage in p['stages']]
                stages.append([case,sid,stage,len(vals),fmt(st.mean(vals),2)])
    if not initial:return None
    return '# Dev profiling (not a speed benchmark)\n\nSampled CPU time includes timer overhead; estimated operator total is mean sampled time × calls. Stages may overlap (load/kick inside annealing). Missing profile = process ended without final diagnostic record.\n\n'+table(['Case','Solver','Runs with profile','Greedy attempts','Greedy feasible','Peak RSS MiB mean','QUBO row entries mean'],initial)+'\n\n'+table(['Case','Solver','Phase','Segments','Iterations','Wall s','Iterations/s','Stagnation stops'],segments)+'\n\n'+table(['Case','Solver','Phase','Operator','Calls','Proposed %','Accepted / proposed %','Proposal CPU μs','Commit CPU μs','Time samples','Estimated proposal CPU ms','Best updates','Best gain','Σ negative ΔE'],rows)+'\n\n'+table(['Case','Solver','Stage','Runs','Mean CPU ms'],stages)+'\n'


def save_json(path,raw):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(raw,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,path)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('solver_specs',nargs='*',help='ID PATH pairs')
    p.add_argument('--suite',choices=('quick','cloud','train','holdout','edges','all'),default='train');p.add_argument('--case',nargs='+',default=[],help='case IDs or family glob patterns; put after solver pairs')
    p.add_argument('--list',action='store_true');p.add_argument('--rank',type=Path);p.add_argument('--against')
    p.add_argument('--n',type=int,default=None,help='parallel seeds; default up to 4, respecting available CPUs');p.add_argument('--m',type=int,default=1);p.add_argument('--repeats',type=int,default=1,choices=(1,3));p.add_argument('--seed-start',type=int,default=41000)
    p.add_argument('--time-limit',type=float,default=10.);p.add_argument('--cpu-reserve',type=int,default=2);p.add_argument('--no-affinity',action='store_true');p.add_argument('--no-memory-limit',action='store_true')
    p.add_argument('--result-dir',type=Path,default=ROOT/'results');p.add_argument('--data-dir',type=Path,default=ROOT/'cloud');p.add_argument('--datasets-dir',type=Path,default=ROOT/'datasets');p.add_argument('--profile',action='store_true',help='diagnostic run; do not compare score with clean solver')
    a=p.parse_args()
    if a.rank:
        raw=read_json(a.rank)
        if a.against and a.against not in raw['configuration']['solvers']:p.error('unknown --against solver')
        print(report(raw,a.against));return 0
    if a.n is None:
        available=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 1)
        a.n=max(1,min(4,available-a.cpu_reserve))
    try:cases=load_cases(a.datasets_dir,a.data_dir,a.suite,a.case)
    except (ValueError,OSError,KeyError) as e:p.error(str(e))
    if a.list:
        for c in cases:print(f"{c['id']:27} {c['split']:8} {c['family']:18} S={c.get('services','?')} N={c.get('nodes','?')} B={c['reference']}")
        return 0
    if not a.solver_specs or len(a.solver_specs)%2:p.error('provide ID PATH pairs')
    if a.n<1 or a.m<1 or a.cpu_reserve<0 or a.seed_start<0 or not math.isfinite(a.time_limit) or not 0<a.time_limit<=10:p.error('invalid run configuration')
    solvers={}
    for sid,path in zip(a.solver_specs[::2],a.solver_specs[1::2]):
        path=Path(path).resolve()
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,40}',sid) or sid in solvers or not path.is_file():p.error('invalid solver ID/path: '+sid+' '+str(path))
        solvers[sid]=dict(path=str(path),sha256=sha(path),size_bytes=path.stat().st_size)
        if path.stat().st_size>128*1024:print('WARNING: exceeds contest file size:',path,file=sys.stderr)
    ids=list(solvers);base=a.against or ids[0]
    if base not in ids:p.error('--against must name a solver')
    affinity=not a.no_affinity and bool(shutil.which('taskset')) and hasattr(os,'sched_getaffinity')
    if not affinity:print('WARNING: process affinity not enforced',file=sys.stderr)
    try:cpus=cpus_for(a.n,a.cpu_reserve) if affinity else [None]*a.n
    except ValueError as e:p.error(str(e))
    as_limit=not a.no_memory_limit and bool(shutil.which('prlimit'))
    if not as_limit:print('WARNING: 512 MiB RLIMIT_AS not enforced',file=sys.stderr)
    cfg=dict(suite=a.suite,n=a.n,m=a.m,repeats=a.repeats,time_limit_s=a.time_limit,seed_start=a.seed_start,baseline_id=base,
             cpus=cpus,as_limit=as_limit,profile_mode=a.profile,python=sys.version,platform=platform.platform(),solvers=solvers,
             manifest_sha256=sha(a.datasets_dir/'manifest.json'),profile_env={k:os.environ[k] for k in ('QUBO_PROFILE_SOURCE','QUBO_PROFILE_SAMPLE','QUBO_PROFILE_LIMIT','QUBO_CPROFILE') if k in os.environ})
    raw=dict(configuration=cfg,cases=cases,results={},complete=False)
    a.result_dir.mkdir(parents=True,exist_ok=True);stem='test_'+ '_'.join(ids)
    if len(stem)>130:stem=stem[:100]+'_'+hashlib.sha256(stem.encode()).hexdigest()[:10]
    stem+=f'_{a.suite}_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f');out=a.result_dir/(stem+'.json')
    print(f'{len(cases)} cases × {len(ids)} solvers × {a.n*a.m*a.repeats} runs = {len(cases)*len(ids)*a.n*a.m*a.repeats} subprocesses; CPU {cpus}; result {out}',flush=True)
    save_json(out,raw)
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.n) as pool:
        for ci,c in enumerate(cases):
            name=c['id'];path=Path(c['path']);data=path.read_bytes().removeprefix(b'\xef\xbb\xbf');instance=read_json(path)
            rr=raw['results'][name]={sid:[] for sid in ids}
            for batch in range(a.m):
                for repeat in range(a.repeats):
                    offset=(ci+batch+repeat)%len(ids)
                    for sid in ids[offset:]+ids[:offset]:
                        print(f'[{ci+1}/{len(cases)} {name}] {sid} batch {batch+1}/{a.m} repeat {repeat+1}/{a.repeats}',flush=True)
                        fs=[pool.submit(run_one,sid,Path(solvers[sid]['path']),c,data,instance,a.seed_start+batch*a.n+i,repeat,cpus[i],a.time_limit,as_limit,affinity,batch) for i in range(a.n)]
                        rr[sid].extend(f.result() for f in fs);save_json(out,raw)
            if any(sha(Path(x['path']))!=x['sha256'] for x in solvers.values()):raise RuntimeError('solver changed during benchmark; partial results retained')
    raw['complete']=True;raw['summary']=summarize(raw);save_json(out,raw);out.with_suffix('.md').write_text(report(raw),encoding='utf-8')
    pr=profile_report(raw)
    if pr:out.with_name(out.stem+'_profile.md').write_text(pr,encoding='utf-8')
    print('Saved:',out,flush=True)
    for split,ss in raw['summary']['splits'].items():
        print(split,[(sid,fmt(d['delta'],4),f"{d['valid']}/{d['runs']}") for sid,d in ss.items()])
    return 0

if __name__=='__main__':raise SystemExit(main())
