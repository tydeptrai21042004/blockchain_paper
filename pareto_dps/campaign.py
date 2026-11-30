"""One proposal, mechanism ablations, literature baselines and exactness checks."""
from __future__ import annotations
import csv,json,random,time,tracemalloc,hashlib
from pathlib import Path
from fractions import Fraction as F
from itertools import combinations,product
from types import SimpleNamespace
from statistics import median
from .dps import VerificationInstance,TerminalActionSpec as T,QueryActionSpec as Q,solve_pareto_dps as solve,solve_scalar_dps,reconstruct_dps_policy,evaluate_dps_fault
from .budget_dps import solve_budget
from .round_budget import solve_round_budget
from .robust_dps import reprice,evaluate
from .recent_baselines import atomic_policy,bruno_budget_policy,SOURCES
from .exhaustive_oracle import exhaustive_frontier
from .threshold_merge import threshold_children

def synthetic(n,seed,eta=20,q=3,span=4,arity=2,variable=False):
    rng=random.Random(seed);a=[rng.randint(1,eta) for _ in range(n)]
    terms={(i,j):(T('native',max(1,sum(a[i:j])-rng.randint(0,min(j-i-1,sum(a[i:j])-1)))),) for i in range(n) for j in range(i+1,min(n,i+span)+1)}
    qs={(i,j):tuple(Q('q@'+','.join(map(str,c)),c,q*len(c)+(sum(c)%3 if variable else 0)) for m in range(1,min(arity,j-i)) for c in combinations(range(i+1,j),m)) for i in range(n) for j in range(i+1,n+1)}
    return VerificationInstance(n,terms,lambda i,j:qs[i,j],{'source':'synthetic'})

def restrict(inst,arity=4,atomic=False,midpoint=False):
    return VerificationInstance(inst.n,{k:v for k,v in inst.terminal_actions.items() if not atomic or k[1]-k[0]==1},lambda i,j:tuple(a for a in inst.queries(i,j) if len(a.cuts)<arity and (not midpoint or a.cuts==((i+j)//2,))),inst.metadata)

def pairs(r):return {(x.worst_exact,x.mass_exact) for x in r.root_frontier}
def verify(inst,w=None):
    a=solve(inst,w);b=solve(inst,w,method='cartesian');assert all({(x.worst_exact,x.mass_exact) for x in v}=={(x.worst_exact,x.mass_exact) for x in b.frontier[k]} for k,v in a.frontier.items())
    assert pairs(a)==exhaustive_frontier(inst,w);assert a.selected.worst_exact==solve_scalar_dps(inst,w).optimum_exact
    for x in a.root_frontier:
        assert solve_budget(inst,x.worst_exact,w).mass_exact==x.mass_exact
        assert evaluate(inst,reconstruct_dps_policy(x),w)[:2]==(x.worst_exact,x.mass_exact)
    return a

def load_measured(directory,span,arity):
    directory=Path(directory)
    def read(name):
        with (directory/name).open() as f:return list(csv.DictReader(f))
    rawq=read('queries.csv');q={tuple(map(int,r['cuts'].split(','))):int(r['cycles']) for r in rawq};expected={c for m in range(1,arity) for c in combinations(range(1,12),m)}
    if len(q)!=len(rawq) or set(q)!=expected or min(q.values())<=0:raise ValueError('Incomplete/invalid measured query table')
    raw=read('terminals.csv');data=[]
    expected_t={(i,i+l) for l in range(1,span+1) for i in range(13-l)}
    for name in sorted({r['trace'] for r in raw}):
        subset=[r for r in raw if r['trace']==name];terms={(int(r['i']),int(r['j'])):(T('native',int(r['cycles'])),) for r in subset}
        if len(terms)!=len(subset) or set(terms)!=expected_t or any(a[0].cost<=0 for a in terms.values()):raise ValueError('Incomplete measured terminal table: '+name)
        qs={(i,j):tuple(Q('q@'+','.join(map(str,c)),c,q[c]) for m in range(1,min(arity,j-i)) for c in combinations(range(i+1,j),m)) for i in range(12) for j in range(i+1,13)}
        data.append((name,VerificationInstance(12,terms,lambda i,j,qs=qs:qs[i,j],{'source':'public_dataset_ckb','dataset':subset[0]['dataset']})))
    if not data:raise ValueError('no measured traces')
    return data

def prior(inst,kind):
    if kind=='uniform':return [1]*inst.n
    if kind=='front':return list(range(inst.n,0,-1))
    if kind=='back':return list(range(1,inst.n+1))
    if kind=='cost':return [inst.terminals(i,i+1)[0].cost for i in range(inst.n)]
    raise ValueError(kind)

def choose(r,b):return min((x for x in r.root_frontier if x.worst_exact<=b),key=lambda x:(x.mass_exact,x.worst_exact),default=None)
def constant_instance(inst):
    q=median([a.cost for a in inst.queries(0,inst.n) if len(a.cuts)==1]);return reprice(restrict(inst,arity=2),lambda kind,i,j,a:q/a.cost if kind=='query' and a.cost else 1)

def write_csv(path,rows):
    if not rows:raise ValueError('empty table '+str(path))
    keys=list(dict.fromkeys(k for r in rows for k in r));
    with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def run(data,out,quick=False,trials=30):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);tables={k:[] for k in ('exactness','comparison','matched_budget','frontier','budget','paths','rounds','robustness','scaling','composition','regimes','intervals','multiway','query_sensitivity')}
    def add(k,**r):tables[k].append(r)
    def flush():
        for k,v in tables.items():
            if v:write_csv(out/(k+'.csv'),v)
    (out/'STATUS.json').write_text('{"status":"running"}')
    for n in range(3,7 if quick else 9):
        for seed in range(2 if quick else 30):
            inst=synthetic(n,seed,arity=3 if n<=5 else 2,variable=True);r=verify(inst,[int((i+seed)%4) for i in range(n)])
            add('exactness',source='synthetic',n=n,seed=seed,match=True,frontier=len(r.root_frontier))
    flush();print('Exactness complete',flush=True)
    for name,inst in data:
        source=inst.metadata['source'];common={'trace':name,'source':source,'dataset':inst.metadata.get('dataset','synthetic')}
        for (i,j),a in inst.terminal_actions.items():add('intervals',**common,i=i,j=j,span=j-i,cycles=float(a[0].cost),amortization=float(a[0].cost/sum(inst.terminals(t,t+1)[0].cost for t in range(i,j))))
        for pk in ('uniform','front','back','cost'):
            w=prior(inst,pk);r=solve(inst,w);W=r.selected.worst_exact;E=r.selected.mass_exact
            def record(label,policy,category,model=inst,ref=r,scenario='batch_measured' if source!='synthetic' else 'synthetic'):
                v,e,d=evaluate(model,policy,w);base=ref.selected
                add('comparison',**common,prior=pk,scenario=scenario,method=label,category=category,W=float(v),E=float(e),W_exact=str(v),E_exact=str(e),rounds=d,W_ratio=float(v/base.worst_exact),E_ratio=float(e/base.mass_exact))
                if category=='baseline':
                    match=choose(ref,v);assert match is not None and match.mass_exact<=e
                    add('matched_budget',**common,prior=pk,scenario=scenario,method=label,budget=float(v),baseline_E=float(e),proposal_E=float(match.mass_exact),proposal_W=float(match.worst_exact),saving_pct=float(100*(1-match.mass_exact/e)) if e else 0)
                if pk=='uniform' and scenario!='constant_binary':
                    for t in range(inst.n):
                        c,depth,interval,backend=evaluate_dps_fault(model,policy,t);add('paths',**common,method=label,fault=t,cost=float(c),rounds=depth,terminal=str(interval),backend=backend)
            record('Pareto-DPS',reconstruct_dps_policy(r.selected),'proposal')
            for label,ab in [('No Pareto (scalar)',None),('Binary only',restrict(inst,arity=2)),('Atomic stop',restrict(inst,atomic=True)),('Fixed midpoint',restrict(inst,arity=2,midpoint=True))]:
                z=solve_scalar_dps(inst,w).selected if ab is None else solve(ab,w).selected;record(label,reconstruct_dps_policy(z),'ablation');assert z.worst_exact>=W
            for b in ('odt_greedy_2026','bold_bisection_2024','tao_fixed_partition_2026'):
                record(b,atomic_policy(inst,w,b,arity=min(4,inst.n)),'baseline')
            # Bruno's equal-outcome constant-cost special case only, compare both on identical repriced action set.
            ci=constant_instance(inst);cr=solve(ci,w);record('Pareto-DPS',reconstruct_dps_policy(cr.selected),'proposal',ci,cr,'constant_binary');record('bruno_budget_2026',bruno_budget_policy(ci,w),'baseline',ci,cr,'constant_binary')
            for x in r.root_frontier:add('frontier',**common,prior=pk,W=float(x.worst_exact),E=float(x.mass_exact),W_exact=str(x.worst_exact),E_exact=str(x.mass_exact),W_ratio=float(x.worst_exact/W),E_ratio=float(x.mass_exact/E))
            for delta in (0,.25,.5,1,2,5,10,20):
                b=W*(1+F(str(delta))/100);x=choose(r,b);assert x is not None;add('budget',**common,prior=pk,delta_pct=delta,W=float(x.worst_exact),E=float(x.mass_exact),saving_pct=float(100*(1-x.mass_exact/E)))
            if pk!='uniform':continue
            nominal=reconstruct_dps_policy(r.selected)
            for depth in range(0,min(inst.n,7)):
                z=solve_round_budget(inst,depth,w);add('rounds',**common,cap=depth,feasible=z is not None,W=float(z.worst_exact) if z else '',E=float(z.mass_exact) if z else '')
            for a in (2,3,4):
                ab=restrict(inst,arity=a);z=solve(ab,w).selected;add('multiway',**common,arity=a,W=float(z.worst_exact),E=float(z.mass_exact),rounds=z.max_rounds)
            for scale in (.1,.5,1,2,5):
                z=solve(reprice(inst,lambda kind,*_:F(str(scale)) if kind=='query' else 1),w).selected;add('query_sensitivity',**common,multiplier=scale,W=float(z.worst_exact),E=float(z.mass_exact))
            for ep0 in (1,2.5,5,10,20):
                ep=F(str(ep0))/100
                def risk(kind,i,j,a):return F(20+int(hashlib.sha256(f'{kind}:{i}:{j}:{a.action_id}'.encode()).hexdigest()[:8],16)%81,100)
                upper=reprice(inst,lambda kind,i,j,a:1+ep*risk(kind,i,j,a));robust=reconstruct_dps_policy(solve(upper,w).selected)
                robust_upper=evaluate(upper,robust,w)[0];nominal_upper=evaluate(upper,nominal,w)[0];assert robust_upper<=nominal_upper
                rng=random.Random(42)
                for trial in range(2 if quick else trials):
                    alt=reprice(inst,lambda kind,i,j,a:1+ep*risk(kind,i,j,a)*F(rng.randint(-100,100),100));opt=solve_scalar_dps(alt,w).optimum_exact
                    nw,ne,_=evaluate(alt,nominal,w);rw,re,_=evaluate(alt,robust,w);bound=2*ep/(1-ep);assert nw<=opt*(1+bound)
                    add('robustness',**common,epsilon_pct=ep0,trial=trial,nominal_W=float(nw),robust_W=float(rw),nominal_E=float(ne),robust_E=float(re),oracle_W=float(opt),nominal_regret=float(nw/opt-1),robust_regret=float(rw/opt-1),bound=float(bound),nominal_upper_W=float(nominal_upper),robust_upper_W=float(robust_upper),policy_changed=nominal!=robust)
        flush();print('Evaluated',name,flush=True)
    for n in ([12,24] if quick else [12,24,48,64,96]):
        for seed in range(1 if quick else 3):
            inst=synthetic(n,seed,eta=100);ref=None
            for method in ('threshold','cartesian') if n<=64 else ('threshold',):
                stats={};t=time.perf_counter();r=solve(inst,method=method,stats=stats);elapsed=time.perf_counter()-t
                if ref is None:ref=pairs(r)
                else:assert ref==pairs(r)
                # Memory measured separately from timing; cap expensive profiling at n=64.
                peak=''
                if n<=64:
                    tracemalloc.start();solve(inst,method=method);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
                add('scaling',source='synthetic',n=n,seed=seed,method=method,seconds=elapsed,peak_bytes=peak,**stats)
            flush();print('Scaling',n,seed,flush=True)
    # Abstract nondominated lists: isolate algebraic composition, not executable traces.
    for arity in (2,3,4,8):
        for size in ([4,8] if quick else [8,16,32,64,128,256,512]):
            fs=[tuple(SimpleNamespace(worst_exact=F(2*size+k+g,1),mass_exact=F(size-k,arity)) for k in range(size)) for g in range(arity)]
            t=time.perf_counter();fast=list(threshold_children(fs));elapsed=time.perf_counter()-t;fp={(h,e) for h,e,_ in fast};total=size**arity
            add('composition',source='abstract_frontiers',arity=arity,P=size,method='threshold',seconds=elapsed,candidates=len(fast),cartesian_count=total,comparison='exact_checked' if total<=1000000 else 'cartesian_skipped_limit')
            if total<=1000000:
                t=time.perf_counter();best={}
                for children in product(*fs):
                    h=max(x.worst_exact for x in children);e=sum((x.mass_exact for x in children),F(0));best[h]=min(best.get(h,e),e)
                ordered=[];m=None
                for h,e in sorted(best.items()):
                    if m is None or e<m:ordered.append((h,e));m=e
                assert fp==set(ordered);add('composition',source='abstract_frontiers',arity=arity,P=size,method='cartesian',seconds=time.perf_counter()-t,candidates=total,cartesian_count=total,comparison='exact_checked')
    for eta in ([1,20] if quick else [1,2,5,10,25,50,100]):
        for q in ([1,5] if quick else [1,2,5,10,20,50]):
            for seed in range(1 if quick else 5):
                inst=synthetic(12,seed,eta,q);z=solve(inst);s=solve_scalar_dps(inst).selected;assert z.selected.worst_exact==s.worst_exact;add('regimes',source='synthetic',eta=eta,q=q,seed=seed,W=float(z.selected.worst_exact),E=float(z.selected.mass_exact),scalar_E=float(s.mass_exact),saving_pct=float(100*(1-z.selected.mass_exact/s.mass_exact)))
    flush();(out/'baseline_sources.json').write_text(json.dumps(SOURCES,indent=2));(out/'STATUS.json').write_text(json.dumps({'status':'complete','rows':{k:len(v) for k,v in tables.items()},'trace_sources':sorted({i.metadata['source'] for _,i in data})},indent=2));return tables
