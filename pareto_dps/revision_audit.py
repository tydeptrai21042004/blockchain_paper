"""Reproduce revision evidence from an unchanged action-cost table."""
import json
from fractions import Fraction as F
from pathlib import Path
from .campaign import synthetic, prior, choose, restrict, constant_instance, write_csv
from .dps import solve_pareto_dps as solve, solve_scalar_dps, reconstruct_dps_policy
from .budget_dps import solve_budget
from .round_budget import solve_round_budget
from .exhaustive_oracle import exhaustive_cost_depth
from .security_audit import audit_policy, routing_validation
from .recent_baselines import atomic_policy, bruno_budget_policy


def run_audit(data,out,quick=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('audit directory must be empty')
    tables={k:[] for k in ('security_audit','minimax_tiebreak_audit','budget_round_validation','frontier','comparison','budget')}
    certificates=[]
    def add(k,**row):tables[k].append(row)
    def check(model,policy,w,common,method,label=None,budget=None,cap=None):
        z=audit_policy(model,policy,w,label=label,budget=budget,round_cap=cap)
        row=dict(**common,method=method,W_exact=str(z['W']),E_exact=str(z['E']),D=z['D'],budget_exact='' if budget is None else str(budget),round_cap='' if cap is None else cap,valid=True)
        add('security_audit',**row)
        certificates.append(dict(**row,weights=[str(x) for x in model_weights(model.n,w)],nodes=z['nodes'],paths=z['paths']))
        return z
    from .exact import normalize_weight_fractions as model_weights
    for name,inst in data:
        for pk in ('uniform','front','back','cost'):
            w=prior(inst,pk);r=solve(inst,w);s=solve_scalar_dps(inst,w).selected;W=r.selected.worst_exact;E=r.selected.mass_exact
            common=dict(trace=name,source=inst.metadata['source'],prior=pk,scenario='synthetic' if inst.metadata['source']=='synthetic' else 'batch_measured')
            def record(method,model,policy,label=None,ref=r,ctx=common):
                z=check(model,policy,w,ctx,method,label)
                if choose(ref,z['W']) is None or choose(ref,z['W']).mass_exact>z['E']:raise ValueError('matched-budget dominance failed')
                add('comparison',**ctx,method=method,W=float(z['W']),E=float(z['E']),W_ratio=float(z['W']/ref.selected.worst_exact),E_ratio=float(z['E']/ref.selected.mass_exact))
                return z
            record('Pareto-DPS',inst,reconstruct_dps_policy(r.selected),r.selected)
            record('No Pareto (scalar)',inst,reconstruct_dps_policy(s),s)
            if s.worst_exact!=W or s.mass_exact<E:raise ValueError('minimax audit failed')
            add('minimax_tiebreak_audit',**common,W_scalar=str(s.worst_exact),W_proposal=str(W),E_scalar=str(s.mass_exact),E_proposal=str(E),same_minimax=True,saving_pct=float(100*(1-E/s.mass_exact)) if s.mass_exact else 0,scalar_tiebreak='settle, local rounds, action id, cuts',rounds_scalar=s.max_rounds,rounds_proposal=r.selected.max_rounds)
            for method,model in [('Binary only',restrict(inst,arity=2)),('Atomic stop',restrict(inst,atomic=True)),('Fixed midpoint',restrict(inst,arity=2,midpoint=True))]:
                z=solve(model,w).selected;record(method,model,reconstruct_dps_policy(z),z)
            for method in ('odt_greedy_2026','bold_bisection_2024','tao_fixed_partition_2026'):
                record(method,inst,atomic_policy(inst,w,method,arity=min(4,inst.n)))
            ci=constant_instance(inst);cr=solve(ci,w);ctx=dict(common,scenario='constant_binary')
            record('Pareto-DPS',ci,reconstruct_dps_policy(cr.selected),cr.selected,cr,ctx)
            record('bruno_budget_2026',ci,bruno_budget_policy(ci,w),ref=cr,ctx=ctx)
            for ix,x in enumerate(r.root_frontier):
                check(inst,reconstruct_dps_policy(x),w,common,f'frontier_{ix}',x,budget=x.worst_exact)
                add('frontier',**common,W=float(x.worst_exact),E=float(x.mass_exact),W_ratio=float(x.worst_exact/W),E_ratio=float(x.mass_exact/E))
            for delta in (0,.25,.5,1,2,5,10,20):
                B=W*(1+F(str(delta))/100);x=choose(r,B)
                z=solve_budget(inst,B,w)
                if z is None or z.mass_exact!=x.mass_exact:raise ValueError('budget cross-check failed')
                check(inst,reconstruct_dps_policy(z),w,common,f'budget_{delta}',z,budget=B)
                add('budget',**common,delta_pct=delta,saving_pct=float(100*(1-x.mass_exact/E)))
            if pk=='uniform':
                for cap in range(min(inst.n,7)):
                    z=solve_round_budget(inst,cap,w)
                    if z is not None:
                        b=solve_budget(inst,z.worst_exact,w,cap)
                        if b is None or b.mass_exact!=z.mass_exact:raise ValueError('round cross-check failed')
                        check(inst,reconstruct_dps_policy(b),w,common,f'round_{cap}',b,budget=z.worst_exact,cap=cap)
        print('Revision audited',name,flush=True)
    for n in range(3,6 if quick else 7):
        for seed in range(2 if quick else 10):
            inst=synthetic(n,seed,arity=3,variable=True);w=[(i+seed)%4 for i in range(n)]
            triples=exhaustive_cost_depth(inst,w)
            for cap in range(n):
                for B in sorted({F(0)}|{a for a,_,_ in triples}):
                    expected=min((e for a,e,d in triples if a<=B and d<=cap),default=None)
                    z=solve_budget(inst,B,w,cap);actual=None if z is None else z.mass_exact
                    if expected!=actual:raise ValueError('independent exhaustive budget oracle mismatch')
                    if z is not None:audit_policy(inst,reconstruct_dps_policy(z),w,label=z,budget=B,round_cap=cap)
                    add('budget_round_validation',source='synthetic',n=n,seed=seed,budget_exact=str(B),round_cap=cap,expected=str(expected),actual=str(actual),match=True)
    routing=routing_validation();write_csv(out/'routing_validation.csv',routing)
    for k,v in tables.items():write_csv(out/(k+'.csv'),v)
    (out/'policy_certificates.json').write_text(json.dumps(certificates,indent=2))
    summary=dict(status='complete',scope='valid modeled paths and exact supplied costs; not cryptographic or protocol security',trace_sources=sorted({inst.metadata['source'] for _,inst in data}),traces=len(data),policy_checks=len(certificates),routing_checks=sum(x['cases'] for x in routing),root_routing_checks=sum(x['cases'] for x in routing if x['length']==12),budget_round_checks=len(tables['budget_round_validation']),minimax_checks=len(tables['minimax_tiebreak_audit']))
    (out/'security_summary.json').write_text(json.dumps(summary,indent=2));return summary
