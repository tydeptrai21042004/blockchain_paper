"""Independent structural/resource audit, NOT a cryptographic security proof.

All valid tree paths are enumerated; expected cost uses the supplied routing
prior, not a distribution over arbitrary malicious responses. Costs exclude
unmodeled protocol overhead, invalid messages and timeouts.
"""
from fractions import Fraction as F
from itertools import combinations, product
from .exact import normalize_weight_fractions, as_fraction
from .round_budget import route_first_disagreement


def audit_policy(instance, policy, weights=None, *, label=None, budget=None, round_cap=None):
    p=normalize_weight_fractions(instance.n,weights)
    visited=set();paths=[];nodes=[]
    def walk(i,j,cost,depth):
        interval=(i,j)
        if interval in visited or interval not in policy:raise ValueError(f'invalid/missing policy node {interval}')
        visited.add(interval);a=policy[interval]
        if a.kind=='settle':
            matches=[x for x in instance.terminals(i,j) if x.action_id==a.action_id]
            if len(matches)!=1 or a.cuts:raise ValueError(f'invalid terminal {interval}')
            total=cost+matches[0].cost
            paths.append((i,j,total,depth))
            nodes.append({'interval':[i,j],'kind':a.kind,'action':a.action_id,'cost':str(matches[0].cost),'cuts':[]})
        elif a.kind=='query':
            matches=[x for x in instance.queries(i,j) if x.action_id==a.action_id]
            if len(matches)!=1 or matches[0].cuts!=a.cuts:raise ValueError(f'invalid query {interval}')
            q=matches[0];points=(i,)+q.cuts+(j,)
            if not q.cuts or tuple(sorted(set(points)))!=points:raise ValueError('invalid partition')
            nodes.append({'interval':[i,j],'kind':a.kind,'action':a.action_id,'cost':str(q.cost),'cuts':list(q.cuts)})
            for l,r in zip(points,points[1:]):
                if not 0<r-l<j-i:raise ValueError('nonshrinking branch')
                walk(l,r,cost+q.cost,depth+1)
        else:raise ValueError('unknown action kind')
    walk(0,instance.n,F(0),0)
    if visited!=set(policy):raise ValueError('unreachable policy nodes')
    coverage=[0]*instance.n
    for i,j,_,_ in paths:
        for t in range(i,j):coverage[t]+=1
    if coverage!=[1]*instance.n:raise ValueError('terminal paths do not partition fault positions')
    W=max(c for _,_,c,_ in paths);E=sum((c*sum(p[i:j]) for i,j,c,_ in paths),F(0));D=max(d for *_,d in paths)
    if label is not None and (W,E,D)!=(label.worst_exact,label.mass_exact,label.max_rounds):raise ValueError('policy label mismatch')
    if budget is not None and W>as_fraction(budget):raise ValueError('budget violation')
    if round_cap is not None and D>round_cap:raise ValueError('round violation')
    return {'W':W,'E':E,'D':D,'nodes':nodes,'paths':[{'interval':[i,j],'cost':str(c),'rounds':d} for i,j,c,d in paths]}


def routing_validation(n=12,arity=4):
    rows=[]
    for length in range(2,n+1):
        for k in range(1,min(arity,length)):
            count=0
            for i in range(n-length+1):
                j=i+length
                for cuts in combinations(range(i+1,j),k):
                    points=(i,)+cuts+(j,)
                    for bits in product((False,True),repeat=k):
                        ag=dict(zip(points,(True,)+bits+(False,)))
                        l,r=route_first_disagreement(i,j,cuts,ag)
                        expected=points[1+(bits+(False,)).index(False)]
                        if r!=expected or not (ag[l] and not ag[r] and 0<r-l<length):raise ValueError('routing invariant failed')
                        count+=1
            rows.append({'length':length,'internal_cuts':k,'cases':count,'passed':count})
    return rows
