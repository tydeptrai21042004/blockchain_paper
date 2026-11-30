"""Recent paper algorithms, with explicit common-model adaptation boundaries."""
from fractions import Fraction
from .dps import DPSAction
from .exact import normalize_weight_fractions

SOURCES = {
 'odt_greedy_2026': ('Zhuo and Nagarajan, Operations Research Letters (2026), Algorithm 1', 'https://doi.org/10.1016/j.orl.2025.107370', 'Query-selection rule reproduced; restricted ordered queries, atomic identification followed by native terminal cost; original approximation bound not claimed for total dispute cost.'),
 'bold_bisection_2024': ('Alvarez et al., AFT 2024, Sections 4.2–4.3', 'https://doi.org/10.4230/LIPIcs.AFT.2024.2', 'Single-branch midpoint projection; not full challenge graph, timing, padding or staking.'),
 'tao_fixed_partition_2026': ('Yao et al., EuroSys 2026, Sections 2.2 and 5.3', 'https://doi.org/10.1145/3767295.3803612', 'Fixed N-way contiguous partition projection, balanced cuts chosen for this experiment; idealized fault routing and native terminal costs, not tolerance checks or committee voting.'),
}


def atomic_policy(instance, weights=None, method='odt_greedy_2026', arity=2):
    p = normalize_weight_fractions(instance.n,weights)
    policy = {}
    def go(i,j):
        if j-i==1:
            a=min(instance.terminals(i,j),key=lambda a:(a.cost,a.action_id))
            policy[i,j]=DPSAction('settle',a.action_id)
            return
        queries=instance.queries(i,j)
        if method=='odt_greedy_2026':
            # Eq. (1): sum conditional response probabilities * eliminated count.
            # Parent probability is constant across candidates, so omit division.
            def key(a):
                gain=sum((sum(p[l:r])*(j-i-(r-l)) for l,r in a.children(i,j)),Fraction(0))
                if sum(p[i:j])==0:
                    gain=sum((Fraction(r-l)*(j-i-(r-l)) for l,r in a.children(i,j)),Fraction(0))
                return (a.cost==0 and gain>0, gain/a.cost if a.cost else Fraction(0),tuple(-k for k in a.cuts),a.action_id)
            a=max(queries,key=key)
        else:
            m=2 if method=='bold_bisection_2024' else min(arity,j-i)
            cuts=tuple(i+(j-i)*r//m for r in range(1,m))
            a=min((a for a in queries if a.cuts==cuts),key=lambda a:(a.cost,a.action_id))
        policy[i,j]=DPSAction('query',a.action_id,a.cuts)
        for l,r in a.children(i,j): go(l,r)
    if method not in SOURCES: raise ValueError(method)
    go(0,instance.n)
    return policy

# Paper objective reimplementation, not the authors' O(n^2 D) acceleration.
SOURCES['bruno_budget_2026'] = ('Bruno, De Prisco and Vaccaro, Information Processing Letters 194 (2026), 106640', 'https://doi.org/10.1016/j.ipl.2026.106640', 'Exact equal-outcome-cost special case of published budgeted search objective; independent cubic recurrence, not reproduction of the inaccessible accelerated implementation. Atomic replay charged only at evaluation.')


def bruno_budget_policy(instance,weights=None,depth=None):
    """Exact expected query-depth minimizer under fixed depth cap, equal costs."""
    from functools import lru_cache
    from math import ceil,log2
    query_costs={a.cost for i in range(instance.n) for j in range(i+1,instance.n+1) for a in instance.queries(i,j) if len(a.cuts)==1}
    if len(query_costs)>1:raise ValueError('Bruno special case requires a constant binary query cost')
    p=normalize_weight_fractions(instance.n,weights)
    if depth is None: depth=ceil(log2(instance.n))+1
    @lru_cache(None)
    def go(i,j,d):
        if j-i==1:
            a=min(instance.terminals(i,j),key=lambda a:(a.cost,a.action_id))
            return Fraction(0),{(i,j):DPSAction('settle',a.action_id)}
        if d==0:return None
        choices=[]
        for a in instance.queries(i,j):
            if len(a.cuts)!=1: continue
            k=a.cuts[0];l=go(i,k,d-1);r=go(k,j,d-1)
            if l is not None and r is not None:choices.append((sum(p[i:j])+l[0]+r[0],k,{(i,j):DPSAction('query',a.action_id,a.cuts),**l[1],**r[1]}))
        if not choices:return None
        best=min(choices,key=lambda x:(x[0],x[1]));return best[0],best[2]
    result=go(0,instance.n,depth)
    if result is None: raise ValueError('infeasible query-depth budget')
    return result[1]
