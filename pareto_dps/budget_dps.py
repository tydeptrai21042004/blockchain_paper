"""Independent exact single-budget DP; arbitrary rational query costs."""
from functools import lru_cache
from fractions import Fraction
from .dps import DPSAction, DPSLabel, _prefix_weights
from .exact import as_fraction, normalize_weight_fractions


def solve_budget(instance, budget, fault_weights=None, round_cap=None):
    """Return minimum expected cost under budget, or None if infeasible.

    For constant q, reachable budgets have form B-d*q: O(n^3) states.
    Arbitrary query costs can yield many distinct budget states.
    """
    p = _prefix_weights(normalize_weight_fractions(instance.n, fault_weights))
    @lru_cache(None)
    def go(i, j, b, depth):
        mass = p[j] - p[i]
        candidates = [DPSLabel((i,j), a.cost, mass*a.cost, 0,
                               DPSAction('settle',a.action_id))
                      for a in instance.terminals(i,j) if a.cost <= b]
        for a in instance.queries(i,j) if depth else ():
            if a.cost > b:
                continue
            children = tuple(go(l,r,b-a.cost,depth-1) for l,r in a.children(i,j))
            if any(x is None for x in children):
                continue
            candidates.append(DPSLabel((i,j),a.cost+max(x.worst_exact for x in children),
                mass*a.cost+sum((x.mass_exact for x in children),Fraction(0)),
                1+max(x.max_rounds for x in children),DPSAction('query',a.action_id,a.cuts),children))
        return min(candidates,key=lambda x:(x.mass_exact,x.worst_exact,x.max_rounds,x.action.action_id),default=None)
    depth=instance.n-1 if round_cap is None else round_cap
    if depth<0:raise ValueError("negative round cap")
    return go(0,instance.n,as_fraction(budget),depth)
