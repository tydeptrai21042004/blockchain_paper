"""Exact Pareto synthesis with explicit maximum number of query rounds."""
from fractions import Fraction
from functools import lru_cache
from .dps import DPSLabel,DPSAction,prune_dps_frontier,_prefix_weights
from .exact import normalize_weight_fractions
from .threshold_merge import threshold_children


def solve_round_budget(instance,round_cap,weights=None):
    if round_cap<0: raise ValueError('negative round cap')
    p=_prefix_weights(normalize_weight_fractions(instance.n,weights))
    @lru_cache(None)
    def go(i,j,d):
        mass=p[j]-p[i]
        candidates=[DPSLabel((i,j),a.cost,mass*a.cost,0,DPSAction('settle',a.action_id)) for a in instance.terminals(i,j)]
        if d:
            for a in instance.queries(i,j):
                fs=[go(l,r,d-1) for l,r in a.children(i,j)]
                for h,e,children in threshold_children(fs):
                    candidates.append(DPSLabel((i,j),a.cost+h,mass*a.cost+e,1+max(x.max_rounds for x in children),DPSAction('query',a.action_id,a.cuts),children))
        return prune_dps_frontier(candidates)
    f=go(0,instance.n,round_cap)
    return f[0] if f else None


def route_first_disagreement(i,j,cuts,agreement):
    """Choose a child with agreeing left and disagreeing right endpoints.

    agreement maps every queried checkpoint and both parent endpoints to bool.
    This preserves the endpoint invariant even for nonmonotone disagreements.
    It does not establish unique injected-fault identification in general.
    """
    cuts=tuple(cuts)
    points=(i,)+cuts+(j,)
    if (not cuts or any(type(k) is not int for k in points)
            or i<0 or tuple(sorted(set(points)))!=points):
        raise ValueError('invalid partition')
    if any(k not in agreement or type(agreement[k]) is not bool for k in points):
        raise ValueError('missing or nonboolean agreement response')
    if not agreement[i] or agreement[j]:
        raise ValueError('invalid endpoint invariant')
    for l,r in zip(points,points[1:]):
        if not agreement[r]:
            if not agreement[l] or not 0<r-l<j-i:
                raise ValueError('invalid child interval')
            return l,r
    raise ValueError('disagreeing right endpoint required')
