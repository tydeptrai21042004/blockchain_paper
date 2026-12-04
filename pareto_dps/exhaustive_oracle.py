"""Small-instance oracle: enumerate complete policies WITHOUT local pruning."""
from functools import lru_cache
from itertools import product
from fractions import Fraction
from .exact import normalize_weight_fractions


def exhaustive_frontier(instance, weights=None, max_n=8):
    if instance.n > max_n:
        raise ValueError('exhaustive oracle is for small instances only')
    p = normalize_weight_fractions(instance.n,weights)
    @lru_cache(None)
    def paths(i,j):
        out = {(a.cost,)*(j-i) for a in instance.terminals(i,j)}
        for a in instance.queries(i,j):
            for combination in product(*(paths(l,r) for l,r in a.children(i,j))):
                out.add(tuple(a.cost+c for child in combination for c in child))
        return out
    pairs = {(max(c),sum((x*y for x,y in zip(c,p)),Fraction(0))) for c in paths(0,instance.n)}
    # Independent quadratic definition (not the production pruner).
    return {x for x in pairs if not any(y!=x and y[0]<=x[0] and y[1]<=x[1] for y in pairs)}


def exhaustive_cost_depth(instance, weights=None, max_n=6):
    """All attainable (W,E,D) triples, without Pareto or depth pruning."""
    if instance.n>max_n:raise ValueError('small instances only')
    p=normalize_weight_fractions(instance.n,weights)
    @lru_cache(None)
    def paths(i,j):
        out={((a.cost,)*(j-i),0) for a in instance.terminals(i,j)}
        for a in instance.queries(i,j):
            for combo in product(*(paths(l,r) for l,r in a.children(i,j))):
                out.add((tuple(a.cost+c for costs,_ in combo for c in costs),1+max(d for _,d in combo)))
        return out
    return {(max(c),sum((x*y for x,y in zip(c,p)),Fraction(0)),d) for c,d in paths(0,instance.n)}
