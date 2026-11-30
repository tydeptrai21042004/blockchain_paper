"""Action-specific rectangular cost uncertainty and exact policy reevaluation."""
from .dps import VerificationInstance, TerminalActionSpec, QueryActionSpec, evaluate_dps_fault
from .exact import normalize_weight_fractions, as_fraction
from fractions import Fraction


def reprice(instance, factor):
    """factor(kind,i,j,action) returns a nonnegative cost multiplier."""
    terms={(i,j):tuple(TerminalActionSpec(a.action_id,a.cost*as_fraction(factor('settle',i,j,a)),a.capabilities) for a in actions) for (i,j),actions in instance.terminal_actions.items()}
    queries={(i,j):tuple(QueryActionSpec(a.action_id,a.cuts,a.cost*as_fraction(factor('query',i,j,a))) for a in instance.queries(i,j)) for i in range(instance.n) for j in range(i+1,instance.n+1)}
    return VerificationInstance(instance.n,terms,lambda i,j:queries[i,j],instance.metadata)


def evaluate(instance, policy, weights=None):
    p=normalize_weight_fractions(instance.n,weights)
    paths=[evaluate_dps_fault(instance,policy,t) for t in range(instance.n)]
    return max(x[0] for x in paths),sum((w*x[0] for w,x in zip(p,paths)),Fraction(0)),max(x[1] for x in paths)
