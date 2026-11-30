"""Exact max/sum frontier composition (no Cartesian product).

Sorted nondominated inputs have strictly increasing worst and decreasing mass.
Each distinct feasible threshold chooses the last feasible label in every child.
Output policy references cost O(m) per event; objective updates use a heap.
"""
from heapq import heapify, heappop, heappush
from fractions import Fraction


def threshold_children(frontiers):
    """Yield (threshold, sum of masses, children) for feasible breakpoints."""
    if not frontiers or any(not f for f in frontiers):
        return
    m = len(frontiers)
    heap = [(f[0].worst_exact, r, 0) for r, f in enumerate(frontiers)]
    heapify(heap)
    active = [None] * m
    count = 0
    mass = Fraction(0)
    while heap:
        h = heap[0][0]
        while heap and heap[0][0] == h:
            _, r, s = heappop(heap)
            previous = active[r]
            if previous is None:
                count += 1
            else:
                mass -= previous.mass_exact
            current = frontiers[r][s]
            active[r] = current
            mass += current.mass_exact
            if s + 1 < len(frontiers[r]):
                heappush(heap, (frontiers[r][s + 1].worst_exact, r, s + 1))
        if count == m:
            yield h, mass, tuple(active)
