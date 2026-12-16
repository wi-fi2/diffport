"""Paired statistics for per-function 0/1 outcomes. Pure Python; the study has hundreds of pairs."""

from __future__ import annotations

import math
from collections.abc import Sequence


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a proportion; sensible at 0 and n."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def newcombe_paired(gained: int, lost: int, both: int, neither: int, z: float = 1.959964) -> tuple[float, float, float]:
    """Difference of two paired proportions (after - before) with Newcombe's hybrid score interval.

    Newcombe (1998), method 10: Wilson intervals for the two marginal proportions, combined using
    the phi correlation of the 2x2 table, with Newcombe's correction to phi (a positive ad - bc
    is reduced by n/2, and not below zero). This is the "Newcombe hybrid score" interval of
    Fagerland, Lydersen and Laake (2014); R's ratesci calls it MOVER-NW. Unlike a percentile
    bootstrap it does not collapse onto zero when one discordant cell is empty.
    """
    n = gained + lost + both + neither
    if n == 0:
        return 0.0, 0.0, 0.0
    p1, p2 = (both + lost) / n, (both + gained) / n  # before, after
    l1, u1 = wilson(both + lost, n, z)
    l2, u2 = wilson(both + gained, n, z)
    rows = (both + lost) * (gained + neither) * (both + gained) * (lost + neither)
    cross = both * neither - lost * gained
    if cross > 0:
        cross = max(cross - n / 2, 0.0)
    phi = cross / math.sqrt(rows) if rows else 0.0
    d = p2 - p1
    lo = d - math.sqrt(max(0.0, (p2 - l2) ** 2 - 2 * phi * (p2 - l2) * (u1 - p1) + (u1 - p1) ** 2))
    hi = d + math.sqrt(max(0.0, (u2 - p2) ** 2 - 2 * phi * (u2 - p2) * (p1 - l1) + (p1 - l1) ** 2))
    return d, max(-1.0, lo), min(1.0, hi)


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the order given."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def mcnemar_exact(gained: int, lost: int) -> float:
    """Two-sided exact McNemar p-value from the discordant pairs."""
    n = gained + lost
    if n == 0:
        return 1.0
    k = min(gained, lost)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
