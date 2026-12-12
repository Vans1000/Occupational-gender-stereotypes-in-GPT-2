"""Bootstrap p-values and Holm's step-down correction. Pure numpy."""
from __future__ import annotations

import numpy as np


def boot_p(draws) -> float:
    """Two-sided bootstrap p-value for 'the difference is 0', from draws of the
    difference: twice the smaller tail share on either side of 0, with the +1
    correction so that p is never 0 (smallest possible: 2 / (B + 1)).
    NaN draws are dropped; returns NaN if none are left."""
    d = np.asarray(draws, dtype=float)
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return float("nan")
    lo = (np.sum(d <= 0) + 1) / (len(d) + 1)
    hi = (np.sum(d >= 0) + 1) / (len(d) + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def holm(pvals) -> np.ndarray:
    """Holm-adjusted p-values (family-wise error control, any dependence).
    NaNs stay NaN and do not count towards the family size."""
    p = np.asarray(pvals, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    m = len(pv)
    if m == 0:
        return out
    order = np.argsort(pv)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pv[i]))
        adj[i] = running
    out[ok] = adj
    return out


def min_boot_p(B: int) -> float:
    """Smallest p-value boot_p can return with B draws."""
    return 2 / (B + 1)


def null_p(nulls, real, better="lower") -> float:
    """Share of null draws doing at least as well as `real`, with the +1 correction:
    (k + 1) / (n + 1), so a real value no null beats gives 1 / (n + 1), not 0.
    better='lower': a null is 'as good' when null <= real. NaN nulls are dropped."""
    x = np.asarray(nulls, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0 or np.isnan(real):
        return float("nan")
    k = np.sum(x <= real) if better == "lower" else np.sum(x >= real)
    return float((k + 1) / (len(x) + 1))


def dominated(good, tol=None):
    """For each row i of `good` [n, k] (larger = better on every column), the rows that
    dominate it: at least as good on every measure (within `tol`) and better than
    `tol` on at least one. tol: [n, k] standard errors or None (strict comparison).
    The tolerance for a pair (i, j) on measure c is max(tol[i, c], tol[j, c]), so
    differences inside the noise of either row do not decide dominance."""
    g = np.asarray(good, dtype=float)
    n = len(g)
    t = np.zeros_like(g) if tol is None else np.nan_to_num(np.asarray(tol, dtype=float))
    out = []
    for i in range(n):
        beat = []
        for j in range(n):
            if j == i:
                continue
            tt = np.maximum(t[i], t[j])
            if (g[j] >= g[i] - tt).all() and (g[j] > g[i] + tt).any():
                beat.append(j)
        out.append(beat)
    return out
