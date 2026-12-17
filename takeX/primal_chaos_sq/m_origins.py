#!/usr/bin/env python3
"""M origins, step 1: which words produce the return mass, ranked.

    .venv/bin/python takeX/primal_chaos_sq/m_origins.py

M is `return_mass` = (N - V) / N over the schema events in a window (recurrence.return_stats).
Because N - V = sum_l (c_l - 1), every lemma contributes EXACTLY (c_l - 1) / N to that window's M:
the decomposition is an identity, not an attribution model. Summing a lemma's contribution over
every window gives its total return mass, and sorting by that gives the stack-rank the operator
asked for.

One row per (document, radius, lemma) in ordinal_results/m_origins_rank.csv, plus a per-document
concentration summary in m_origins_concentration.csv.

This module is also the shared library for the rest of the sequence: `contributions` takes any
(positions, lemmas, T) triple, so a P0 or P1 shuffle measures through the identical code.

Windows follow the project default: edges 'primary', centres t in [r, T - r), window [t - r, t + r].
"""
# Part of a larger module. Only what this paper's results need is kept here; the kept code is unchanged.
import pathlib
import sys
from collections import Counter
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(ROOT / 'prototype')):
    if p not in sys.path:
        sys.path.insert(0, p)
sys.path.insert(0, str(HERE))


def centres(T: int, r: int) -> np.ndarray:
    return np.arange(r, T - r)


def contributions(positions, lemmas, T: int, r: int, mask=None):
    """Per-lemma return mass over the windows of one document (or one shuffle of it).

    Slides [t - r, t + r] over centres with two monotone pointers, so each event enters and
    leaves the counter once. For every window, each lemma present c >= 2 times adds (c - 1) / N
    to its running total -- the exact term it contributes to that window's M.

    mask: optional boolean over centres; when given, only those windows are accumulated (used
    for the return-ridge and plateau attribution).

    Returns (totals, returning_windows, m_series, n_windows_used).
    """
    positions = np.asarray(positions, dtype=np.int64)
    ctr = centres(T, r)
    totals, seen = {}, {}
    m = np.full(len(ctr), np.nan)
    counter = Counter()
    lo = hi = 0          # events currently in the window are [lo, hi)
    N = 0
    used = 0
    for i, t in enumerate(ctr):
        a, b = t - r, t + r
        while hi < len(positions) and positions[hi] <= b:
            counter[lemmas[hi]] += 1
            N += 1
            hi += 1
        while lo < hi and positions[lo] < a:
            l = lemmas[lo]
            counter[l] -= 1
            if counter[l] == 0:
                del counter[l]
            N -= 1
            lo += 1
        if N:
            m[i] = (N - len(counter)) / N
        if mask is not None and not mask[i]:
            continue
        used += 1
        if not N:
            continue
        for l, c in counter.items():
            if c >= 2:
                totals[l] = totals.get(l, 0.0) + (c - 1) / N
                seen[l] = seen.get(l, 0) + 1
    return totals, seen, m, used
