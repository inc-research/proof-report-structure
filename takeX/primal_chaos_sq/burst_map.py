#!/usr/bin/env python3
"""Schema bursts, step 1: where each origin word clusters, in every layer.

    .venv/bin/python takeX/primal_chaos_sq/burst_map.py [--draws 2000]

The ledger named the words that produce M. The M-position round found that each word's occurrence
gaps vary MORE in the real text than in a sentence shuffle of it (lemma_gap_cv, z = +5.0, 4/4
documents). This turns that number into an object: the bursts themselves.

THE RULE, frozen. For one schema occurring c times in a document of T tokens, the gap it would
average if evenly spread is T / c. A BURST is a maximal run of consecutive occurrences whose every
internal gap is at most

    theta * T / c          with theta = 0.35 and a minimum run of 2 occurrences.

theta scales with the word's own frequency, so a word appearing 4 times and one appearing 20 times
are judged against their own expectations rather than a shared token distance. The choice is not
load-bearing: burst share puts the Pilot above P1 in all four documents at every theta from 0.25 to
1.0, and burst_sweep.csv carries the whole theta x minimum-size grid so that is visible rather than
asserted.

Because P0 and P1 preserve every (token, lemma) pair, each word occurs exactly as many times in
every draw. A row of the map therefore carries identical tick counts in all three layers and differs
only in arrangement -- which is what makes the comparison like-for-like.

Writes ordinal_results/burst_schema.csv (one row per schema per draw), burst_document.csv
(aggregated over schemas) and burst_sweep.csv (the rule grid).
"""
# Part of a larger module. Only what this paper's results need is kept here; the kept code is unchanged.
import pathlib
import sys
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
THETA = 0.35
MIN_SIZE = 2


def bursts(positions, T, theta=THETA, minsize=MIN_SIZE):
    """Maximal runs of occurrences whose internal gaps are all <= theta * T / c.

    Returns [(start_token, end_token, n_occurrences)], disjoint and in order.
    """
    p = np.sort(np.asarray(positions, dtype=float))
    c = len(p)
    if c < minsize:
        return []
    thr = theta * T / c
    out, start = [], 0
    for i in range(1, c):
        if p[i] - p[i - 1] > thr:
            if i - start >= minsize:
                out.append((float(p[start]), float(p[i - 1]), i - start))
            start = i
    if c - start >= minsize:
        out.append((float(p[start]), float(p[-1]), c - start))
    return out
