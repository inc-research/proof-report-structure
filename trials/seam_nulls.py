#!/usr/bin/env python3
"""Seam study, step 4 (Tier A) -- P0/P1 nulls per region, so component measures are comparable.

    python trials/seam_nulls.py [--draws 2000]

The control and GPT replaced regions have different vocabularies and different event densities, so
a raw burst share is not comparable between them. Each region's own null fixes that: P0 and P1 hold
the region's token multiset and every (token, lemma) pair exactly, so the null is "these words, this
many times, arranged differently". The contrast that matters is then each region's EXCESS OVER ITS
OWN NULL, which is composition-free by construction.

Shuffles are per region, not per document, so the seam is never crossed and the shared region keeps
its own baseline. The shuffle itself is cs.surrogate_p0 / cs.surrogate_p1, unchanged -- only the
slice handed to them is new.

SEED STREAM: default_rng([20260919, family, doc_index, region_index, draw]), distinct from
ordinal_series.SEED = 20260918 so it cannot collide with any pilot draw.

TIER A ONLY -- event positions, no field computation. The state-series tier is 64x more expensive
and nothing in steps 2 or 3 depends on it.

READ-ONLY with respect to takeX/.
"""
# Part of a larger module. Only what this paper's results need is kept here; the kept code is unchanged.
import pathlib
import sys
from collections import Counter
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'trials'))
import seam_common as sc  # noqa: E402
sys.path.insert(0, str(sc.CORE))
import burst_map as bm    # noqa: E402


def readings(positions, lemmas, T):
    """The component core on one region: return rate, spacing and bursts."""
    p = np.sort(np.asarray(positions, float))
    counts = Counter(lemmas)
    by = {}
    for q, l in zip(positions, lemmas):
        by.setdefault(l, []).append(q)
    gaps = np.diff(p)
    cvs, shares, nb = [], [], 0
    for l, v in by.items():
        if len(v) < 3:
            continue
        g = np.diff(np.sort(np.asarray(v, float)))
        if len(g) > 1 and g.mean() > 0:
            cvs.append(g.std(ddof=1) / g.mean())
        bs = bm.bursts(v, T)
        nb += len(bs)
        shares.append(sum(k for _, _, k in bs) / len(v))
    return {'return_rate': (len(p) - len(counts)) / len(p),
            'returning_share': sum(1 for c in counts.values() if c >= 2) / len(counts),
            'event_gap_cv': float(gaps.std(ddof=1) / gaps.mean()) if len(gaps) > 1 else np.nan,
            'lemma_gap_cv': float(np.mean(cvs)) if cvs else np.nan,
            'burst_share': float(np.mean(shares)) if shares else np.nan,
            'bursts_per_schema': nb / max(len(shares), 1)}
