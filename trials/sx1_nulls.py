#!/usr/bin/env python3
"""surfaceX1, step 4 (Tier A) -- every unit's component signature against its own P0 / P1 nulls.

    python trials/sx1_nulls.py [--draws 2000] [--keep 500] [--jobs 2] [--only DOC_ID]

A UNIT is a whole document or one essay region of it. Shuffles are per unit (region slices as in
seam_nulls), so an essay's null never borrows sentences from another essay. The whole-document
null does cross essays; it is reported, but the essay units are the primary evidence.

Per unit and per draw:
  R1 cloud   seam_nulls.readings: lemma_gap_cv, burst_share (theta 0.35), event_gap_cv,
             bursts_per_schema, plus return_rate / returning_share (COMPOSITION: counts are held by
             the null, so their null variance is zero and any z is an artefact -- flagged, not scored)
             and the centroid of t1b component_plane (occupancy, stack, excess) over every scored
             schema (3+ occurrences).
  R1 slots   the 10 heaviest schemas by M contribution at r = 40 (m_origins.contributions -- the
             same ranking as the pilots' m_origins_rank ledger), each with occupancy, stack,
             excess, M_total (t1b component_plane; M_total = W*O*E asserted), gap CV, burst share.
  R2         the 45 symmetrised cross-NN ratios among the slots (t1c_relational.pair_ratio), and
             their mean and SD.

Null moments are accumulated in memory and only the aggregate is written (EXPERIMENT_GUIDE section
6, item 2); no per-draw table is persisted. The exception is a bounded cache of the first --keep P1
draws of the slot 45-vector and the scored-schema cloud, which sx1_between needs for paired
draw-vs-draw distance nulls.

SEED STREAM: default_rng([20260928, family, doc_index, region_index + 1, draw]).
Source data: Hugging Face dataset artnitolog/llm-generated-texts.
READ-ONLY with respect to takeX/.
"""
# Part of a larger module. Only what this paper's results need is kept here; the kept code is unchanged.
from collections import Counter
import numpy as np
import burst_map as bm
import m_origins as mo
from seam_nulls import readings
from t1b_component_plane import component_plane
from t1c_relational import instances, pair_ratio
R = 40
TOP = 10
PLANE = ('occupancy', 'stack', 'excess')


def rank(sl):
    """Scored schemas (3+ occurrences) in M order, with M_total and M_share (m_origins.rank_table)."""
    totals, seen, m, n_win = mo.contributions(sl.event_positions, sl.event_lemmas, sl.T, R)
    total_m = float(np.nansum(m))
    counts = Counter(sl.event_lemmas)
    order = sorted(((l, v) for l, v in totals.items() if counts[l] >= 3), key=lambda kv: -kv[1])
    return [(l, v, v / total_m, counts[l], seen.get(l, 0)) for l, v in order]


def per_word(positions, lemmas, words, T):
    inst = instances(positions, lemmas, words)
    out = {}
    for w in words:
        v = inst[w]
        g = np.diff(v)
        cv = float(g.std(ddof=1) / g.mean()) if len(g) > 1 and g.mean() > 0 else np.nan
        bs = bm.bursts(v, T)
        out[w] = (cv, sum(k for _, _, k in bs) / len(v) if len(v) else np.nan)
    return inst, out


def reading_vector(positions, lemmas, T, scored, named):
    """Flat {key: value} for one realisation (observed or one draw), plus the cloud for caching."""
    out = {}
    for k, v in readings(positions, lemmas, T).items():
        out[('cloud', k)] = v
    plane = component_plane(positions, lemmas, T, R, scored)
    cloud = np.array([[plane[w][f] for f in PLANE] for w in scored], float)
    for j, f in enumerate(PLANE):
        out[('cloud', f'{f}_mean')] = float(np.nanmean(cloud[:, j]))
    inst, pw = per_word(positions, lemmas, named, T)
    for i, w in enumerate(named, 1):
        s = f'M_c{i}'
        for f in PLANE + ('M_total',):
            out[(s, f)] = plane[w][f]
        out[(s, 'lemma_gap_cv')], out[(s, 'burst_share')] = pw[w]
    r2 = []
    for i in range(len(named)):
        for j in range(i + 1, len(named)):
            v = pair_ratio(inst[named[i]], inst[named[j]], T)
            out[('r2', f'M_c{i + 1}|M_c{j + 1}')] = v
            r2.append(v)
    r2 = np.array(r2, float)
    out[('cloud', 'r2_mean')] = float(np.nanmean(r2)) if len(r2) else np.nan
    out[('cloud', 'r2_sd')] = float(np.nanstd(r2, ddof=1)) if len(r2) > 1 else np.nan
    return out, cloud, r2, plane
