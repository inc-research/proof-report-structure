#!/usr/bin/env python3
"""Check of PRF's C5 (math as language): which human papers was it run against?

What this computes: C5 twice, with PRF's own functions, seeds and 5,000 swaps:
  as_run     the cited predecessors (pairing 'C2'). Until 2026-12-14 ai_human_arrays gave the label
             'C5' these papers; that is now fixed, and the old rows are in prf_contrasts_c5_as_run.csv;
  as_stated  contrast label 'C1' for the pairing = the matched human (prf_prestated.md section 4:
             "Test: AI against matched human, as C1"), with C5's own seed.
Why: the published n (177) is the predecessor count, not the matched count (199).
It writes results/prf_c5_check.csv and changes no PRF output.

    python trials/prf_c5_check.py
"""
import numpy as np
import pandas as pd

import prf_common as c
import prf_contrasts as p

COLS = ['dM_spoken_ph', 'dburst_spoken_ph']


def main():
    D = pd.read_csv(c.RES / 'prf_documents.csv')
    S = pd.read_csv(c.RES / 'prf_segments.csv')
    T = pd.read_csv(c.RES / 'prf_contrasts_c5_as_run.csv')   # the rows as first published
    cat = p.catalogs()
    match, pred = p.pair_table(cat[1])
    X = p.prepare(p.c5_table(D).assign(variant='ph'), S, cat)
    rows = []
    for scope in ('all', 'no_pdf', 'no_math_repair', 'no_edit_check'):
        ka, kh = p.SCOPE_FILTER.get(scope, (None, None))
        for arm, pairing in (('as_run', 'C2'), ('as_stated', 'C1')):
            A, H, ids = p.ai_human_arrays(X, COLS, pairing, match, pred, ka, kh)
            r = p.paired_test(A, H, p.seed(5, 'ph', scope), swaps=p.SWAPS)
            for j, k in enumerate(COLS):
                rows.append({'arm': arm, 'scope': scope, 'reading': k, 'n': int(r['n'][j]),
                             'd': r['stat'][j], 'raw_diff': r['raw_diff'][j], 'p_wy': r['p_wy'][j],
                             'ai_lower': float(np.mean(A[:, j] < H[:, j]))})
    R = pd.DataFrame(rows)
    pub = T[T.contrast == 'C5'].set_index(['scope', 'descriptor']).stat
    mine = R[R.arm == 'as_run'].set_index(['scope', 'reading']).d
    gap = max(abs(pub[i] - mine[i]) for i in mine.index)
    assert gap < 1e-12, gap
    R.to_csv(c.RES / 'prf_c5_check.csv', index=False)
    print(R.to_string(index=False), f'\nas_run reproduces the published C5: max difference {gap:.1e}')


if __name__ == '__main__':
    main()
