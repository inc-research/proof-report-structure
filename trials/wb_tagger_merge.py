#!/usr/bin/env python3
"""Do the gaps on H and S survive if the word classes that get confused are merged? POST HOC (2026-12-16).

A confusion between two classes cannot change a reading in which they are one class. Merging also removes real
differences in grammar, so a gap that closes is not shown to be an error. Nothing is retagged.
H and S on non-overlapping windows, same segments as PRF, 199 C1 and 177 C2 pairs (mean of the predecessors).
Reports d (the paper's) and the share of pairs in which the report is lower. No test, no p-value.

    python trials/wb_tagger_merge.py     # -> results/wb_tagger_merge.csv
"""
import numpy as np
import pandas as pd

import prf_common as c
import prf_contrasts as pc
import wb_m_check as w
import wb_shape as sh

FUN, DP, NP, NO = ('CONJ', 'ADP', 'ADV'), ('DET', 'PRON'), ('NOUN', 'PROPN'), ('NUM', 'OTHER')
NAMES = ('NOUN', 'PROPN', 'ADJ', 'NUM')
MERGES = {'none': [], 'conjunction + adposition + adverb': [FUN], 'determiner + pronoun': [DP], 'noun + proper noun': [NP],
          'number + other': [NO], 'verb + adjective': [('VERB', 'ADJ')], 'noun + proper noun + adjective + number': [NAMES],
          'the first four merges together': [FUN, DP, NP, NO],
          'four classes left': [NAMES, DP, ('CONJ', 'ADP', 'ADV', 'OTHER')]}
MAPS = []
for groups in MERGES.values():
    m = np.append(np.arange(11), -1)                     # the last entry is for punctuation, a spacer
    for g in groups:
        m[[sh.IX[p] for p in g]] = sh.IX[g[0]]
    MAPS.append(m)
SEG = pd.read_csv(c.RES / 'prf_segment_table.csv')
SEG = SEG[(SEG.variant == 'ph') & ~SEG.excluded & ~SEG['empty']]
SEG = {k: g[['tok_lo', 'tok_hi']].to_numpy() for k, g in SEG.groupby('report_id')}
DONE = {}


def read(rid):
    if rid not in DONE:
        with np.load(c.CACHE / f'{rid}-ph.npz', allow_pickle=True) as z:
            tag = np.array([sh.IX.get(str(p), 11) for p in z['token_pos']])
        out = []
        for lo, hi in SEG[rid]:
            x = tag[lo:hi]
            W0 = np.stack([x[t - sh.R:t + sh.R + 1] for t in np.arange(sh.R, hi - lo - sh.R, 2 * sh.R + 1)])
            row = []
            for m in MAPS:
                W = m[W0]
                n = np.stack([(W == i).sum(1) for i in range(11)], 1).astype(float)
                row += [sh.xlog(n / n.sum(1, keepdims=True)).mean(), sh.xlog(sh.spectrum(sh.cooc(W))).mean()]
            out.append(row)
        DONE[rid] = np.mean(out, 0)
    return DONE[rid]


match, pred, c1, c2 = w.pairs()
rows = []
for name, ids, other in (('C1', c1, lambda a: read(match[a])), ('C2', c2, lambda a: np.mean([read(p) for p in pred[a]], 0))):
    A, H = np.stack([read(a) for a in ids]), np.stack([other(a) for a in ids])
    d, low = pc._stat(A.T, H.T)[0], (A < H).mean(0)
    rows += [dict(contrast=name, pairs=len(ids), merged=k, d_H=d[2 * i], d_S=d[2 * i + 1], lower_H=low[2 * i], lower_S=low[2 * i + 1])
             for i, k in enumerate(MERGES)]
O = pd.DataFrame(rows)
O.to_csv(c.RES / 'wb_tagger_merge.csv', index=False)
print(O.round(3).to_string(index=False))
