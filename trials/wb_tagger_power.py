#!/usr/bin/env python3
"""How much tagging error would it take to produce the gaps on H and S? Sets the bar for the tagger hand check.

Descriptive (2026-12-15), run before any word was marked by hand. Changes no stored result.
Extra error is added to the AI-lab reports only: each word that is not a formula placeholder changes, with
probability e, to another class drawn by its overall frequency. Random errors raise H and S, so the e at which a gap
closes is the EXTRA error rate the human papers would need for noise alone to have produced that gap.
H and S on non-overlapping windows, same segments as PRF, 199 C1 pairs.

    python trials/wb_tagger_power.py     # -> results/wb_tagger_power.csv
"""
import numpy as np
import pandas as pd

import prf_common as c
import prf_contrasts as pc
import wb_m_check as w
import wb_shape as sh

E = (0, .02, .05, .10, .15, .20, .30, .40, .50)
rng = np.random.default_rng(20261215)
SEG = pd.read_csv(c.RES / 'prf_segment_table.csv')
SEG = SEG[(SEG.variant == 'ph') & ~SEG.excluded & ~SEG['empty']]
SEG = {k: g[['tok_lo', 'tok_hi']].to_numpy() for k, g in SEG.groupby('report_id')}


def load(rid):
    with np.load(c.CACHE / f'{rid}-ph.npz', allow_pickle=True) as z:
        tag = np.array([sh.IX.get(str(p), -1) for p in z['token_pos']])
        ph = np.isin(z['surface'].astype(str), list(sh.PH))
    return tag, ph


def read(rid, tag):
    out = []
    for lo, hi in SEG[rid]:
        x = tag[lo:hi]
        W = np.stack([x[t - sh.R:t + sh.R + 1] for t in np.arange(sh.R, hi - lo - sh.R, 2 * sh.R + 1)])
        n = np.stack([(W == i).sum(1) for i in range(11)], 1).astype(float)
        out.append((sh.xlog(n / n.sum(1, keepdims=True)).mean(), sh.xlog(sh.spectrum(sh.cooc(W))).mean()))
    return np.mean(out, 0)


match, _, c1, _ = w.pairs()
T = {r: load(r) for r in c1}
freq = np.bincount(np.concatenate([t[(t >= 0) & ~p] for t, p in T.values()]), minlength=11).astype(float)
H = np.stack([read(match[a], load(match[a])[0]) for a in c1])
rows = []
for e in E:
    A = []
    for a in c1:
        tag, ph = T[a]
        x = tag.copy()
        for i in range(11):
            at = np.flatnonzero((tag == i) & ~ph & (rng.random(len(tag)) < e))
            q = freq.copy()
            q[i] = 0
            x[at] = rng.choice(11, len(at), p=q / q.sum())
        A.append(read(a, x))
    A = np.stack(A)
    d = pc._stat(A.T, H.T)[0]
    rows.append(dict(extra_error=e, d_H=d[0], d_S=d[1], lower_H=(A[:, 0] < H[:, 0]).mean(), lower_S=(A[:, 1] < H[:, 1]).mean()))
    print({k: round(float(v), 3) for k, v in rows[-1].items()}, flush=True)
pd.DataFrame(rows).to_csv(c.RES / 'wb_tagger_power.csv', index=False)
