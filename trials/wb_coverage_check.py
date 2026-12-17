#!/usr/bin/env python3
"""Does adjusted Coverage depend on which schemas are scored? Post hoc check, 2026-12-15.

sx1_nulls.rank keeps a schema only if it has 3+ uses AND repeats inside at least one window of the
real text (a schema that adds nothing to M never enters m_origins.contributions). METRIC_LIBRARY
section 3.1 says 3+ uses only. The kept set is then scored on the shuffles too, where no such repeat is
guaranteed, so the adjusted score could be inflated. This scores both sets on the same P1 draws:
  used = the set the results used (must reproduce the stored values);  all = every schema with 3+ uses.
Changes no stored result. About 2 minutes.

    python trials/wb_coverage_check.py   # -> results/wb_coverage_check.csv, _counts.csv
"""
import numpy as np, pandas as pd
import prf_common as c
import prf_contrasts as pc
R, DRAWS = 40, 200
S = pd.read_csv(c.RES / 'prf_segments.csv')
S = S[(S.variant == 'ph') & (S.genre == 'paper') & ~S.doc_id.str.contains('@') & ~S['empty'].astype(bool)]

def occ(pos, lab, n, T):
    """share of centres t in [R, T-R) with >=2 uses in [t-R, t+R], per lemma index"""
    o = np.lexsort((pos, lab)); p, l = pos[o], lab[o]
    same = l[1:] == l[:-1]
    lo = np.maximum(p[1:] - R, R); hi = np.minimum(p[:-1] + R, T - R - 1)   # t sees both of a consecutive pair
    # intervals of one lemma are ordered in both ends: the union subtracts overlap with the previous end
    ph = np.full(len(lo), -1)
    ph[1:] = np.where(same[1:] & same[:-1], hi[:-1], -1)
    lo2 = np.maximum(lo, ph + 1)
    ln = np.where(same, np.maximum(hi - lo2 + 1, 0), 0)
    return np.bincount(l[1:], ln, n) / (T - 2 * R)

rows = []
for did, g in S.groupby('doc_id'):
    z = np.load(c.CACHE / f'{did}.npz', allow_pickle=True)
    P, E, SE = z['event_positions'].astype(int), z['event_lemmas'].astype(str), z['sentence_of_token']
    for r in g.itertuples():
        lo, hi = int(r.tok_lo), int(r.tok_hi); T = hi - lo
        m = (P >= lo) & (P < hi); pos = P[m] - lo
        u, lab, cnt = np.unique(E[m], return_inverse=True, return_counts=True)
        sent = np.asarray(SE[lo:hi]); st = np.flatnonzero(np.r_[True, sent[1:] != sent[:-1]])
        assert len(np.unique(sent)) == len(st)
        ln = np.diff(np.r_[st, T]); si = np.searchsorted(st, pos, 'right') - 1; off = pos - st[si]
        ob = occ(pos, lab, len(u), T); b = cnt >= 3; a = b & (ob > 0)
        if a.sum() < 2: continue
        nul = np.empty((DRAWS, 2))
        for d in range(DRAWS):
            pm = np.random.default_rng([c.SEED, 1, int(r.doc_index), int(r.segment), d]).permutation(len(st))
            ns = np.empty(len(st), int); ns[pm] = np.r_[0, np.cumsum(ln[pm])[:-1]]
            x = occ(ns[si] + off, lab, len(u), T); nul[d] = x[a].mean(), x[b].mean()
        o = np.array([ob[a].mean(), ob[b].mean()]); zz = (o - nul.mean(0)) / nul.std(0, ddof=1)
        rows.append((did, r.report_id, r.segment, a.sum(), b.sum(), *o, *zz, r.occupancy_mean, r.occupancy_mean_z))
Q = pd.DataFrame(rows, columns='doc_id report_id segment n_used n_all raw_used raw_all z_used z_all raw_stored z_stored'.split())
assert (Q.raw_used - Q.raw_stored).abs().max() < 1e-12 and (Q.z_used - Q.z_stored).abs().max() < 1e-9
D = Q.groupby('report_id')[['n_used', 'n_all', 'raw_used', 'raw_all', 'z_used', 'z_all']].mean()
h = pc.catalogs()[1]
match, pred = pc.pair_table(h)
sp = pd.read_csv(c.RES / 'wb_split.csv')


def arr(k, ct, lab=''):
    A, H = [], []
    for r in sp[sp[ct] & sp.ai.str.startswith(lab)].itertuples():
        hs = [x for x in ([match[r.ai]] if ct == 'c1' else pred.get(r.ai, [])) if x in D.index]
        if r.ai in D.index and hs:
            A.append(D.loc[r.ai, k])
            H.append(np.mean([D.loc[x, k] for x in hs]))
    return np.array(A), np.array(H)


out = []
for ct in ('c1', 'c2'):
    for k in ('raw_used', 'raw_all', 'z_used', 'z_all'):
        A, H = arr(k, ct)
        G, GH = arr(k, ct, 'goo')
        out.append({'contrast': ct.upper(), 'reading': k, 'n': len(A), 'ai_median': np.median(A),
                    'human_median': np.median(H), 'd': pc._stat(A, H)[0], 'ai_higher': np.mean(A > H),
                    'google_lower': int((G < GH).sum()), 'google_n': len(G)})
O = pd.DataFrame(out)
O.to_csv(c.RES / 'wb_coverage_check.csv', index=False)
n = pd.DataFrame({'share_used_ai': [np.median(arr('n_used', 'c1')[0] / arr('n_all', 'c1')[0])],
                  'share_used_human': [np.median(arr('n_used', 'c1')[1] / arr('n_all', 'c1')[1])]})
n.to_csv(c.RES / 'wb_coverage_check_counts.csv', index=False)
print(O.round(3).to_string(), n.round(3).to_string(), sep='\n')
