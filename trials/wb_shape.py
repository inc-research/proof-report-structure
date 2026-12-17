#!/usr/bin/env python3
"""What lies behind the lower H, S and M? Descriptive, post hoc (2026-12-15), for sections 4.1 and 4.2 of the paper.

For each paper in the 199 C1 pairs (variant ph), over the same segments as PRF:
  share_*      share of words in each word class; the same with formula placeholders left out (nf_*)
  formula      placeholders, share of words
  H_nf         H with the placeholders as spacers (non-overlapping windows)
  S, S_shuf    S on non-overlapping windows, and after shuffling the words among the word positions of each window
               (same composition, same punctuation, 20 draws): the part of S that composition alone gives
  top_q, pat   largest share of the spectrum; 2^S, the effective number of pairing patterns
  K_a_b        share of neighbouring pairs (at most 2 apart) that join classes a and b
  N, V, rep    schema uses, different schemas and repeat uses per window (every window)
Reports medians, the median paired difference, d (the paper's) and the share of pairs. No test, no p-value.

    python trials/wb_shape.py      # -> results/wb_shape.csv  (about 2 minutes)
"""
from collections import Counter

import numpy as np
import pandas as pd

import prf_common as c
import prf_contrasts as pc

R, DRAWS = 40, 20
POS = ('NOUN', 'PROPN', 'VERB', 'ADJ', 'ADV', 'DET', 'PRON', 'ADP', 'CONJ', 'NUM', 'OTHER')
IX = {p: i for i, p in enumerate(POS)}
PH = {'Xq', 'Dq', 'Cq'}
xlog = lambda p: -(p * np.log2(np.where(p > 0, p, 1))).sum(-1)                 # noqa: E731


def cooc(W):
    """(n, 81) class codes, -1 for spacers -> (n, 11, 11) symmetric counts at distance 1 and 2."""
    n = len(W)
    K = np.zeros((n, 11, 11))
    for k in (1, 2):
        a, b = W[:, :-k], W[:, k:]
        ok = (a >= 0) & (b >= 0)
        r = np.nonzero(ok)[0]
        np.add.at(K, (r, a[ok], b[ok]), 1)
        np.add.at(K, (r, b[ok], a[ok]), 1)
    return K


def spectrum(K):
    q = np.clip(np.linalg.eigvalsh(K), 0, None)
    return q / q.sum(1, keepdims=True)


def segment(z, lo, hi, rng):
    tag = np.array([IX.get(str(p), -1) for p in z['token_pos'][lo:hi]])
    ph = np.isin(z['surface'][lo:hi].astype(str), list(PH))
    T = hi - lo
    w = tag[tag >= 0]
    nf = tag[(tag >= 0) & ~ph]
    out = {f'share_{p}': np.mean(w == i) for p, i in IX.items()}
    out |= {f'nf_{p}': np.mean(nf == i) for p, i in IX.items()}
    out['formula'] = np.mean(ph[tag >= 0])
    st = np.arange(R, T - R, 2 * R + 1)
    W = np.stack([tag[t - R:t + R + 1] for t in st])
    Wn = np.stack([np.where(ph, -1, tag)[t - R:t + R + 1] for t in st])
    cn = np.stack([(Wn == i).sum(1) for i in range(11)], 1).astype(float)
    out['H_nf'] = xlog(cn / cn.sum(1, keepdims=True)).mean()
    K = cooc(W)
    q = spectrum(K)
    out['S'], out['top_q'] = xlog(q).mean(), q.max(1).mean()
    out['pat'] = (2 ** xlog(q)).mean()
    sh = []
    for _ in range(DRAWS):
        X = W.copy()
        for row in X:
            m = row >= 0
            row[m] = rng.permutation(row[m])
        sh.append(xlog(spectrum(cooc(X))).mean())
    out['S_shuf'] = np.mean(sh)
    out['S_minus_shuf'] = out['S'] - out['S_shuf']
    P = (K / K.sum((1, 2), keepdims=True)).mean(0)
    for i in range(11):
        for j in range(i, 11):
            out[f'K_{POS[i]}_{POS[j]}'] = P[i, j] * (1 if i == j else 2)
    ev = [(int(p) - lo, str(l)) for p, l in zip(z['event_positions'], z['event_lemmas']) if lo <= p < hi]
    at = [None] * T
    for p, l in ev:
        at[p] = l
    C, N, Ns, Vs = Counter(), 0, [], []
    for t in range(T):
        if at[t]:
            C[at[t]] += 1
            N += 1
        o = t - 2 * R - 1
        if o >= 0 and at[o]:
            C[at[o]] -= 1
            N -= 1
            if not C[at[o]]:
                del C[at[o]]
        if t >= 2 * R:
            Ns.append(N)
            Vs.append(len(C))
    Ns, Vs = np.array(Ns[:T - 2 * R], float), np.array(Vs[:T - 2 * R], float)
    out |= {'N': Ns.mean(), 'V': Vs.mean(), 'rep': (Ns - Vs).mean(),
            'M': np.mean((Ns - Vs)[Ns > 0] / Ns[Ns > 0])}
    return out


def main():
    S = pd.read_csv(c.RES / 'prf_segments.csv')
    S = S[(S.variant == 'ph') & ~S.doc_id.str.contains('@') & ~S['empty'].astype(bool)]
    sp = pd.read_csv(c.RES / 'wb_split.csv')
    sp = sp[sp.c1]
    rows = {}
    for rid in [*sp.ai, *sp.match]:
        g = S[S.report_id == rid]
        with np.load(c.CACHE / f'{g.doc_id.iloc[0]}.npz', allow_pickle=True) as f:
            z = {k: f[k] for k in ('token_pos', 'surface', 'event_positions', 'event_lemmas')}
        v = [segment(z, int(r.tok_lo), int(r.tok_hi), np.random.default_rng([c.SEED, 77, int(r.doc_index), int(r.segment)]))
             for r in g.itertuples()]
        rows[rid] = pd.DataFrame(v).mean()
        assert abs(rows[rid]['M'] - g.level_M.mean()) < 1e-9 and abs(rows[rid]['N'] - g.events_per_window.mean()) < 1e-9
    D = pd.DataFrame(rows).T
    a, h = D.loc[sp.ai].to_numpy(float), D.loc[sp.match].to_numpy(float)
    O = pd.DataFrame({'quantity': D.columns, 'ai_median': np.median(a, 0), 'human_median': np.median(h, 0),
                      'median_paired_diff': np.median(a - h, 0), 'd': pc._stat(a.T, h.T)[0],
                      'share_ai_lower': (a < h).mean(0), 'share_ai_higher': (a > h).mean(0)})
    O.to_csv(c.RES / 'wb_shape.csv', index=False)
    pd.set_option('display.width', 200)
    print(O[~O.quantity.str.startswith('K_')].round(3).to_string())
    K = O[O.quantity.str.startswith('K_')]
    print(K.reindex(K.median_paired_diff.abs().sort_values(ascending=False).index).head(14).round(4).to_string())


if __name__ == '__main__':
    main()
