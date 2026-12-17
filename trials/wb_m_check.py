#!/usr/bin/env python3
"""Is Schema Recurrence (M) weak against the cited predecessors, and what does it add to H and S?

Post hoc, descriptive (2026-12-15), for the Limits section. Changes no stored result.
  1  the stored C2 test of M, reproduced; which readings set its max-T null; p unadjusted; step-down max-T
  2  M against predecessors by pair share, bootstrap interval, sign test; C1 on the same reports
  3  what M adds: correlation with H and S, the M gap left after removing H and S, and how well pairs
     separate with (H, S), M alone, and (H, S, M), cross-validated by pair

    python trials/wb_m_check.py     # -> results/wb_m_check.csv
"""
import numpy as np
import pandas as pd
from scipy import stats

import prf_common as c
import prf_contrasts as pc
import prf_readings as pr

D = pd.read_csv(c.RES / 'prf_documents.csv')
D = D[(D.variant == 'ph') & (D.genre == 'paper') & ~D.doc_id.str.contains('@')].set_index('report_id')
K = pr.DESCRIPTORS
out = []
say = lambda q, v, n='': (out.append((q, v, n)), print(f'{q:62s} {v:8.4f}  {n}'))      # noqa: E731


def pairs():
    match, pred = pc.pair_table(pc.catalogs()[1])
    c1 = [a for a in D.index[D.kind == 'ai'] if match.get(a) in D.index]
    pp = {a: [x for x in pred.get(a, []) if x in D.index] for a in D.index[D.kind == 'ai']}
    c2 = [a for a, v in pp.items() if v]
    return match, pp, c1, c2


def null(A, H, rng, swaps=5000):
    fl = rng.random((swaps, len(A))) < .5
    return np.stack([np.abs(pc._stat(np.where(fl, H[:, j], A[:, j]), np.where(fl, A[:, j], H[:, j]))[0]) for j in range(A.shape[1])], 1)


def stepdown(obs, N):
    o = np.argsort(-obs)
    p, run = np.empty(len(obs)), 0
    for i, j in enumerate(o):
        run = max(run, (1 + (np.nanmax(N[:, o[i:]], 1) >= obs[j]).sum()) / (len(N) + 1))
        p[j] = run
    return p


def auc_pairs(X, Y, seed=0, folds=10):
    """share of held-out pairs put in the right order by a linear discriminant fitted on the other pairs' differences"""
    d = X - Y
    f = np.random.default_rng(seed).permutation(len(d)) % folds
    ok = np.empty(len(d))
    for k in range(folds):
        t = d[f != k]
        w = np.linalg.solve(np.cov(t.T).reshape(t.shape[1], -1), t.mean(0))
        ok[f == k] = d[f == k] @ w > 0
    return ok.mean()


def main():
    match, pp, c1, c2 = pairs()
    A = D.loc[c2, K].to_numpy(float)
    H = np.stack([np.nanmean(D.loc[pp[a], K].to_numpy(float), 0) for a in c2])
    m = K.index('level_M')
    obs = np.abs(pc._stat(A.T, H.T)[0])
    N = null(A, H, pc.seed(2))
    say('C2 d of M', -obs[m], f'{len(c2)} pairs')
    say('C2 p of M, single-step max-T (stored 0.480)', (1 + (N.max(1) >= obs[m]).sum()) / 5001)
    say('C2 p of M, unadjusted', (1 + (N[:, m] >= obs[m]).sum()) / 5001)
    sd = stepdown(obs, N)
    say('C2 p of M, step-down max-T', sd[m])
    top = np.bincount(N.argmax(1), minlength=len(K)) / len(N)
    for j in np.argsort(-top)[:4]:
        say(f'  share of swaps in which the largest |d| is {K[j]}', top[j], f'observed |d| {obs[j]:.2f}; 95th pct of its null {np.quantile(N[:, j], .95):.2f}')
    say('  95th percentile of the null |d| of M itself', np.quantile(N[:, m], .95))
    print('step-down:', {k: round(p, 4) for k, p in zip(K, sd)})
    Hs = [k for k in K if k not in ('level_S',)]
    say('C2 p of M, single-step, with S left out of the family', (1 + (N[:, [K.index(k) for k in Hs]].max(1) >= obs[m]).sum()) / 5001)
    d = A[:, m] - H[:, m]
    say('C2 share of pairs with the report lower on M', np.mean(d < 0))
    say('C2 sign test p', stats.binomtest(int((d < 0).sum()), int((d != 0).sum())).pvalue)
    rng = np.random.default_rng([c.SEED, 91])
    B = [pc._stat(A[i, m], H[i, m])[0] for i in (rng.integers(0, len(A), len(A)) for _ in range(2000))]
    say('C2 d of M, bootstrap 95% low', np.quantile(B, .025)); say('C2 d of M, bootstrap 95% high', np.quantile(B, .975))
    both = [a for a in c2 if a in set(c1)]
    M = D.level_M
    say('C1 d of M on the same reports', pc._stat(M[both].to_numpy(), M[[match[a] for a in both]].to_numpy())[0], f'{len(both)} pairs')
    say('median M: reports', M[c2].median()); say('median M: matched', M[[match[a] for a in c1]].median())
    say('median M: predecessors (mean per report)', np.median(H[:, m]))
    one = [a for a in c2 if len(pp[a]) == 1]
    say('C2 d of M, reports with one predecessor', pc._stat(M[one].to_numpy(), M[[pp[a][0] for a in one]].to_numpy())[0], f'{len(one)} pairs')
    ax = ['level_H', 'level_S', 'level_M']
    for nm, X, Y in (('C1', D.loc[c1, ax].to_numpy(float), D.loc[[match[a] for a in c1], ax].to_numpy(float)),
                     ('C2', D.loc[c2, ax].to_numpy(float), np.stack([D.loc[pp[a], ax].to_numpy(float).mean(0) for a in c2]))):
        R = lambda Z: [stats.spearmanr(Z[:, 2], Z[:, i])[0] for i in (0, 1)]             # noqa: E731
        for g, Z in (('reports', X), ('human', Y)):
            h, s = R(Z)
            say(f'{nm} rho of M with H, {g}', h); say(f'{nm} rho of M with S, {g}', s)
        Z = np.vstack([X, Y]); g = np.r_[np.ones(len(X)), np.zeros(len(Y))]
        # within-group regression of M on H and S, so the group gap itself is not absorbed
        W = np.vstack([X - X.mean(0), Y - Y.mean(0)]); b = np.linalg.lstsq(W[:, :2], W[:, 2], rcond=None)[0]
        rx, ry = X[:, 2] - X[:, :2] @ b, Y[:, 2] - Y[:, :2] @ b
        say(f'{nm} d of M with H and S held fixed', pc._stat(rx, ry)[0], f'lower in {np.mean(rx < ry):.2f} of pairs')
        for nme, cols in (('H, S', [0, 1]), ('S', [1]), ('M', [2]), ('H, S, M', [0, 1, 2])):
            v = [auc_pairs(X[:, cols], Y[:, cols], s) for s in range(20)]
            say(f'{nm} held-out pairs ordered correctly, {nme}', np.mean(v))
    sp = [k for k in ('occupancy_mean_z', 'burst_share_z') if k in K]
    for k in sp:
        j = K.index(k); say(f'C2 d of {k}', pc._stat(A[:, j], H[:, j])[0], f'step-down p {sd[j]:.4f}')
    pd.DataFrame(out, columns=['quantity', 'value', 'note']).to_csv(c.RES / 'wb_m_check.csv', index=False)


if __name__ == '__main__':
    main()
