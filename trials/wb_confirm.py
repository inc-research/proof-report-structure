#!/usr/bin/env python3
"""WB W5 -- the single confirmation on half B (trials/wb_prestated.md section 5.4; Amendment 3).

What this does: no screened score passed W4, so the winners are B0 with K4 (7 scores). It scores
  half-B documents (ph) against one frozen Ref of all ℱ papers, and tests each score one-sided in
  its half-A direction, with Westfall-Young max-T over the 7. Pass: p_wy < 0.05, directional
  paired PoS >= 0.70, and the C2 bar (same sign, |d| >= 0.3) on half B's C2 pairs. It also
  reports half-B bootstrap CIs and, descriptively, all pairs (half A as screened + half B).
Why: the pre-stated out-of-sample check of the headline. RUN ONCE: refuses if wb_confirm.csv
  exists. Only B0/K4 are computed on half B (no screened score).

    ../.venv/bin/python wb_confirm.py

Inputs: as wb_screen.py, plus results/wb_scores.csv and wb_screen.csv (half A).
Outputs: results/wb_confirm.csv, results/wb_confirm_scores.csv, trials/WB_RESULTS.md.
"""

import sys
import time

import numpy as np
import pandas as pd

import prf_contrasts as pc
import wb_core as wb
import wb_screen as ws

RES = ws.RES
OUT = RES / 'wb_confirm.csv'
WIN = ws.B0 + ws.K4
SEED_BOOT = 51


def b0k4(doc, ref):
    """The 7 B0/K4 scores of wb_core.score, computed alone (no screened score)."""
    m = wb.seg_means(doc)
    z = (m - ref.mu) / ref.sd
    out = {'b0_zH': z[0], 'b0_zS': z[1], 'b0_zM': z[2], 'b0_dHS': (abs(z[0]) + abs(z[1])) / 2}
    for j, a in enumerate(wb.AXES):
        col = ref.means[:, j]
        out[f'k4_p{a}'] = ((col < m[j]).sum() + 0.5 * (col == m[j]).sum()) / len(col)
    return out


def pos_dir(a, h, sign):
    d = np.asarray(a, float) - np.asarray(h, float)
    d = d[np.isfinite(d)]
    return float(np.mean(np.sign(d) == sign) + 0.5 * np.mean(d == 0)) if len(d) else np.nan


def boot_ci(A, H):
    rng = np.random.default_rng([wb.SEED, SEED_BOOT])
    B = np.empty((ws.BOOT, A.shape[1]))
    for b in range(ws.BOOT):
        ix = rng.integers(0, len(A), len(A))
        B[b] = ws.stat_d(A[ix], H[ix])
    return np.nanpercentile(B, 2.5, axis=0), np.nanpercentile(B, 97.5, axis=0)


def main():
    if OUT.exists():
        sys.exit(f'{OUT.name} exists: W5 runs once (Amendment 3.7). Not rerunning.')
    t0 = time.time()
    P, cat = ws.tables()
    S, F, field = ws.make_split(P, cat)
    screen = pd.read_csv(RES / 'wb_screen.csv').set_index('score')
    sign = np.array([np.sign(screen.loc[k, 'd_c1']) for k in WIN])

    # the light scorer must equal wb_core.score on half-A documents (before any half-B read)
    fdocs = {f: ws.load_doc(f, 'ph') for f in field}
    ref = wb.Ref([fdocs[f] for f in field])
    for rid in [r for r in S[S.half == 'A'].ai][:3]:
        d = ws.load_doc(rid, 'ph')
        full, light = wb.score(d, ref), b0k4(d, ref)
        assert all(full[k] == light[k] for k in WIN), 'b0k4 differs from wb_core.score'
    print('light B0/K4 scorer identical to wb_core.score on 3 half-A documents', flush=True)

    B = S[S.half == 'B']
    rows = []
    for r in B.itertuples():
        for role, rid in [('ai', r.ai)] + ([('match', r.match)] if r.match else []) + \
                [('pred', x) for x in r.preds.split('|') if x]:
            assert rid not in set(field), f'{rid} is in the field'
            rows.append({'variant': 'ph', 'pair': r.ai, 'role': role, 'doc': rid,
                         'n_field': len(field), **b0k4(ws.load_doc(rid, 'ph'), ref)})
    TB = pd.DataFrame(rows)
    TB.to_csv(RES / 'wb_confirm_scores.csv', index=False)
    ix = [wb.SCORES.index(k) for k in WIN]

    def sub(T, contrast):
        T = T.copy()
        for k in wb.SCORES:
            if k not in T:
                T[k] = np.nan
        A, H, ids = ws.arrays(T, contrast)
        return A[:, ix], H[:, ix], ids

    A1, H1, id1 = sub(TB, 'C1')
    A2, H2, id2 = sub(TB, 'C2')
    c1 = wb.paired_onesided(A1, H1, sign, pc.seed(21, 'ph', 'all'))
    c2d = ws.stat_d(A2, H2)
    lo, hi = boot_ci(A1, H1)
    TA = pd.read_csv(RES / 'wb_scores.csv')
    TA = TA[TA.variant == 'ph']
    aA1, aH1, _ = ws.arrays(TA, 'C1')
    aA2, aH2, _ = ws.arrays(TA, 'C2')
    allc1 = wb.paired(np.vstack([aA1[:, ix], A1]), np.vstack([aH1[:, ix], H1]),
                      pc.seed(31, 'ph', 'all'))
    allc2 = wb.paired(np.vstack([aA2[:, ix], A2]), np.vstack([aH2[:, ix], H2]),
                      pc.seed(32, 'ph', 'all'))
    out = []
    for j, k in enumerate(WIN):
        pos = pos_dir(A1[:, j], H1[:, j], sign[j])
        c2ok = bool(np.sign(c2d[j]) == sign[j] and abs(c2d[j]) >= ws.SESOI)
        out.append({'score': k, 'family': 'B0' if k in ws.B0 else 'K4',
                    'direction': '+' if sign[j] > 0 else '−',
                    'd_halfA': screen.loc[k, 'd_c1'], 'n_c1_B': int(np.isfinite(A1[:, j] - H1[:, j]).sum()),
                    'd_B': c1['stat'][j], 'ci_lo_B': lo[j], 'ci_hi_B': hi[j],
                    'p_one_B': c1['p_one'][j], 'p_wy_B': c1['p_wy'][j], 'pos_dir_B': pos,
                    'n_c2_B': int(np.isfinite(A2[:, j] - H2[:, j]).sum()), 'd_c2_B': c2d[j],
                    'c2_bar_B': c2ok,
                    'confirmed': bool(c1['p_wy'][j] < 0.05 and pos >= 0.70 and c2ok),
                    'd_all_c1': allc1['stat'][j], 'p_wy_all_c1': allc1['p_wy'][j],
                    'n_all_c1': int(allc1['n'][j]), 'd_all_c2': allc2['stat'][j],
                    'p_wy_all_c2': allc2['p_wy'][j], 'n_all_c2': int(allc2['n'][j])})
    R = pd.DataFrame(out)
    R.to_csv(OUT, index=False)
    write_results(R, len(id1), len(id2), len(B), len(field), time.time() - t0)
    print(R.to_string())


def write_results(R, n1, n2, nB, nF, secs):
    f = lambda x: f'{x:+.2f}'                                   # noqa: E731
    yn = lambda x: '✓' if x else '✗'                             # noqa: E731
    L = ['# WB results: the headline measure (W4 screening, W5 confirmation)', '',
         f'*W5 run {time.strftime("%Y-%m-%d %H:%M")}, {secs:.0f} s. Pre-statement: '
         '`trials/wb_prestated.md` (frozen 2026-12-11; Amendments 1–3). Screening card: '
         '`trials/wb_screen.md`.*', '',
         '## Selection (W4, half A)', '',
         'No screened candidate passed S1–S7 on half A, so by the pre-stated fallback (§5.3) the '
         'headline is **B0, the per-axis delta of the core vector against the human reference '
         'field, with K4 (its percentile in the field)**. S6: judged legible by the user '
         '(2026-12-11).', '',
         f'## Confirmation (W5, half B: {nB} AI papers, {n1} C1 pairs, {n2} C2 pairs; '
         f'frozen field of {nF} half-A human papers)', '',
         'One-sided in the half-A direction, Westfall–Young max-T over the 7. Confirmed = '
         'p_wy < 0.05 **and** directional PoS ≥ 0.70 **and** C2 same sign with |d| ≥ 0.3.', '',
         '| score | dir. | d half A | d half B | 95% CI (B) | p_wy (B) | PoS (B) | C2 d (B) | '
         'C2 bar | **confirmed** |', '|---|---|---:|---:|---|---:|---:|---:|---|---|']
    for r in R.itertuples():
        L.append(f'| {r.score} | {r.direction} | {f(r.d_halfA)} | {f(r.d_B)} | '
                 f'[{r.ci_lo_B:+.2f}, {r.ci_hi_B:+.2f}] | {r.p_wy_B:.4f} | {r.pos_dir_B:.2f} | '
                 f'{f(r.d_c2_B)} | {yn(r.c2_bar_B)} | **{yn(r.confirmed)}** |')
    L += ['', '## All pairs (descriptive; half A leave-own-pair-out + half B frozen field)', '',
          '| score | d C1 | p_wy C1 (two-sided) | n C1 | d C2 | p_wy C2 | n C2 |',
          '|---|---:|---:|---:|---:|---:|---:|']
    for r in R.itertuples():
        L.append(f'| {r.score} | {f(r.d_all_c1)} | {r.p_wy_all_c1:.4f} | {r.n_all_c1} | '
                 f'{f(r.d_all_c2)} | {r.p_wy_all_c2:.4f} | {r.n_all_c2} |')
    L += ['', 'd = PRF\'s median paired difference (AI − human) / pooled SD. B0: z_a = (document '
          'mean − field mean) / field SD of paper means; Δ_HS = (|z_H| + |z_S|)/2. K4: the '
          'document mean\'s mid-rank percentile among the field papers\' means.', '']
    (ws.ROOT / 'trials' / 'WB_RESULTS.md').write_text('\n'.join(L))


if __name__ == '__main__':
    main()
