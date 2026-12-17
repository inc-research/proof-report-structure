#!/usr/bin/env python3
"""WB section 8 -- the trimming ledger (trials/wb_prestated.md section 8; Amendment 4).

What this does: gives each of the 17 PRF readings one status (by construction, covariate, merged,
  retired, kept, MM map, or not kept / unresolved) from half-A document means.
Why: the reports need about 4-5 readings that each carry their own signal. The rule decides
  first; the user then reviews it.

    ../.venv/bin/python wb_trim.py

Inputs: prf_documents.csv, prf_contrasts.csv (published C1 d and claims), wb_split.csv,
  wb_field.csv. Output: results/wb_trim.csv (deterministic).
Check: the published C1 d of all 17 readings is reproduced on the full 199 pairs first.
"""

import numpy as np
import pandas as pd

import prf_contrasts as pc
import wb_core as wb
import wb_screen as ws

RES = ws.RES
DESC = list(pc.DESC)
FAMILY = {'levels': ['level_H', 'level_S'],
          'M': ['level_M', 'step_M'],
          'lemma': ['level_H_lemma', 'events_per_window'],
          'motion': ['step_S', 'step_H'],
          'MM': ['occupancy_mean_z', 'burst_share_z', 'lemma_gap_cv_z', 'r2_mean_z', 'r2_sd_z'],
          'covariate': ['math_H', 'math_S', 'math_M', 'punct_fraction']}
FAM = {k: f for f, ks in FAMILY.items() for k in ks}
AXES = ('level_H', 'level_S', 'level_M')
RHO = 0.8
SEED_TOST = 61
assert sorted(FAM) == sorted(DESC)


def published():
    T = pd.read_csv(RES / 'prf_contrasts.csv', low_memory=False)
    c1 = T[(T.contrast == 'C1') & (T.variant == 'ph') & (T.scope == 'all')].set_index('descriptor')
    cr = T[T.contrast == 'criteria_ai_human'].set_index('descriptor')
    return c1.stat.astype(float), cr.claim.astype(str) == 'True'


def rho(X):
    return pd.DataFrame(X).corr(method='spearman')


def boot90(A, H):
    """90% percentile CI of PRF's d, the same pair resamples for every reading (A4.7)."""
    rng = np.random.default_rng([wb.SEED, SEED_TOST])
    B = np.array([ws.stat_d(A[ix], H[ix]) for ix in
                  (rng.integers(0, len(A), len(A)) for _ in range(ws.BOOT))])
    return np.nanpercentile(B, 5, axis=0), np.nanpercentile(B, 95, axis=0)


def ledger(D, match, pred, ai, field, d_pub, claim):
    """D: prepared ph documents indexed by report_id; ai, field: half-A report ids."""
    A, H, ids = pc.ai_human_arrays(D.loc[sorted(set(ai) | set(match[a] for a in ai if a in match
                                   and match[a] in D.index))].reset_index(), DESC, 'C1', match, pred)
    d = ws.stat_d(A, H)
    lo, hi = boot90(A, H)
    Ra, Rh = rho(D.loc[ai, DESC]), rho(D.loc[field, DESC])
    Rp = rho(D.loc[list(ai) + list(field), DESC])
    rows = []
    for j, k in enumerate(DESC):
        mates = [m for m in FAMILY[FAM[k]] if m != k]
        rank = lambda m: (m in AXES, abs(d_pub[m]))                      # noqa: E731
        near = max(mates, key=lambda m: min(abs(Ra.loc[k, m]), abs(Rh.loc[k, m])))
        into = [m for m in mates if rank(m) > rank(k) and Ra.loc[k, m] * Rh.loc[k, m] > 0 and
                min(abs(Ra.loc[k, m]), abs(Rh.loc[k, m])) >= RHO]
        tost = bool(lo[j] > -ws.SESOI and hi[j] < ws.SESOI)
        target = max(into, key=rank) if into else ''
        if k in AXES:
            status = 'kept (axis)'
        elif FAM[k] == 'covariate':
            status = 'covariate'
        elif target:
            status = 'merged'
        elif tost:
            status = 'retired'
        elif claim[k]:
            status = 'MM map' if FAM[k] == 'MM' else 'kept'
        else:
            status = 'not kept, unresolved'
        rows.append({'reading': k, 'family': FAM[k], 'prf_d': d_pub[k], 'prf_claim': bool(claim[k]),
                     'n_pairs': len(ids), 'd_halfA': d[j], 'ci90_lo': lo[j], 'ci90_hi': hi[j],
                     'tost_inside': tost, 'nearest': near, 'rho_ai': Ra.loc[k, near],
                     'rho_human': Rh.loc[k, near], 'rho_pooled': Rp.loc[k, near],
                     'n_ai': len(ai), 'n_human': len(field), 'merged_into': target,
                     'status': status})
    return pd.DataFrame(rows)


def load():
    P, cat = ws.tables()
    match, pred = pc.pair_table(cat[1])
    D = P['ph']
    S = pd.read_csv(RES / 'wb_split.csv')
    F = pd.read_csv(RES / 'wb_field.csv')
    ai = sorted(S[S.half == 'A'].ai)
    field = sorted(F[F.in_field].human)
    assert (len(ai), len(field)) == (99, 274), (len(ai), len(field))
    d_pub, claim = published()
    return D, match, pred, ai, field, d_pub, claim


def main():
    D, match, pred, ai, field, d_pub, claim = load()
    A, H, ids = pc.ai_human_arrays(D.reset_index(), DESC, 'C1', match, pred)
    err = np.abs(ws.stat_d(A, H) - d_pub[DESC].to_numpy()).max()
    assert len(ids) == 199 and err < 1e-9, (len(ids), err)
    print(f'published C1 d reproduced on {len(ids)} pairs (max diff {err:.1e})')
    R = ledger(D, match, pred, ai, field, d_pub, claim)
    assert (R.n_pairs == 98).all()
    R.to_csv(RES / 'wb_trim.csv', index=False)
    print(R.drop(columns=['n_ai', 'n_human', 'n_pairs']).round(3).to_string())


if __name__ == '__main__':
    main()
