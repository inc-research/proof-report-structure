#!/usr/bin/env python3
"""PRF exploratory descriptives (POST-HOC; not part of the frozen pre-statement).

What this builds: descriptive views behind the N5 headline, for the draft report
  (trials/PRF_REPORT_DRAFT.html). Nothing here is a claim and nothing here tests anything:
  there are no p-values. Bootstrap intervals, where given, are descriptive and labelled exploratory.
Why: the nine pre-stated claims say *that* AI-lab reports differ. These views ask how much single
  papers overlap, whether the gap is general across disciplines, where in a paper it sits, how it
  varies with length, what the covariates look like, how uniform AI writing is, and how many
  independent signals the nine claims carry.

    python trials/prf_explore.py     # -> trials/results/prf_explore.json

Pairs are exactly those of prf_contrasts.py (C1 199, C2 177): the same catalogs, prepare() and
ai_human_arrays(). A sanity check recomputes C1 for the nine claims and asserts it matches
prf_contrasts.csv to 3 dp. Reads only the two reading tables, the catalogs and the contrasts.
"""

import json

import numpy as np
import pandas as pd

import prf_common as c
import prf_contrasts as pc

OUT = c.RES / 'prf_explore.json'
MIN_DISC_PAIRS = 10
BOOT = 2000
COVS = ['math_per_1k_words', 'display_share', 'math_tokens_per_object', 'refs_per_1k_words',
        'cites_per_1k_words', 'pre2022_ref_share', 'no_bibliography', 'T_ph']


def load():
    D = pd.read_csv(c.RES / 'prf_documents.csv', keep_default_na=False, na_values=[''])
    S = pd.read_csv(c.RES / 'prf_segments.csv', keep_default_na=False, na_values=[''])
    for X in (D, S):
        for b in ('math_repair', 'pdf_route', 'short', 'empty'):
            if b in X:
                X[b] = X[b].astype(str) == 'True'
        for s in ('family', 'discipline'):
            if s in X:
                X[s] = X[s].fillna('').astype(str)
    T = pd.read_csv(c.RES / 'prf_contrasts.csv')
    return D, S, T


def pooled_sd(A, H):
    return np.sqrt((np.nanvar(A, 0, ddof=1) + np.nanvar(H, 0, ddof=1)) / 2)


def boot_ci(d, sd, rng, n=BOOT):
    """Descriptive bootstrap interval of median(d) / sd over pairs (exploratory)."""
    d = d[np.isfinite(d)]
    if len(d) < 5:
        return [np.nan, np.nan]
    idx = rng.integers(len(d), size=(n, len(d)))
    m = np.median(d[idx], axis=1) / sd
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def r(x, k=4):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return None
    return round(float(x), k)


def main():
    D, S, T = load()
    cat = pc.catalogs()
    match, pred = pc.pair_table(cat[1])
    Dph = pc.prepare(D[D.variant == 'ph'], S, cat)
    crit = T[T.contrast == 'criteria_ai_human'].set_index('descriptor')
    CLAIMS = [k for k in pc.DESC if bool(crit.loc[k, 'claim'])]
    c1 = T[(T.contrast == 'C1') & (T.variant == 'ph') & (T.scope == 'all')].set_index('descriptor')
    sign = {k: np.sign(c1.loc[k, 'stat']) for k in pc.DESC}
    rng = np.random.default_rng([c.SEED, 900])
    out = {'note': 'POST-HOC exploratory descriptives; no tests; not part of prf_prestated.md',
           'claims': CLAIMS}

    # ---- pairs, and the sanity check against prf_contrasts.csv
    A1, H1, ids1 = pc.ai_human_arrays(Dph, pc.DESC, 'C1', match, pred)
    A2, H2, ids2 = pc.ai_human_arrays(Dph, pc.DESC, 'C2', match, pred)
    st1, _ = pc._stat(np.where(np.isfinite(A1) & np.isfinite(H1), A1, np.nan).T,
                      np.where(np.isfinite(A1) & np.isfinite(H1), H1, np.nan).T)
    for j, k in enumerate(pc.DESC):
        if k in CLAIMS:
            assert abs(st1[j] - c1.loc[k, 'stat']) < 5e-4, (k, st1[j], c1.loc[k, 'stat'])
    out['sanity'] = {'n_c1': len(ids1), 'n_c2': len(ids2), 'c1_matches_contrasts_csv': True}
    print(f'sanity: C1 {len(ids1)} pairs, C2 {len(ids2)} pairs; nine C1 stats match the csv')
    J = {k: j for j, k in enumerate(pc.DESC)}
    sd1 = pooled_sd(A1, H1)
    X = Dph.set_index('report_id')

    # ---- 1. overlap: how separable are single papers?
    ov = []
    for k in pc.DESC:
        j = J[k]
        d1 = A1[:, j] - H1[:, j]
        d2 = A2[:, j] - H2[:, j]
        ok1, ok2 = np.isfinite(d1), np.isfinite(d2)
        a, h = A1[ok1, j], H1[ok1, j]
        # common-language effect size: P(random AI paper > random matched human paper)
        cl = float(((a[:, None] > h[None, :]).mean() + 0.5 * (a[:, None] == h[None, :]).mean()))
        ov.append({'k': k, 'claim': k in CLAIMS, 'sign': int(sign[k]),
                   'pair_share_c1': r((np.sign(d1[ok1]) == sign[k]).mean(), 3),
                   'pair_share_c2': r((np.sign(d2[ok2]) == sign[k]).mean(), 3),
                   'p_ai_higher': r(cl, 3),
                   'ci_c1': [r(x, 3) for x in boot_ci(d1, sd1[j], rng)]})
    out['overlap'] = ov
    # histograms of the documents for the claims (C1 AI vs C1 matched human)
    hist = {}
    for k in CLAIMS:
        j = J[k]
        a, h = A1[:, j], H1[:, j]
        allv = np.concatenate([a[np.isfinite(a)], h[np.isfinite(h)]])
        lo, hi = np.percentile(allv, [0.5, 99.5])
        edges = np.linspace(lo, hi, 25)
        hist[k] = {'edges': [r(e, 5) for e in edges],
                   'ai': np.histogram(np.clip(a, lo, hi), edges)[0].tolist(),
                   'human': np.histogram(np.clip(h, lo, hi), edges)[0].tolist(),
                   'ai_median': r(np.nanmedian(a), 5), 'human_median': r(np.nanmedian(h), 5)}
    out['hist'] = hist

    # ---- 2. discipline: is the gap general?  (median diff / full-sample pooled SD)
    disc = np.array([X.loc[i, 'disc'] for i in ids1])
    rows = []
    for dname in sorted(set(disc)):
        m = disc == dname
        if m.sum() < MIN_DISC_PAIRS or not dname:
            continue
        row = {'disc': dname, 'n': int(m.sum())}
        for k in CLAIMS:
            j = J[k]
            row[k] = r(np.nanmedian(A1[m, j] - H1[m, j]) / sd1[j], 3)
        rows.append(row)
    rest = ~np.isin(disc, [x['disc'] for x in rows])
    row = {'disc': f'all other ({len(set(disc[rest]))} fields)', 'n': int(rest.sum())}
    for k in CLAIMS:
        row[k] = r(np.nanmedian(A1[rest, J[k]] - H1[rest, J[k]]) / sd1[J[k]], 3)
    rows.append(row)
    out['discipline'] = rows

    # ---- 3. segment position: front / middle / back within each document (ph, C1 docs)
    Sp = S[(S.variant == 'ph') & (S.genre == 'paper') & ~S['empty'] &
           ~S.doc_id.str.contains('@')].copy()
    Sp = Sp.sort_values(['doc_id', 'position'])
    Sp['rank'] = Sp.groupby('doc_id').cumcount()
    Sp['nseg'] = Sp.groupby('doc_id').segment.transform('count')
    Sp = Sp[Sp.nseg >= 3]
    Sp['part'] = np.where(Sp['rank'] == 0, 'front',
                          np.where(Sp['rank'] == Sp.nseg - 1, 'back', 'middle'))
    c1docs = set(ids1) | {match[i] for i in ids1}
    Sp = Sp[Sp.report_id.isin(c1docs)]
    Sp['grp'] = np.where(Sp.kind == 'ai', 'ai', 'human')
    pos = {'n_docs': {g: int(Sp[Sp.grp == g].doc_id.nunique()) for g in ('ai', 'human')},
           'rows': []}
    for k in CLAIMS:
        sd = Sp[k].std(ddof=1)
        row = {'k': k}
        for part in ('front', 'middle', 'back'):
            ga = Sp[(Sp.grp == 'ai') & (Sp.part == part)][k]
            gh = Sp[(Sp.grp == 'human') & (Sp.part == part)][k]
            row[part] = {'ai': r(ga.mean(), 5), 'human': r(gh.mean(), 5),
                         'gap_sd': r((ga.mean() - gh.mean()) / sd, 3)}
        pos['rows'].append(row)
    out['position'] = pos

    # ---- 4. length band of the AI paper
    band = np.array([X.loc[i, 'band'] for i in ids1])
    names = ['< 7.5k', '7.5–15k', '15–30k', '≥ 30k']
    rows = []
    for b in range(4):
        m = band == b
        row = {'band': names[b], 'n': int(m.sum())}
        for k in CLAIMS:
            row[k] = r(np.nanmedian(A1[m, J[k]] - H1[m, J[k]]) / sd1[J[k]], 3) if m.sum() else None
        rows.append(row)
    out['length'] = rows

    # ---- 5. covariates: math density and provenance
    cov = []
    A, H, _ = pc.ai_human_arrays(Dph, COVS, 'C1', match, pred)
    Ap, Hp, _ = pc.ai_human_arrays(Dph, COVS, 'C2', match, pred)
    for j, k in enumerate(COVS):
        ok = np.isfinite(A[:, j]) & np.isfinite(H[:, j])
        okp = np.isfinite(Ap[:, j]) & np.isfinite(Hp[:, j])
        s = pooled_sd(A[ok, j], H[ok, j])
        sp_ = pooled_sd(Ap[okp, j], Hp[okp, j])
        cov.append({'k': k,
                    'ai': r(np.nanmedian(Dph[Dph.kind == 'ai'][k]), 4),
                    'matched': r(np.nanmedian(Dph[Dph.kind == 'human_matched'][k]), 4),
                    'pred': r(np.nanmedian(Dph[Dph.kind == 'human_pred'][k]), 4),
                    'ai_mean': r(np.nanmean(Dph[Dph.kind == 'ai'][k]), 4),
                    'matched_mean': r(np.nanmean(Dph[Dph.kind == 'human_matched'][k]), 4),
                    'c1_d': r(np.median(A[ok, j] - H[ok, j]) / s, 3) if s > 0 else None,
                    'c2_d': r(np.median(Ap[okp, j] - Hp[okp, j]) / sp_, 3) if sp_ > 0 else None,
                    'n': int(ok.sum())})
    out['covariates'] = cov
    out['ref_source'] = {g: Dph[Dph.kind == g].ref_source.value_counts().to_dict()
                         for g in ('ai', 'human_matched', 'human_pred')}

    # ---- 6. spread: is AI writing more uniform?
    O = Dph[Dph.lab == 'openai']
    Hm = Dph[Dph.kind == 'human_matched']
    out['spread'] = [{'k': k, 'claim': k in CLAIMS,
                      'sd_ai': r(np.nanstd(A1[:, J[k]], ddof=1), 5),
                      'sd_human': r(np.nanstd(H1[:, J[k]], ddof=1), 5),
                      'ratio_c1': r(np.nanstd(A1[:, J[k]], ddof=1) / np.nanstd(H1[:, J[k]], ddof=1), 3),
                      'ratio_openai': r(O[k].std(ddof=1) / Hm[k].std(ddof=1), 3)}
                     for k in pc.DESC]

    # ---- 7. how many independent signals among the nine?  (Spearman, within group)
    def spearman(M):
        R = pd.DataFrame(M, columns=CLAIMS).rank().to_numpy()
        return np.corrcoef(R[np.isfinite(R).all(1)].T)
    Ca = A1[:, [J[k] for k in CLAIMS]]
    Ch = H1[:, [J[k] for k in CLAIMS]]
    Ra, Rh = spearman(Ca), spearman(Ch)
    Dd = Ca - Ch
    Rd = spearman(Dd)

    def eff_dims(R):
        ev = np.clip(np.linalg.eigvalsh(R)[::-1], 0, None)
        return ev, float(ev.sum() ** 2 / (ev ** 2).sum())
    eva, pra = eff_dims(Ra)
    evh, prh = eff_dims(Rh)
    evd, prd = eff_dims(Rd)
    out['correlation'] = {'order': CLAIMS,
                          'ai': np.round(Ra, 3).tolist(), 'human': np.round(Rh, 3).tolist(),
                          'pair_diff': np.round(Rd, 3).tolist(),
                          'eig_ai': np.round(eva, 3).tolist(), 'eig_human': np.round(evh, 3).tolist(),
                          'eig_diff': np.round(evd, 3).tolist(),
                          'eff_dims_ai': r(pra, 2), 'eff_dims_human': r(prh, 2),
                          'eff_dims_diff': r(prd, 2)}

    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f'{OUT.name} written')

    # ---- summary
    print('\noverlap (claims): pair share on claimed side C1/C2, P(AI>H)')
    for o in ov:
        if o['claim']:
            print(f"  {o['k']:20s} {o['pair_share_c1']:.2f} / {o['pair_share_c2']:.2f}  "
                  f"{o['p_ai_higher']:.2f}  CI {o['ci_c1']}")
    print('\ndiscipline (median diff / SD):')
    for x in out['discipline']:
        print(f"  {x['disc'][:34]:34s} n={x['n']:3d}  " +
              ' '.join(f"{x[k]:+.2f}" for k in CLAIMS))
    print('  cols:', CLAIMS)
    print('\nposition gap (AI-H)/SD front/middle/back:', pos['n_docs'])
    for x in pos['rows']:
        print(f"  {x['k']:20s} " + ' '.join(f"{x[p]['gap_sd']:+.2f}" for p in ('front', 'middle', 'back')))
    print('\nlength:')
    for x in out['length']:
        print(f"  {x['band']:8s} n={x['n']:3d} " + ' '.join(
            f"{x[k]:+.2f}" if x[k] is not None else '  -  ' for k in CLAIMS))
    print('\ncovariates: median ai / matched / pred, C1 d, C2 d')
    for x in cov:
        print(f"  {x['k']:24s} {x['ai']} / {x['matched']} / {x['pred']}  {x['c1_d']}  {x['c2_d']}")
    print('\nspread SD ratio AI/H (C1), OpenAI/matched:')
    for x in out['spread']:
        print(f"  {x['k']:20s} {x['ratio_c1']}  {x['ratio_openai']}  {'claim' if x['claim'] else ''}")
    cr = out['correlation']
    print(f"\neffective dims (participation ratio) of 9 claims: AI {cr['eff_dims_ai']}, "
          f"human {cr['eff_dims_human']}, pair diffs {cr['eff_dims_diff']}")
    print('  eig diff:', cr['eig_diff'])
    print('  pair-diff Spearman:')
    for k, row in zip(CLAIMS, cr['pair_diff']):
        print(f"   {k[:14]:14s} " + ' '.join(f"{v:+.2f}" for v in row))


if __name__ == '__main__':
    main()
