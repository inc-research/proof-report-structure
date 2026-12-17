#!/usr/bin/env python3
"""PRF N3.3 -- the contrasts (pre-statement section 4), the confound controls (section 6) and the
claim criteria (section 5).

What this builds: the comparisons. Each AI-lab paper is set against a matched human paper (C1)
  and against the papers it cites (C2). The labs are compared with each other on matched
  subsamples (C3), two single cases are placed (C4), and the share of returns that comes from
  mathematical vocabulary is compared (C5). Every result is then rerun under each confound
  control, and the section 5 criteria are checked mechanically.
Why: a difference counts only if it meets the criteria fixed before the data were read (section
  5). Writing them as code means no reading can be "interpreted into" a claim.

    python trials/prf_contrasts.py      # prf_documents.csv + prf_segments.csv
                                                  #   -> trials/results/prf_contrasts.csv

Inputs are only the two reading tables (light; no corpus access) plus the catalogs for pairing.

  C1   AI paper vs its human_matched paper. Statistic per descriptor: median paired difference
       (AI - human) / pooled within-group SD. Null: 5,000 within-pair label swaps (the same swaps
       for every descriptor). p_wy: Westfall-Young single-step max-T over the 17 DESCRIPTORS
       (amendment A1).
  C2   AI paper vs the mean of its human_pred papers present (1-3); as C1. Reach reported.
  C3   OpenAI vs Google, OpenAI vs Anthropic: 500 seeded OpenAI subsamples of the other lab's n,
       matched per paper on (discipline, length band), falling back to band, then discipline, then
       any. Statistic: standardised mean difference. Topic floor: the same subsample's matched
       human papers. Leave-one-out on the smaller lab.
  C4   oai-0612 against the OpenAI papers of its discipline; oai-0738 vs ant-002, each
       against the other's segment distribution (component z).
  C5   level_M(spoken) - level_M(ph) and burst_share(spoken) - burst_share(ph), AI vs matched
       human, as C1 (max-T over these 2).
Scopes (section 6), every C1 / C2 / C5 rerun: all, resid (each descriptor residualised per
  segment on math_per_1k_words and punct_fraction, pooled OLS over paper segments of the variant,
  then averaged per document), no_pdf, no_math_repair, no_edit_check, k75 (symbol windows for
  the level descriptors). C1 and C2 also run on prose (criterion 3).
Floors: topic (section 6.2), the T0 ratio (mean |difference| over different-discipline / same-
  discipline human pairs) and the floor itself, the median over discipline pairs (each with
  >= 5 human papers) of |difference of discipline means| / pooled SD. Family (section 6.5): the
  pooled within-family SD / the OpenAI SD.
Seeds: default_rng([20261126, 100 + contrast, variant, scope, ...]); see SEED_ID.
"""

import itertools

import numpy as np
import pandas as pd

import prf_common as c
import prf_readings as rr

DESC = rr.DESCRIPTORS
LEVEL_K75 = {k: f'{k}_k75' for k in ('level_H', 'level_S', 'level_M', 'step_H', 'step_S',
                                     'step_M')}
SWAPS = 5000
SUBSAMPLES = 500
BANDS = (0, 7500, 15000, 30000, np.inf)
SCOPES = ('all', 'resid', 'no_pdf', 'no_math_repair', 'no_edit_check', 'k75')
VAR_ID = {'ph': 0, 'prose': 1, 'spoken': 2}
SCOPE_ID = {s: i for i, s in enumerate(SCOPES)}
LAB_ID = {'google': 1, 'anthropic': 2}
OUT = c.RES / 'prf_contrasts.csv'
PDF_S_FLOOR = 0.04          # section 6.3: S differences under 0.04 from PDF papers are not read
MIN_DISC = 5


# ------------------------------------------------------------------ tables

def catalogs():
    h = pd.read_csv(c.ROOT / 'prove' / 'catalog_human.csv', dtype=str, keep_default_na=False)
    a = pd.read_csv(c.ROOT / 'prove' / 'catalog.csv', dtype=str, keep_default_na=False)
    return a, h


def residualise(S, cols, covs=('math_per_1k_words', 'punct_fraction')):
    """Per variant, OLS of each descriptor on the covariates over paper segments; residuals
    replace the values (a covariate is residualised on the others only)."""
    S = S.copy()
    for v, g in S.groupby('variant'):
        idx = g.index[(g.genre == 'paper') & ~g['empty'].astype(bool)]
        for col in cols:
            use = [k for k in covs if k != col]
            y = S.loc[idx, col].to_numpy(float)
            X = np.column_stack([np.ones(len(idx))] + [S.loc[idx, k].to_numpy(float) for k in use])
            ok = np.isfinite(y) & np.isfinite(X).all(1)
            if ok.sum() <= X.shape[1]:
                continue
            beta = np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
            res = np.full(len(idx), np.nan)
            res[ok] = y[ok] - X[ok] @ beta
            S.loc[idx, col] = res
    return S


def doc_means(S, cols):
    use = S[~S['empty'].astype(bool)]
    meta = ['report_id', 'route', 'variant', 'kind', 'lab', 'genre', 'discipline', 'family',
            'math_repair', 'pdf_route', 'T_ph'] if 'T_ph' in S else \
        ['report_id', 'route', 'variant', 'kind', 'lab', 'genre', 'discipline', 'family',
         'math_repair', 'pdf_route']
    return use.groupby('doc_id').agg({**{k: 'first' for k in meta},
                                      **{k: 'mean' for k in cols}}).reset_index()


def prepare(D, S=None, cat=None):
    """Primary-route paper documents, with effective discipline, length band and coded
    involvement. D: prf_documents rows (any scope's values)."""
    a, h = cat or catalogs()
    D = D[(D.genre == 'paper') & ~D.doc_id.str.contains('@')].copy()
    disc = dict(zip(a.report_id, a.discipline))
    disc.update(dict(zip(h.report_id, h.discipline)))
    via = {r.matched_to: r.discipline for r in h.itertuples() if r.matched_to}
    D['disc'] = [disc.get(r) or via.get(r, '') for r in D.report_id]
    if 'T_ph' not in D and S is not None:
        D = D.merge(S.groupby('doc_id').T_ph.first().rename('T_ph'), on='doc_id', how='left')
    if 'T_ph' in D:
        D['band'] = np.digitize(D.T_ph.to_numpy(float), BANDS[1:-1])
    if 'human_involvement_coded' not in D:
        import prf_provenance as pv
        D['human_involvement_coded'] = [pv.involvement(r, k) for r, k in zip(D.report_id, D.kind)]
    return D


def pair_table(h):
    """{ai: matched human} and {ai: [predecessors]} from the human catalog."""
    match = {r.matched_to: r.report_id for r in h.itertuples() if r.matched_to}
    pred = {}
    for r in h.itertuples():
        for ai in filter(None, r.predecessor_of.split('|')):
            pred.setdefault(ai, []).append(r.report_id)
    return match, pred


# ------------------------------------------------------------------ the paired test

def _stat(A, H):
    d = A - H
    with np.errstate(all='ignore'):
        sd = np.sqrt((np.nanvar(A, axis=-1, ddof=1) + np.nanvar(H, axis=-1, ddof=1)) / 2)
        return np.nanmedian(d, axis=-1) / sd, np.nanmedian(d, axis=-1)


def paired_test(A, H, rng, swaps=SWAPS):
    """A, H: (n pairs, p descriptors). Returns dict of arrays over descriptors."""
    A, H = np.asarray(A, float), np.asarray(H, float)
    valid = np.isfinite(A) & np.isfinite(H)
    A = np.where(valid, A, np.nan)
    H = np.where(valid, H, np.nan)
    obs, raw = _stat(A.T, H.T)
    flips = rng.random((swaps, A.shape[0])) < 0.5
    null = np.empty((swaps, A.shape[1]))
    for j in range(A.shape[1]):
        a, h = A[:, j], H[:, j]
        Ab = np.where(flips, h, a)
        Hb = np.where(flips, a, h)
        null[:, j] = _stat(Ab, Hb)[0]
    absn = np.abs(null)
    with np.errstate(invalid='ignore'):
        mx = np.nanmax(np.where(np.isfinite(absn), absn, -np.inf), axis=1)
    p_perm = (1 + (absn >= np.abs(obs)).sum(0)) / (swaps + 1)
    p_wy = (1 + (mx[:, None] >= np.abs(obs)[None, :]).sum(0)) / (swaps + 1)
    bad = ~np.isfinite(obs)
    p_perm[bad] = np.nan
    p_wy[bad] = np.nan
    return {'stat': obs, 'raw_diff': raw, 'p_perm': p_perm, 'p_wy': p_wy,
            'n': valid.sum(0)}


def seed(contrast, variant='ph', scope='all', *more):
    return np.random.default_rng([c.SEED, 100 + contrast, VAR_ID[variant], SCOPE_ID[scope],
                                  *more])


# ------------------------------------------------------------------ C1 / C2 / C5

def ai_human_arrays(D, cols, kind, match, pred, keep_ai=None, keep_h=None):
    X = D.set_index('report_id')
    ai = [r for r in X.index if X.loc[r, 'kind'] == 'ai' and (keep_ai is None or keep_ai(X.loc[r]))]
    A, H, ids = [], [], []
    for r in sorted(ai):
        hs = [match.get(r)] if kind in ('C1', 'C5') else pred.get(r, [])   # C5 fixed 2026-12-14: it ran on pred
        hs = [x for x in hs if x and x in X.index and (keep_h is None or keep_h(X.loc[x]))]
        if not hs:
            continue
        A.append(X.loc[r, cols].to_numpy(float))
        H.append(np.nanmean(np.vstack([X.loc[x, cols].to_numpy(float) for x in hs]), axis=0)
                 if len(hs) > 1 else X.loc[hs[0], cols].to_numpy(float))
        ids.append(r)
    return np.array(A), np.array(H), ids


SCOPE_FILTER = {
    'no_pdf': (lambda r: not bool(r.pdf_route), lambda r: not bool(r.pdf_route)),
    'no_math_repair': (lambda r: not bool(r.math_repair), lambda r: not bool(r.math_repair)),
    'no_edit_check': (lambda r: r.human_involvement_coded not in ('edit', 'check'), None),
}


def paired_rows(D, cols, contrast, variant, scope, match, pred, names=None):
    ka, kh = SCOPE_FILTER.get(scope, (None, None))
    A, H, ids = ai_human_arrays(D, cols, contrast, match, pred, ka, kh)
    if not len(ids):
        return []
    cno = {'C1': 1, 'C2': 2, 'C5': 5}[contrast]
    res = paired_test(A, H, seed(cno, variant, scope), swaps=SWAPS)
    names = names or cols
    return [{'contrast': contrast, 'variant': variant, 'scope': scope, 'descriptor': names[j],
             'n': int(res['n'][j]), 'n_ai': len(ids), 'stat': res['stat'][j],
             'raw_diff': res['raw_diff'][j], 'p_perm': res['p_perm'][j], 'p_wy': res['p_wy'][j]}
            for j in range(len(cols))]


def c5_table(Dall):
    """Per report: spoken - ph for level_M and burst_share (observed)."""
    X = Dall[(Dall.genre == 'paper') & ~Dall.doc_id.str.contains('@')]
    ph = X[X.variant == 'ph'].set_index('report_id')
    sp = X[X.variant == 'spoken'].set_index('report_id')
    common = ph.index.intersection(sp.index)
    out = ph.loc[common].copy()
    out['dM_spoken_ph'] = sp.loc[common, 'level_M'] - ph.loc[common, 'level_M']
    out['dburst_spoken_ph'] = sp.loc[common, 'burst_share'] - ph.loc[common, 'burst_share']
    return out.reset_index()


# ------------------------------------------------------------------ C3

def smd(X, Y):
    with np.errstate(all='ignore'):
        sd = np.sqrt((np.nanvar(X, 0, ddof=1) + np.nanvar(Y, 0, ddof=1)) / 2)
        return (np.nanmean(X, 0) - np.nanmean(Y, 0)) / sd


def matched_subsample(oai, other, rng):
    """One OpenAI paper per other-lab paper: same (disc, band), else band, else disc, else any;
    without replacement."""
    taken, pick = set(), []
    for r in other.itertuples():
        for cond in ((oai.disc == r.disc) & (oai.band == r.band), oai.band == r.band,
                     oai.disc == r.disc, np.ones(len(oai), bool)):
            cand = [x for x in oai.report_id[np.asarray(cond)] if x not in taken]
            if cand:
                x = cand[int(rng.integers(len(cand)))]
                taken.add(x)
                pick.append(x)
                break
    return pick


def c3_lab(D, lab, match, cols, subsamples=SUBSAMPLES):
    X = D.set_index('report_id')
    oai = D[D.lab == 'openai'].sort_values('report_id').reset_index(drop=True)
    other = D[D.lab == lab].sort_values('report_id').reset_index(drop=True)
    if not len(other):
        return [], {}

    def run(oth, tag):
        st, fl = [], []
        for b in range(subsamples):
            rng = np.random.default_rng([c.SEED, 103, LAB_ID[lab], b])
            pick = matched_subsample(oai, oth, rng)
            st.append(smd(X.loc[pick, cols].to_numpy(float), oth[cols].to_numpy(float)))
            hp = [match[x] for x in pick if match.get(x) in X.index]
            ho = [match[x] for x in oth.report_id if match.get(x) in X.index]
            fl.append(smd(X.loc[hp, cols].to_numpy(float), X.loc[ho, cols].to_numpy(float))
                      if len(hp) > 1 and len(ho) > 1 else np.full(len(cols), np.nan))
        return np.array(st), np.array(fl)

    st, fl = run(other, 'all')
    med = np.nanmedian(st, 0)
    sign = np.sign(med)
    same = np.nanmean(np.sign(st) == sign, 0)
    floor_ok = np.nanmean(np.abs(fl) < 0.5 * np.abs(st), 0)
    loo = np.ones(len(cols), bool)
    for i in range(len(other)):
        s_i, _ = run(other.drop(index=i).reset_index(drop=True), f'loo{i}')
        loo &= np.sign(np.nanmedian(s_i, 0)) == sign
    rows = [{'contrast': 'C3', 'variant': 'ph', 'scope': 'all', 'descriptor': cols[j],
             'lab': lab, 'n': len(other), 'stat': med[j], 'share_same_sign': same[j],
             'floor_median': float(np.nanmedian(fl[:, j])), 'floor_half_share': floor_ok[j],
             'loo_same_sign': bool(loo[j])} for j in range(len(cols))]
    return rows, {'stat': st, 'floor': fl}


# ------------------------------------------------------------------ C4

def c4_rows(S, D, cols):
    rows = []
    P = S[(S.variant == 'ph') & ~S['empty'].astype(bool) & ~S.doc_id.str.contains('@')]
    case = P[P.report_id == 'oai-0612']
    if len(case):
        disc = D.set_index('report_id').disc.get('oai-0612', '')
        peers = D[(D.lab == 'openai') & (D.disc == disc) & (D.report_id != 'oai-0612')]
        for k in cols:
            ref = peers[k].to_numpy(float)
            ref = ref[np.isfinite(ref)]
            v = float(np.nanmean(case[k]))
            rows.append({'contrast': 'C4', 'variant': 'ph', 'scope': 'oai-0612', 'descriptor': k,
                         'n': len(ref), 'stat': (v - ref.mean()) / ref.std(ddof=1)
                         if len(ref) > 1 else np.nan,
                         'percentile': float((ref < v).mean()) if len(ref) else np.nan,
                         'value': v})
    a, b = P[P.report_id == 'oai-0738'], P[P.report_id == 'ant-002']
    if len(a) and len(b):
        for k in [f'{m}_z' for m in rr.COMPONENT]:
            for x, y, name in ((a, b, 'oai-0738|ant-002'), (b, a, 'ant-002|oai-0738')):
                ref = y[k].to_numpy(float)
                ref = ref[np.isfinite(ref)]
                v = float(np.nanmean(x[k]))
                rows.append({'contrast': 'C4', 'variant': 'ph', 'scope': name, 'descriptor': k,
                             'n': len(ref), 'value': v,
                             'stat': (v - ref.mean()) / ref.std(ddof=1) if len(ref) > 1 else np.nan})
    return rows


# ------------------------------------------------------------------ floors

def topic_floor(D, cols):
    Hm = D[D.kind != 'ai']
    rows = []
    groups = {d: g for d, g in Hm.groupby('disc') if d and len(g) >= MIN_DISC}
    for k in cols:
        x = Hm[k].to_numpy(float)
        disc = Hm.disc.to_numpy()
        ok = np.isfinite(x) & (disc != '')
        x, disc = x[ok], disc[ok]
        dist = np.abs(x[:, None] - x[None, :])
        same = disc[:, None] == disc[None, :]
        iu = np.triu_indices(len(x), 1)
        ds, sm = dist[iu], same[iu]
        ratio = ds[~sm].mean() / ds[sm].mean() if sm.any() and (~sm).any() else np.nan
        diffs = []
        for (d1, g1), (d2, g2) in itertools.combinations(sorted(groups.items()), 2):
            diffs.append(abs(smd(g1[[k]].to_numpy(float), g2[[k]].to_numpy(float))[0]))
        rows.append({'contrast': 'floor_topic', 'variant': 'ph', 'scope': 'all', 'descriptor': k,
                     'n': len(x), 'stat': float(np.nanmedian(diffs)) if diffs else np.nan,
                     't0_ratio': ratio, 'n_disc': len(groups)})
    return rows


def family_floor(D, cols):
    O = D[(D.lab == 'openai') & (D.family != '')]
    fam = O.groupby('family').filter(lambda g: len(g) >= 2)
    rows = []
    for k in cols:
        within = fam.groupby('family')[k].var(ddof=1)
        n = fam.groupby('family')[k].count() - 1
        pooled = np.sqrt((within * n).sum() / n.sum()) if n.sum() > 0 else np.nan
        rows.append({'contrast': 'floor_family', 'variant': 'ph', 'scope': 'all',
                     'descriptor': k, 'n': int(fam.family.nunique()),
                     'stat': pooled / D[D.lab == 'openai'][k].std(ddof=1)})
    return rows


# ------------------------------------------------------------------ section 5

def criteria(T):
    def get(contrast, variant, scope, k, col='stat'):
        x = T[(T.contrast == contrast) & (T.variant == variant) & (T.scope == scope) &
              (T.descriptor == k)]
        return float(x[col].iloc[0]) if len(x) else np.nan
    rows = []
    for k in DESC:
        s1 = get('C1', 'ph', 'all', k)
        sg = np.sign(s1)
        c1 = get('C1', 'ph', 'all', k, 'p_wy') < 0.05
        s2 = get('C2', 'ph', 'all', k)
        c2 = np.sign(s2) == sg and abs(s2) >= 0.3
        c3 = np.sign(get('C1', 'prose', 'all', k)) == sg
        npdf = get('C1', 'ph', 'no_pdf', k)
        c4 = np.sign(npdf) == sg and get('C1', 'ph', 'no_pdf', k, 'p_wy') < 0.05
        if k == 'level_S' and abs(get('C1', 'ph', 'all', k, 'raw_diff')) < PDF_S_FLOOR:
            c4 = c4 and abs(get('C1', 'ph', 'no_pdf', k, 'raw_diff')) >= PDF_S_FLOOR
        c5 = np.sign(get('C1', 'ph', 'resid', k)) == sg
        fl = get('floor_topic', 'ph', 'all', k)
        c6 = np.isfinite(fl) and abs(s1) > fl
        rows.append({'contrast': 'criteria_ai_human', 'variant': 'ph', 'scope': 'all',
                     'descriptor': k, 'stat': s1, 'crit1_c1_pwy': bool(c1),
                     'crit2_c2_sign': bool(c2), 'crit3_prose_sign': bool(c3),
                     'crit4_no_pdf': bool(c4), 'crit5_resid_sign': bool(c5),
                     'crit6_topic_floor': bool(c6),
                     'claim': bool(c1 and c2 and c3 and c4 and c5 and c6),
                     'c1_c2_both': bool(c1 and c2)})
    for lab in LAB_ID:
        for k in DESC:
            x = T[(T.contrast == 'C3') & (T.lab == lab) & (T.descriptor == k)]
            if not len(x):
                continue
            r = x.iloc[0]
            l1, l2, l3 = r.share_same_sign >= 0.95, r.floor_half_share >= 0.95, r.loo_same_sign
            rows.append({'contrast': 'criteria_lab', 'variant': 'ph', 'scope': 'all',
                         'descriptor': k, 'lab': lab, 'stat': r.stat,
                         'crit1_same_sign_95': bool(l1), 'crit2_floor_half_95': bool(l2),
                         'crit3_loo': bool(l3), 'claim': bool(l1 and l2 and l3)})
    return rows


# ------------------------------------------------------------------ main

def scope_docs(scope, D, S, cat):
    if scope == 'resid':
        cols = [k for k in DESC if k in S]
        Dr = doc_means(residualise(S, cols), cols)
        return prepare(Dr, S, cat), DESC
    if scope == 'k75':
        cols = [LEVEL_K75.get(k, k) for k in DESC]
        return prepare(D, S, cat), cols
    return prepare(D, S, cat), DESC


def contrasts(D, S, swaps=SWAPS, subsamples=SUBSAMPLES):
    global SWAPS
    SWAPS = swaps
    cat = catalogs()
    match, pred = pair_table(cat[1])
    rows = []
    for variant in ('ph', 'prose'):
        scopes = SCOPES if variant == 'ph' else ('all',)
        for scope in scopes:
            Dv, cols = scope_docs(scope, D[D.variant == variant], S[S.variant == variant], cat)
            for cn in ('C1', 'C2'):
                rows += paired_rows(Dv, cols, cn, variant, scope, match, pred, names=DESC)
    Dph = prepare(D[D.variant == 'ph'], S, cat)
    C5 = c5_table(D)
    C5 = prepare(C5.assign(variant='ph'), S, cat)
    for scope in ('all', 'no_pdf', 'no_math_repair', 'no_edit_check'):
        rows += paired_rows(C5, ['dM_spoken_ph', 'dburst_spoken_ph'], 'C5', 'ph', scope,
                            match, pred)
    for lab in LAB_ID:
        rows += c3_lab(Dph, lab, match, DESC, subsamples)[0]
    rows += c4_rows(S, Dph, DESC)
    rows += topic_floor(Dph, DESC)
    rows += family_floor(Dph, DESC)
    reach = {'contrast': 'reach_C2', 'variant': 'ph', 'scope': 'all', 'descriptor': '',
             'n': len(ai_human_arrays(Dph, DESC, 'C2', match, pred)[2]),
             'n_ai': int((Dph.kind == 'ai').sum())}
    T = pd.DataFrame(rows + [reach])
    return pd.concat([T, pd.DataFrame(criteria(T))], ignore_index=True)


def main():
    D = pd.read_csv(c.RES / 'prf_documents.csv', keep_default_na=False, na_values=[''])
    S = pd.read_csv(c.RES / 'prf_segments.csv', keep_default_na=False, na_values=[''])
    for X in (D, S):
        for b in ('math_repair', 'pdf_route', 'short', 'empty'):
            if b in X:
                X[b] = X[b].astype(str) == 'True'
        for s in ('family', 'discipline'):
            if s in X:
                X[s] = X[s].fillna('').astype(str)
    T = contrasts(D, S)
    T.to_csv(OUT, index=False)
    print(f'{OUT.name}: {len(T)} rows')


if __name__ == '__main__':
    main()
