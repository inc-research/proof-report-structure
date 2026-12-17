#!/usr/bin/env python3
"""WB W4 -- screening on half A (trials/wb_prestated.md sections 2.4-2.5, 3, 5.3, 6; Amendment 1).

What this does: builds the split and the human reference field, scores every half-A pair (C1 and
  C2) in ph and prose with leave-own-pair-out, and applies the standards S1-S7 to the 10 screened
  scores, reporting B0 and K4 alongside. It names at most one winner per half ((H, S) and M).
Why: the pre-stated selection of the headline measure. Half B is not read here: its documents
  are never loaded (W5 confirms on them once, later).

    ../.venv/bin/python wb_screen.py [--check-pairs 3]

Inputs: prf_documents.csv, prove/catalog*.csv, trials/cache/wb_windows/*.npz (ph, prose),
  results/wb_fixture_power.csv (S2(b) eligibility).
Outputs (trials/results/): wb_split.csv, wb_field.csv, wb_scores.csv (one row per pair, document
  and variant), wb_halves.csv (S7(a) half scores), wb_screen.csv (the standards per score), and
  trials/wb_screen.md (the screening card).
Memory: one variant's half-A documents at a time (about 400 documents, < 150 MB of windows).
READ-ONLY with respect to takeX/, the corpus and the PRF tables.
"""

import argparse
import resource
import time

import numpy as np
import pandas as pd
from scipy import stats

import prf_contrasts as pc
import wb_core as wb
import wb_fixtures as wf

ROOT = wb.gc.ROOT
RES = ROOT / 'trials' / 'results'
CACHE = ROOT / 'trials' / 'cache' / 'wb_windows'
VARIANTS = ('ph', 'prose')
CID = {'C1': 11, 'C2': 12}          # Amendment 1.3 (half B: 21, 22)
BOOT = 2000
HALVINGS = 200
SESOI = 0.3
RSS_CAP_MB = 1200
B0 = ['b0_zH', 'b0_zS', 'b0_zM', 'b0_dHS']
K4 = ['k4_pH', 'k4_pS', 'k4_pM']
FAMS = {'B0': B0, 'K4': K4, 'screened': wb.SCREENED}
COMPARATOR = {'HS': ['b0_zH', 'b0_zS', 'b0_dHS'], 'M': ['b0_zM'], 'all': B0}
F4_COL = 'F4 spread: AI window SD x0.8 (all axes)'


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


# ------------------------------------------------------------------ split, pairs, field

def tables():
    D = pd.read_csv(RES / 'prf_documents.csv', keep_default_na=False, na_values=[''],
                    low_memory=False)
    for b in ('math_repair', 'pdf_route', 'short'):
        D[b] = D[b].astype(str) == 'True'
    for s in ('family', 'discipline'):
        D[s] = D[s].fillna('').astype(str)
    cat = pc.catalogs()
    P = {v: pc.prepare(D[D.variant == v], cat=cat).set_index('report_id') for v in
         ('ph', 'prose', 'spoken')}
    return P, cat


def make_split(P, cat):
    c1, disc = wf.real_c1_disciplines()
    half = wb.split(c1, disc)                                        # as F6 tested
    ai_all = sorted(P['ph'].index[P['ph'].kind == 'ai'])
    extra = [a for a in ai_all if a not in half]
    assert extra == ['oai-0151'], extra
    half['oai-0151'] = 'A' if np.random.default_rng([wb.SEED, 151]).random() < 0.5 else 'B'
    match, pred = pc.pair_table(cat[1])
    hum = set(P['ph'].index[P['ph'].kind != 'ai'])
    rows = []
    for a in ai_all:
        m = match.get(a) if match.get(a) in hum else ''
        ps = [x for x in pred.get(a, []) if x in hum]
        rows.append({'ai': a, 'discipline': P['ph'].loc[a, 'disc'], 'half': half[a],
                     'match': m, 'preds': '|'.join(ps), 'c1': bool(m), 'c2': bool(ps)})
    S = pd.DataFrame(rows)
    links = {}
    for r in S.itertuples():
        for h in filter(None, [r.match, *r.preds.split('|')]):
            links.setdefault(h, set()).add(r.ai)
    field = wb.field_members(links, half)
    F = pd.DataFrame([{'human': h, 'kind': P['ph'].loc[h, 'kind'],
                       'discipline': P['ph'].loc[h, 'disc'],
                       'linked_ai': '|'.join(sorted(ais)),
                       'halves': ''.join(sorted({half[a] for a in ais})),
                       'in_field': h in set(field)} for h, ais in sorted(links.items())])
    return S, F, field


# ------------------------------------------------------------------ documents and scoring

def load_doc(rid, variant):
    z = np.load(CACHE / f'{rid}-{variant}.npz')
    return {'id': rid, 'X': z['X'], 'seg': z['seg'], 'stride': z['stride'],
            'pos_counts': z['pos_counts']}


def halves(doc):
    n = len(doc['X'])
    cut = n // 2
    out = []
    for lo, hi in ((0, cut), (cut, n)):
        st = doc['stride']
        keep = (st >= lo) & (st < hi)
        out.append({'id': doc['id'], 'X': doc['X'][lo:hi], 'seg': doc['seg'][lo:hi],
                    'stride': st[keep] - lo, 'pos_counts': doc['pos_counts'][keep]})
    return out


def score_variant(variant, pairs, field, with_halves):
    """Per (pair, document) scores against the pair's leave-own-pair-out Ref."""
    need = sorted({p['ai'] for p in pairs} | {p['match'] for p in pairs if p['match']} |
                  {x for p in pairs for x in p['preds']} | set(field))
    docs = {r: load_doc(r, variant) for r in need}
    rows, hrows = [], []
    t0 = time.time()
    for i, p in enumerate(pairs):
        drop = {p['match'], *p['preds']}
        key = tuple(f for f in field if f not in drop)
        ref = wb.Ref([docs[f] for f in key])          # one per pair; leave-out keys differ
        cache = {}
        for role, rid in [('ai', p['ai'])] + ([('match', p['match'])] if p['match'] else []) + \
                [('pred', x) for x in p['preds']]:
            if rid not in cache:
                cache[rid] = wb.score(docs[rid], ref)
            rows.append({'variant': variant, 'pair': p['ai'], 'role': role, 'doc': rid,
                         'n_field': len(key), **cache[rid]})
            if with_halves and role in ('ai', 'match'):
                for h, d in enumerate(halves(docs[rid])):
                    hrows.append({'pair': p['ai'], 'role': role, 'doc': rid, 'half': h + 1,
                                  **wb.score(d, ref)})
        if (i + 1) % 10 == 0:
            print(f'  {variant}: {i + 1}/{len(pairs)} pairs ({time.time() - t0:.0f}s, '
                  f'peak {peak_mb():.0f} MB)', flush=True)
    return pd.DataFrame(rows), pd.DataFrame(hrows), docs


def arrays(T, contrast, keep=None):
    """(A, Hm, pair ids) over the 17 scores, as wb_core.pair_scores assembles them."""
    A, H, ids = [], [], []
    roles = ('match',) if contrast == 'C1' else ('pred',)
    for pair, g in T.groupby('pair', sort=True):
        a = g[g.role == 'ai']
        h = g[g.role.isin(roles)]
        if keep is not None:
            a = a[a.doc.map(keep)]
            h = h[h.doc.map(keep)]
        if not len(a) or not len(h):
            continue
        A.append(a[wb.SCORES].to_numpy(float)[0])
        H.append(np.nanmean(h[wb.SCORES].to_numpy(float), axis=0))
        ids.append(pair)
    return np.array(A), np.array(H), ids


def family_tests(A, H, contrast, variant, scope, *more):
    """Two-sided paired tests, max-T within each family (Amendment 1.4)."""
    out = {}
    for f, (name, cols) in enumerate(FAMS.items()):
        ix = [wb.SCORES.index(k) for k in cols]
        r = wb.paired(A[:, ix], H[:, ix], pc.seed(CID[contrast], variant, scope, *more, f))
        for j, k in enumerate(cols):
            out[k] = {x: r[x][j] for x in ('stat', 'p_perm', 'p_wy', 'n')}
    return out


# ------------------------------------------------------------------ the standards

def stat_d(A, H):
    return pc._stat(A.T, H.T)[0]


def boot_ci(A, H):
    rng = np.random.default_rng([wb.SEED, 41])
    n = len(A)
    B = np.empty((BOOT, A.shape[1]))
    for b in range(BOOT):
        ix = rng.integers(0, n, n)
        B[b] = stat_d(A[ix], H[ix])
    return np.nanpercentile(B, 2.5, axis=0), np.nanpercentile(B, 97.5, axis=0)


def halvings(A, H, d_full):
    rng = np.random.default_rng([wb.SEED, 42])
    n = len(A)
    scr = [wb.SCORES.index(k) for k in wb.SCREENED]
    agree = np.zeros(A.shape[1])
    rhos = []
    for _ in range(HALVINGS):
        perm = rng.permutation(n)
        a, b = perm[:n // 2], perm[n // 2:]
        da, db = stat_d(A[a], H[a]), stat_d(A[b], H[b])
        agree += (np.sign(da) == np.sign(d_full)) & (np.sign(db) == np.sign(d_full))
        rhos.append(stats.spearmanr(np.abs(da[scr]), np.abs(db[scr])).statistic)
    return agree / HALVINGS, float(np.nanmedian(rhos))


def residualise_docs(T, P, variant):
    """S3 resid (Amendment 1.6): document scores on math density and punctuation."""
    X = T.copy()
    meta = P[variant]
    X['variant'] = variant
    X['genre'] = 'paper'
    X['empty'] = False
    X['math_per_1k_words'] = X.doc.map(meta.math_per_1k_words).astype(float)
    X['punct_fraction'] = X.doc.map(meta.punct_fraction).astype(float)
    return pc.residualise(X.reset_index(drop=True), wb.SCORES)


def length_resid(T, P, variant):
    """S7(b) (Amendments 1.8 and 2): adjust each score for log n_tokens with a slope fitted within
    each group (AI, human), centred on the pooled mean log length, so the group difference net
    of length is kept (plain within-group residuals would remove it by construction)."""
    X = T.copy().reset_index(drop=True)
    L = np.log(X.doc.map(P[variant].n_tokens).astype(float).to_numpy())
    Lbar = np.nanmean(L)
    for grp in (X.role == 'ai', X.role != 'ai'):
        idx = np.flatnonzero(grp.to_numpy())
        for k in wb.SCORES:
            y = X.loc[idx, k].to_numpy(float)
            ok = np.isfinite(y) & np.isfinite(L[idx])
            if ok.sum() < 3:
                continue
            Z = np.column_stack([np.ones(ok.sum()), L[idx][ok]])
            beta = np.linalg.lstsq(Z, y[ok], rcond=None)[0]
            r = np.full(len(idx), np.nan)
            r[ok] = y[ok] - beta[1] * (L[idx][ok] - Lbar)
            X.loc[idx, k] = r
    return X


def s7a(Hh):
    out = {}
    for k in wb.SCORES:
        w = Hh.pivot_table(index=['pair', 'role'], columns='half', values=k)
        w = w.dropna()
        out[k] = stats.spearmanr(w[1], w[2]).statistic if len(w) > 2 else np.nan
    return out


def topic_floor_field(T, P, field):
    X = T[T.doc.isin(field)].groupby('doc')[wb.SCORES].mean()
    X['kind'] = 'human'
    X['disc'] = X.index.map(P['ph'].disc)
    return {r['descriptor']: r['stat'] for r in pc.topic_floor(X, wb.SCORES)}


def screen(Tph, Tpr, Hh, P, field, peak):
    A, H, ids = arrays(Tph, 'C1')
    d = stat_d(A, H)
    t_c1 = family_tests(A, H, 'C1', 'ph', 'all')
    pos = {k: wb.pos_paired(A[:, j], H[:, j]) for j, k in enumerate(wb.SCORES)}
    lo, hi = boot_ci(A, H)
    agree, rho_battery = halvings(A, H, d)
    A2, H2, ids2 = arrays(Tph, 'C2')
    t_c2 = family_tests(A2, H2, 'C2', 'ph', 'all')
    Ap, Hp, _ = arrays(Tpr, 'C1')
    t_pr = family_tests(Ap, Hp, 'C1', 'prose', 'all')
    nopdf = P['ph'].pdf_route
    An, Hn, idn = arrays(Tph, 'C1', keep=lambda r: not bool(nopdf.get(r, False)))
    t_np = family_tests(An, Hn, 'C1', 'ph', 'no_pdf')
    c1docs = Tph[Tph.role.isin(('ai', 'match'))]
    Ar, Hr, _ = arrays(residualise_docs(c1docs, P, 'ph'), 'C1')
    t_rs = family_tests(Ar, Hr, 'C1', 'ph', 'resid')
    Al, Hl, _ = arrays(length_resid(c1docs, P, 'ph'), 'C1')
    t_len = family_tests(Al, Hl, 'C1', 'ph', 'all', 7)
    floor = topic_floor_field(Tph, P, field)
    rel = s7a(Hh)
    pw = pd.read_csv(RES / 'wb_fixture_power.csv', index_col='score')
    b0max = pw.loc[B0, F4_COL].max()
    eligible = {k for k in wb.SCREENED if pw.loc[k, F4_COL] >= 0.8 and b0max <= 0.2}

    rows = []
    for j, k in enumerate(wb.SCORES):
        sg = np.sign(d[j])
        half = wb.HALF.get(k, 'baseline')
        r = {'score': k, 'family': next(f for f, c in FAMS.items() if k in c), 'half': half,
             'n_c1': int(t_c1[k]['n']), 'd_c1': d[j], 'p_perm_c1': t_c1[k]['p_perm'],
             'p_wy_c1': t_c1[k]['p_wy'], 'pos_c1': pos[k], 'ci_lo': lo[j], 'ci_hi': hi[j],
             'd_c2': t_c2[k]['stat'], 'n_c2': int(t_c2[k]['n']), 'd_prose': t_pr[k]['stat'],
             'd_no_pdf': t_np[k]['stat'], 'p_perm_no_pdf': t_np[k]['p_perm'],
             'd_resid': t_rs[k]['stat'], 'topic_floor': floor.get(k, np.nan),
             'halving_sign_agree': agree[j], 's7a_rho': rel[k], 'd_len_resid': t_len[k]['stat'],
             'p_perm_len_resid': t_len[k]['p_perm']}
        if k in wb.SCREENED:
            comp_cols = COMPARATOR[half]
            cj = [wb.SCORES.index(c) for c in comp_cols]
            best = cj[int(np.nanargmax(np.abs(d[cj])))]
            comp = abs(d[best])
            diff_k = A[:, j] - H[:, j]
            diff_c = A[:, best] - H[:, best]
            ok = np.isfinite(diff_k) & np.isfinite(diff_c)
            rho_c = stats.spearmanr(diff_k[ok], diff_c[ok]).statistic
            r.update({
                'comparator': wb.SCORES[best], 'comparator_abs_d': comp, 'rho_vs_comparator': rho_c,
                'S1': bool(r['p_wy_c1'] < 0.05 and pos[k] >= 0.70),
                'S2a': bool(abs(d[j]) >= comp + SESOI),
                'S2b': bool(k in eligible and abs(rho_c) < 0.8),
                'S3_c2': bool(np.sign(r['d_c2']) == sg and abs(r['d_c2']) >= SESOI),
                'S3_prose': bool(np.sign(r['d_prose']) == sg),
                'S3_no_pdf': bool(np.sign(r['d_no_pdf']) == sg and r['p_perm_no_pdf'] < 0.05),
                'S3_resid': bool(np.sign(r['d_resid']) == sg),
                'S3_floor': bool(np.isfinite(r['topic_floor']) and abs(d[j]) > r['topic_floor']),
                'S4_ci': bool(lo[j] > 0 or hi[j] < 0),
                'S4_halvings': bool(agree[j] >= 0.95),
                'S5': bool(peak <= RSS_CAP_MB),
                'S6': 'pending (user)',
                'S7a': bool(np.isfinite(rel[k]) and rel[k] >= 0.7),
                'S7b': bool(np.sign(r['d_len_resid']) == sg and r['p_perm_len_resid'] < 0.05)})
            r['S2'] = r['S2a'] or r['S2b']
            r['S3'] = all(r[x] for x in ('S3_c2', 'S3_prose', 'S3_no_pdf', 'S3_resid', 'S3_floor'))
            r['S4'] = r['S4_ci'] and r['S4_halvings']
            r['S7'] = r['S7a'] and r['S7b']
            r['pass_S1_S5_S7'] = all(r[x] for x in ('S1', 'S2', 'S3', 'S4', 'S5', 'S7'))
        rows.append(r)
    R = pd.DataFrame(rows)
    winners = {}
    for h in ('HS', 'M'):
        c = R[(R.half.isin((h, 'all'))) & (R.pass_S1_S5_S7 == True)]   # noqa: E712
        winners[h] = c.loc[c.d_c1.abs().idxmax(), 'score'] if len(c) else None
    meta = {'n_c1': len(ids), 'n_c2': len(ids2), 'n_no_pdf': len(idn), 'rho_battery': rho_battery,
            'unstable_order': rho_battery < 0.8, 'eligible_s2b': sorted(eligible),
            'b0max_f4': b0max, 'peak_mb': peak}
    return R, winners, meta


# ------------------------------------------------------------------ report

def card(R, winners, meta, secs):
    f = lambda x: '—' if pd.isna(x) else f'{x:+.2f}'                   # noqa: E731
    yn = lambda x: '✓' if x is True else ('✗' if x is False else str(x))  # noqa: E731
    L = ['# WB W4: screening on half A (wb_prestated.md §6, Amendment 1)', '',
         f'*Run {time.strftime("%Y-%m-%d %H:%M")}, {secs:.0f} s; peak RSS {meta["peak_mb"]:.0f} MB; '
         f'C1 {meta["n_c1"]} pairs, C2 {meta["n_c2"]}, no-PDF {meta["n_no_pdf"]}; '
         f'{wb.SWAPS} swaps. Half B was not read.*', '',
         f'**Winners (S1–S5, S7; S6 pending the user):** (H, S): '
         f'**{winners["HS"] or "none → B0 with K4"}**; M: **{winners["M"] or "none → B0 with K4"}**.',
         '', f'Battery |d| ranking, median Spearman over {HALVINGS} halvings: '
         f'{meta["rho_battery"]:.2f}' + (' → every pass is marked **unstable order**.'
                                         if meta['unstable_order'] else ' (≥ 0.8).'),
         f'S2(b)-eligible from F4: {", ".join(meta["eligible_s2b"]) or "none"} '
         f'(B0 max F4 power {meta["b0max_f4"]:.2f}).', '',
         '## Screened scores', '',
         '| score | half | d C1 | p_wy | PoS | comparator (\\|d\\|) | S1 | S2a | S2b | C2 d | prose d | '
         'no-PDF d | resid d | floor | S3 | CI | halv. | S4 | S7a ρ | S7b d | S7 | pass |',
         '|---|---|---:|---:|---:|---|---|---|---|---:|---:|---:|---:|---:|---|---|---:|---|---:|---:|---|---|']
    for r in R[R.family == 'screened'].itertuples():
        L.append(f'| {r.score} | {r.half} | {f(r.d_c1)} | {r.p_wy_c1:.4f} | {r.pos_c1:.2f} | '
                 f'{r.comparator} ({abs(r.comparator_abs_d):.2f}) | {yn(r.S1)} | {yn(r.S2a)} | '
                 f'{yn(r.S2b)} | {f(r.d_c2)} | {f(r.d_prose)} | {f(r.d_no_pdf)} | {f(r.d_resid)} | '
                 f'{r.topic_floor:.2f} | {yn(r.S3)} | [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}] | '
                 f'{r.halving_sign_agree:.2f} | {yn(r.S4)} | {r.s7a_rho:.2f} | {f(r.d_len_resid)} | '
                 f'{yn(r.S7)} | **{yn(r.pass_S1_S5_S7)}** |')
    L += ['', '## Prespecified baseline (B0) and companion (K4), reported', '',
          '| score | d C1 | p_wy (own family) | PoS | 95% CI | C2 d | prose d | no-PDF d | resid d | '
          'floor | S7a ρ |', '|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|']
    for r in R[R.family != 'screened'].itertuples():
        L.append(f'| {r.score} | {f(r.d_c1)} | {r.p_wy_c1:.4f} | {r.pos_c1:.2f} | '
                 f'[{r.ci_lo:+.2f}, {r.ci_hi:+.2f}] | {f(r.d_c2)} | {f(r.d_prose)} | '
                 f'{f(r.d_no_pdf)} | {f(r.d_resid)} | {r.topic_floor:.2f} | {r.s7a_rho:.2f} |')
    L += ['', 'd = PRF\'s median paired difference / pooled SD (AI − human). S2a: |d| ≥ comparator + 0.3. '
          'S3 = C2 same sign and |d| ≥ 0.3, prose sign, no-PDF sign with p_perm < 0.05, resid sign, '
          '|d| > topic floor. S4 = CI excludes 0 and halving sign agreement ≥ 0.95. S7 = S7a ρ ≥ 0.7 '
          'and S7b sign with p_perm < 0.05. S5 = peak RSS ≤ 1.2 GB.', '']
    return '\n'.join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--check-pairs', type=int, default=3,
                    help='pairs re-scored through wb_core.pair_scores as a consistency check')
    a = ap.parse_args(argv)
    t0 = time.time()
    P, cat = tables()
    S, F, field = make_split(P, cat)
    S.to_csv(RES / 'wb_split.csv', index=False)
    F.to_csv(RES / 'wb_field.csv', index=False)
    A_ = S[S.half == 'A']
    print(f'split: A {len(A_)} / B {(S.half == "B").sum()} AI papers; field {len(field)} papers',
          flush=True)
    pairs = [{'ai': r.ai, 'match': r.match or None, 'preds': [x for x in r.preds.split('|') if x]}
             for r in A_.itertuples()]
    out = {}
    for v in VARIANTS:
        T, Hh, docs = score_variant(v, pairs, field, with_halves=(v == 'ph'))
        if v == 'ph' and a.check_pairs:
            chk = [p for p in pairs if p['match']][:a.check_pairs]
            A1, H1, ids1, _ = wb.pair_scores(chk, docs, field)
            A2, H2, ids2 = arrays(T[T.pair.isin(ids1)], 'C1')
            assert ids1 == ids2 and np.array_equal(A1, A2, equal_nan=True) and \
                np.array_equal(H1, H2, equal_nan=True), 'scores differ from wb_core.pair_scores'
            print(f'  consistency with wb_core.pair_scores on {len(ids1)} pairs: identical',
                  flush=True)
        out[v] = (T, Hh)
        del docs
    T = pd.concat([out[v][0] for v in VARIANTS], ignore_index=True)
    T.to_csv(RES / 'wb_scores.csv', index=False)
    out['ph'][1].to_csv(RES / 'wb_halves.csv', index=False)
    R, winners, meta = screen(out['ph'][0], out['prose'][0], out['ph'][1], P, field, peak_mb())
    R.to_csv(RES / 'wb_screen.csv', index=False)
    txt = card(R, winners, meta, time.time() - t0)
    (ROOT / 'trials' / 'wb_screen.md').write_text(txt)
    print(txt)


if __name__ == '__main__':
    main()
