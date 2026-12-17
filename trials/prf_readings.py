#!/usr/bin/env python3
"""PRF N3.2 -- per-segment readings (pre-statement section 3) and the resumable runner.

What this builds: for every passage cut by prf_segment, the measurements the framework reads.
  These cover how the passage packages its ideas (level layer), where it returns to them against
  shuffled copies of itself (component layer), how dense and how repetitive its mathematics is
  (math layer), and how each report cites the literature (provenance, per document).
Why: these are the readings fixed before any data were seen (sections 3.1-3.4). The contrasts in
  prf_contrasts.py only ever see these tables.

    python trials/prf_readings.py run [--draws 200] [--jobs 1] [--only DOC_ID ...]
    python trials/prf_readings.py collect      # parts -> prf_segments / prf_documents

Readings per segment and variant (DESCRIPTORS = the 17 of the C1 max-T family, amendment A1):
  level     seam_series.token_series r = 40: pos channel (H, S, M levels and steps, punct_fraction,
            events_per_window) and lemma channel (level_H_lemma). Robustness: the same on k = 75
            symbol windows (suffix _k75).
  component sx1_nulls.rank / reading_vector on the segment slice: occupancy_mean, burst_share,
            lemma_gap_cv, r2_mean, r2_sd; observed, and z against 200 P1 + 200 P0 draws seeded
            default_rng([20261126, family, doc_index, segment, draw]) (family P0 = 0, P1 = 1).
            spoken: observed only (section 9.3).
  math      objects whose span in this variant starts inside the segment: math_H, math_S,
            math_M (prf_math.math_view, compute_series(symbols=MATH_SYMBOLS), r = 20) and the
            covariates math_per_1k_words, display_share, math_tokens_per_object.
Provenance (per report and route; prf_provenance below): references, citations, pre-2022 share,
  no_bibliography, human_involvement.

Memory: one document's cached arrays at a time; a worker returns one document's rows and is
  replaced (maxtasksperchild=1). Storage: one CSV part per document; no series or draws are kept.
READ-ONLY with respect to takeX/ and the corpus.
"""

import argparse
import hashlib
import json
import os
import pathlib
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import prf_common as c
import prf_math as pm
import prf_provenance as pv
import prf_segment as sg
import chaos_series as cs
import seam_series as ss
import sx1_nulls as sn

R = 40
R_MATH = 20
K_SYM = 75
DRAWS = 200
FAMILY_ID = {'P0': 0, 'P1': 1}
LEVEL = ['level_H', 'level_S', 'level_M', 'step_H', 'step_S', 'step_M', 'level_H_lemma',
         'punct_fraction', 'events_per_window']
COMPONENT = ['occupancy_mean', 'burst_share', 'lemma_gap_cv', 'r2_mean', 'r2_sd']
MATH_CH = ['math_H', 'math_S', 'math_M']
MATH_COV = ['math_per_1k_words', 'display_share', 'math_tokens_per_object']
DESCRIPTORS = LEVEL + [f'{m}_z' for m in COMPONENT] + MATH_CH          # 17 (amendment A1)
NULL_VARIANTS = ('ph', 'prose')
PARTS = c.RES / 'prf_parts'
VERSION = 'prf_readings-1'
assert len(DESCRIPTORS) == 17


# ------------------------------------------------------------------ segment views

def doc_arrays(row):
    with np.load(c.CACHE / f'{row.doc_id}.npz', allow_pickle=True) as z:
        if str(z['signature']) != c._signature(row):
            raise AssertionError(f'{row.doc_id}: tag cache is stale')
        return {k: z[k] for k in ('surface', 'token_pos', 'lemma', 'token_char',
                                  'sentence_of_token', 'event_positions', 'event_lemmas')}


def segment_view(g, lo, hi, name):
    """Tokens [lo, hi) of a cached document as a self-contained DocView."""
    ev = g['event_positions']
    m = (ev >= lo) & (ev < hi)
    return cs.DocView(name=name, task='segment', generator='',
                      tokens=list(zip([str(s) for s in g['surface'][lo:hi]],
                                      [str(p) for p in g['token_pos'][lo:hi]])),
                      event_positions=[int(p) - lo for p in ev[m]],
                      event_lemmas=[str(l) for l in g['event_lemmas'][m]],
                      sentence_of_token=np.asarray(g['sentence_of_token'][lo:hi], dtype=np.int64))


def as_slice(v):
    return c.Slice(v.name, [p for _, p in v.tokens], list(v.event_positions),
                   list(v.event_lemmas), np.asarray(v.sentence_of_token))


# ------------------------------------------------------------------ the three layers

def level_layer(v):
    out = {}
    _, X, n_sym, n_ev, punct, _ = ss.token_series(v, 'pos', R, True)
    s = c.summary(X, n_sym, n_ev, punct)
    out.update({k: s[k] for k in ('level_H', 'level_S', 'level_M', 'step_H', 'step_S', 'step_M',
                                  'punct_fraction', 'events_per_window', 'n_windows')})
    _, X, n_sym, n_ev, punct, _ = ss.token_series(v, 'lemma', R, False)
    out['level_H_lemma'] = c.summary(X, n_sym, n_ev, punct)['level_H']
    _, X, n_sym, n_ev, punct, _ = ss.symbol_series(v, 'pos', R, True, K_SYM)
    s = c.summary(X, n_sym, n_ev, punct)
    for k in ('level_H', 'level_S', 'level_M', 'step_H', 'step_S', 'step_M'):
        out[f'{k}_k75'] = s[k]
    return out


def component_layer(sl, doc_index, segment, draws, seed=c.SEED, families=('P0', 'P1')):
    """Observed component readings and their z against P0 / P1 (sx1_nulls.run_unit's arithmetic,
    on the PRF seed stream). draws = 0: observed only."""
    rk = sn.rank(sl)
    scored = [l for l, *_ in rk]
    named = scored[:sn.TOP]
    out = {'n_events': len(sl.event_positions), 'n_scored': len(scored)}
    if len(scored) < 2:
        for m in COMPONENT:
            out[m] = np.nan
            out[f'{m}_z'] = out[f'{m}_P0_z'] = np.nan
        return out
    obs = sn.reading_vector(sl.event_positions, sl.event_lemmas, sl.T, scored, named)[0]
    keys = [('cloud', m) for m in COMPONENT]
    for m in COMPONENT:
        out[m] = obs[('cloud', m)]
    if not draws:
        for m in COMPONENT:
            out[f'{m}_z'] = out[f'{m}_P0_z'] = np.nan
        return out
    for family in families:
        fid = FAMILY_ID[family]
        null = np.full((draws, len(keys)), np.nan)
        for d in range(draws):
            rng = np.random.default_rng([seed, fid, doc_index, segment, d])
            s = cs.surrogate_p0(sl, rng) if family == 'P0' else cs.surrogate_p1(sl, rng)
            v = sn.reading_vector(s.event_positions, s.event_lemmas, sl.T, scored, named)[0]
            null[d] = [v[k] for k in keys]
        for i, m in enumerate(COMPONENT):
            o, x = obs[keys[i]], null[:, i]
            x = x[np.isfinite(x)]
            mu = float(x.mean()) if len(x) else np.nan
            sd = float(x.std(ddof=1)) if len(x) > 1 else np.nan
            ok = np.isfinite(o) and len(x) > 1 and sd > 1e-12
            z = (o - mu) / sd if ok else np.nan
            out[f'{m}_z' if family == 'P1' else f'{m}_P0_z'] = z
            out[f'{m}_{family}_distinct'] = len(np.unique(np.round(x, 12)))
    return out


def math_objects(row):
    name = f'{row.report_id}.{row.route}.jsonl' if '@' in row.doc_id else f'{row.report_id}.jsonl'
    path = c.CORPUS / 'math' / name
    return [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines()]


def math_layer(objs, variant, char_lo, char_hi, n_words, name):
    inside = [o for o in objs if o['spans'].get(variant) and
              char_lo <= o['spans'][variant][0] < char_hi]
    out = {'math_objects': len(inside),
           'math_per_1k_words': 1000 * len(inside) / max(1, n_words),
           'display_share': (sum(o['mode'] == 'display' for o in inside) / len(inside)
                             if inside else np.nan),
           'math_tokens_per_object': (float(np.mean([len(o['tokens']) for o in inside]))
                                      if inside else np.nan)}
    if inside:
        mv = pm.math_view(name, inside)
        dv = cs.DocView(name=name, task='math', generator='', tokens=mv['tokens'],
                        event_positions=mv['event_positions'], event_lemmas=mv['event_lemmas'],
                        sentence_of_token=mv['sentence_of_token'])
        s = cs.compute_series(dv, 'pos', R_MATH, symbols=pm.MATH_SYMBOLS)
        X = s['X']
        out['math_tokens'] = dv.T
        out['math_windows'] = len(X)
        for j, k in enumerate(MATH_CH):
            out[k] = float(np.nanmean(X[:, j])) if len(X) else np.nan
    else:
        out.update({'math_tokens': 0, 'math_windows': 0, **{k: np.nan for k in MATH_CH}})
    return out


# ------------------------------------------------------------------ one document

def document_rows(doc_id, seg_rows, draws, seed=c.SEED):
    """Every reading for one document's segments (seg_rows: its rows of the segment table)."""
    m = c.manifest()
    row = next(m[m.doc_id == doc_id].itertuples())
    g = doc_arrays(row)
    text = sg.end.read_text(c.CORPUS / row.file)
    objs = math_objects(row)
    tc = g['token_char']
    T = len(tc)
    out = []
    for s in seg_rows.itertuples():
        rec = {k: getattr(s, k) for k in ('doc_id', 'report_id', 'route', 'variant', 'kind', 'lab',
                                         'genre', 'discipline', 'family', 'human_involvement',
                                         'math_repair', 'pdf_route', 'doc_index', 'segment',
                                         'position', 'n_full', 'short', 'tok_lo', 'tok_hi',
                                         'n_tokens', 'T_ph')}
        if s.empty:
            out.append({**rec, 'empty': True})
            continue
        lo, hi = int(s.tok_lo), int(s.tok_hi)
        char_lo = int(tc[lo])
        char_hi = int(tc[hi]) if hi < T else len(text)
        n_words = len(text[char_lo:char_hi].split())
        v = segment_view(g, lo, hi, f'{doc_id}|{s.segment}')
        t0 = time.time()
        rec.update({'empty': False, 'n_words': n_words, **level_layer(v)})
        k = draws if s.variant in NULL_VARIANTS else 0
        rec.update(component_layer(as_slice(v), int(s.doc_index), int(s.segment), k, seed))
        rec.update(math_layer(objs, s.variant, char_lo, char_hi, n_words, v.name))
        rec['draws'] = k
        rec['seconds'] = round(time.time() - t0, 2)
        out.append(rec)
    return out


def part_key(doc_id, seg_rows, draws):
    h = hashlib.sha256()
    h.update(f'{VERSION}|{draws}|{c.SEED}|'.encode())
    h.update(seg_rows.to_csv(index=False).encode())
    m = c.manifest()
    h.update(c._signature(next(m[m.doc_id == doc_id].itertuples())).encode())
    return h.hexdigest()[:16]


def _work(task):
    doc_id, seg_rows, draws = task
    key = part_key(doc_id, seg_rows, draws)
    path = PARTS / f'{doc_id}.csv'
    if path.exists() and path.with_suffix('.key').exists() and \
            path.with_suffix('.key').read_text() == key:
        return doc_id, 'cached', 0.0, c.peak_rss_mb()
    t0 = time.time()
    rows = document_rows(doc_id, seg_rows, draws)
    tmp = path.with_suffix('.tmp')
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, path)
    path.with_suffix('.key').write_text(key)
    return doc_id, 'done', time.time() - t0, c.peak_rss_mb()


def run(only=None, draws=DRAWS, jobs=1, limit=None, order='small'):
    segs = pd.read_csv(sg.OUT, keep_default_na=False)
    segs = segs[segs.excluded.astype(str) != 'True']
    segs['empty'] = segs['empty'].astype(str) == 'True'
    segs['short'] = segs.short.astype(str) == 'True'
    ids = sorted(segs.doc_id.unique())
    if only:
        ids = [d for d in ids if d in only]
    T = segs.groupby('doc_id').T_ph.first()
    ids.sort(key=lambda d: (T[d], d), reverse=(order == 'large'))
    if limit:
        ids = ids[:limit]
    PARTS.mkdir(parents=True, exist_ok=True)
    tasks = [(d, segs[segs.doc_id == d].reset_index(drop=True), draws) for d in ids]
    t0 = time.time()
    if jobs == 1:
        it = map(_work, tasks)
    else:
        pool = Pool(jobs, maxtasksperchild=1)
        it = pool.imap_unordered(_work, tasks)
    for i, (d, state, sec, rss) in enumerate(it, 1):
        print(f'[{i}/{len(tasks)}] {d:24s} {state:6s} {sec:7.1f}s  peak {rss:.0f} MB  '
              f'elapsed {time.time() - t0:.0f}s', flush=True)
    if jobs != 1:
        pool.close()
        pool.join()


# ------------------------------------------------------------------ collect

def collect():
    segs = pd.read_csv(sg.OUT, keep_default_na=False)
    want = sorted(segs[segs.excluded.astype(str) != 'True'].doc_id.unique())
    missing = [d for d in want if not (PARTS / f'{d}.csv').exists()]
    if missing:
        raise SystemExit(f'{len(missing)} documents have no part, e.g. {missing[:3]}')
    S = pd.concat([pd.read_csv(PARTS / f'{d}.csv') for d in want], ignore_index=True)
    S.to_csv(c.RES / 'prf_segments.csv', index=False)
    num = LEVEL + [f'{k}_k75' for k in ('level_H', 'level_S', 'level_M', 'step_H', 'step_S',
                                        'step_M')] + COMPONENT + [f'{m}_z' for m in COMPONENT] + \
        [f'{m}_P0_z' for m in COMPONENT] + MATH_CH + MATH_COV
    num = [k for k in num if k in S]
    use = S[~S['empty'].astype(bool)]
    meta = ['report_id', 'route', 'variant', 'kind', 'lab', 'genre', 'discipline', 'family',
            'human_involvement', 'math_repair', 'pdf_route', 'short', 'T_ph']
    D = use.groupby('doc_id').agg({**{k: 'first' for k in meta}, **{k: 'mean' for k in num},
                                   'segment': 'count', 'n_tokens': 'sum'})
    D = D.rename(columns={'segment': 'n_segments'}).reset_index()
    prov = pv.table(D[['report_id', 'route', 'doc_id']].drop_duplicates(['report_id', 'route']))
    D = D.merge(prov, on=['report_id', 'route'], how='left')
    D.to_csv(c.RES / 'prf_documents.csv', index=False)
    print(f'prf_segments.csv {len(S)} rows; prf_documents.csv {len(D)} rows')
    return S, D


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'collect'])
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--draws', type=int, default=DRAWS)
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--limit', type=int)
    ap.add_argument('--order', choices=['small', 'large'], default='small')
    a = ap.parse_args(argv)
    if a.cmd == 'run':
        run(a.only, a.draws, a.jobs, a.limit, a.order)
    else:
        collect()


if __name__ == '__main__':
    main()
