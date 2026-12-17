#!/usr/bin/env python3
"""WB W3 -- per-window core-vector series (H, S, M) for every PRF segment.

What this builds: for each document (ph, prose, spoken) the r = 40 window series X = (H, S, M) of
  every PRF segment, exactly the matrix whose nanmean PRF reads as level_H/S/M
  (seam_series.token_series(v, 'pos', 40, True); prf_common.summary). Windows never cross a
  segment cut. It also keeps, at the stride points (every 81st window of a segment, from its
  first), the 11-tag POS counts of the window, which candidate K6 (Fisher-Rao spread) thins later.
Why: the WB headline candidates (trials/wb_prestated.md section 4) score one document from its
  windows; PRF kept only segment means.

    ../.venv/bin/python wb_windows.py cost [--n 20] [--variants ph prose spoken]
    ../.venv/bin/python wb_windows.py run [--jobs 1] [--limit N] [--only DOC ...] [--order small]
    ../.venv/bin/python wb_windows.py check          # reproduction gate (wb_prestated 2.3)

Output: trials/cache/wb_windows/<doc_id>.npz with
  X (n, 3) float64     H, S, M per window (M is NaN in a window with no schema event)
  seg (n,) int16       PRF segment number of each window
  centre (n,) int64    window-centre token index in the document
  stride (k,) int64    indices into X of the stride windows
  pos_counts (k, 11)   int16 POS counts of each stride window (LEGACY_POS_SYMBOLS order)
plus a key file for resuming. The reproduction check compares, per segment, nanmean(X) with
PRF's prf_segments.csv level_H/S/M; the gate is max |diff| <= 1e-9.

Memory: one document at a time; a pool worker handles one document and is replaced
  (maxtasksperchild=1), started by forkserver (PRF deferred decision 3).
READ-ONLY with respect to takeX/, the corpus and the PRF tables.
"""

import argparse
import hashlib
import multiprocessing as mp
import os
import time

import numpy as np
import pandas as pd

import prf_common as c
import prf_readings as rr
import prf_segment as sg
import seam_series as ss
from geo_core import LEGACY_POS_SYMBOLS, POS_INDEX

R = 40
STRIDE = 2 * R + 1
VERSION = 'wb_windows-1'
OUT = c.ROOT / 'trials' / 'cache' / 'wb_windows'
CHECK = c.RES / 'wb_windows_check.csv'
COST = c.RES / 'wb_windows_cost.csv'
GATE = 1e-9
VARIANTS = ('ph', 'prose', 'spoken')


# ------------------------------------------------------------------ segments

def segments(variants=VARIANTS):
    segs = pd.read_csv(sg.OUT, keep_default_na=False)
    segs = segs[(segs.excluded.astype(str) != 'True') & (segs['empty'].astype(str) != 'True')]
    return segs[segs.variant.isin(variants)].reset_index(drop=True)


def pos_counts(tokens, centres_rel):
    """11-tag counts of the 81-token window around each centre (PUNCT is a spacer)."""
    tags = np.array([POS_INDEX.get(p, -1) for _, p in tokens], dtype=np.int64)
    out = np.zeros((len(centres_rel), len(LEGACY_POS_SYMBOLS)), dtype=np.int16)
    for i, t in enumerate(centres_rel):
        w = tags[t - R:t + R + 1]
        out[i] = np.bincount(w[w >= 0], minlength=len(LEGACY_POS_SYMBOLS))
    return out


def document_series(doc_id, seg_rows):
    m = c.manifest()
    row = next(m[m.doc_id == doc_id].itertuples())
    g = rr.doc_arrays(row)
    Xs, segs, cents, strides, counts, check = [], [], [], [], [], []
    n0 = 0
    for s in seg_rows.itertuples():
        lo, hi = int(s.tok_lo), int(s.tok_hi)
        v = rr.segment_view(g, lo, hi, f'{doc_id}|{s.segment}')
        centre, X, *_ = ss.token_series(v, 'pos', R, True)
        centre = np.asarray(centre, dtype=np.int64)
        k = np.arange(0, len(X), STRIDE)
        Xs.append(np.asarray(X, dtype=np.float64))
        segs.append(np.full(len(X), int(s.segment), dtype=np.int16))
        cents.append(centre + lo)
        strides.append(k + n0)
        counts.append(pos_counts(v.tokens, centre[k]))
        n0 += len(X)
        check.append({'doc_id': doc_id, 'variant': s.variant, 'segment': int(s.segment),
                      'n_windows': len(X),
                      **{f'wb_{a}': float(np.nanmean(X[:, j])) if len(X) else np.nan
                         for j, a in enumerate('HSM')}})
    arrays = {'X': np.concatenate(Xs) if Xs else np.empty((0, 3)),
              'seg': np.concatenate(segs) if segs else np.empty(0, np.int16),
              'centre': np.concatenate(cents) if cents else np.empty(0, np.int64),
              'stride': np.concatenate(strides) if strides else np.empty(0, np.int64),
              'pos_counts': np.concatenate(counts) if counts else np.empty((0, 11), np.int16)}
    return arrays, check


# ------------------------------------------------------------------ resumable runner

def part_key(doc_id, seg_rows):
    h = hashlib.sha256()
    h.update(f'{VERSION}|{R}|'.encode())
    h.update(seg_rows.to_csv(index=False).encode())
    m = c.manifest()
    h.update(c._signature(next(m[m.doc_id == doc_id].itertuples())).encode())
    return h.hexdigest()[:16]


def _work(task):
    doc_id, seg_rows = task
    path = OUT / f'{doc_id}.npz'
    key = part_key(doc_id, seg_rows)
    kpath = OUT / f'{doc_id}.key'
    if path.exists() and kpath.exists() and kpath.read_text() == key:
        return doc_id, 'cached', 0.0, c.peak_rss_mb(), None
    t0 = time.time()
    arrays, check = document_series(doc_id, seg_rows)
    tmp = OUT / f'{doc_id}.tmp.npz'
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    kpath.write_text(key)
    return doc_id, 'done', time.time() - t0, c.peak_rss_mb(), check


def run(only=None, jobs=1, limit=None, order='small', variants=VARIANTS):
    segs = segments(variants)
    ids = sorted(segs.doc_id.unique())
    if only:
        ids = [d for d in ids if d in only]
    T = segs.groupby('doc_id').T_ph.first()
    ids.sort(key=lambda d: (T[d], d), reverse=(order == 'large'))
    if limit:
        ids = ids[:limit]
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = [(d, segs[segs.doc_id == d].reset_index(drop=True)) for d in ids]
    t0 = time.time()
    if jobs == 1:
        it, pool = map(_work, tasks), None
    else:
        pool = mp.get_context('forkserver').Pool(jobs, maxtasksperchild=1)
        it = pool.imap_unordered(_work, tasks)
    for i, (d, state, sec, rss, _) in enumerate(it, 1):
        print(f'[{i}/{len(tasks)}] {d:24s} {state:6s} {sec:7.1f}s  peak {rss:.0f} MB  '
              f'elapsed {time.time() - t0:.0f}s', flush=True)
    if pool:
        pool.close()
        pool.join()


# ------------------------------------------------------------------ cost check

def cost(n=20, variants=VARIANTS):
    """Time n documents per variant spread over the size range; extrapolate by token count."""
    segs = segments(variants)
    tok = segs.groupby(['doc_id', 'variant']).n_tokens.sum().reset_index()
    rows = []
    for var in variants:
        t = tok[tok.variant == var].sort_values('n_tokens').reset_index(drop=True)
        pick = t.iloc[np.unique(np.linspace(0, len(t) - 1, n).round().astype(int))]
        for d in pick.doc_id:
            seg_rows = segs[segs.doc_id == d].reset_index(drop=True)
            t0 = time.time()
            document_series(d, seg_rows)
            sec = time.time() - t0
            rows.append({'doc_id': d, 'variant': var, 'n_tokens': int(seg_rows.n_tokens.sum()),
                         'seconds': round(sec, 2), 'peak_mb': round(c.peak_rss_mb(), 1)})
            print(f'{var:7s} {d:24s} {rows[-1]["n_tokens"]:7d} tok {sec:6.1f}s', flush=True)
    C = pd.DataFrame(rows)
    C.to_csv(COST, index=False)
    print('\nper-variant extrapolation (seconds per token from the sample, times all tokens):')
    total = 0.0
    for var in variants:
        s = C[C.variant == var]
        rate = s.seconds.sum() / s.n_tokens.sum()
        all_tok = tok[tok.variant == var].n_tokens.sum()
        h = rate * all_tok / 3600
        total += h
        print(f'  {var:7s} {rate * 1e3:.3f} ms/token x {all_tok:,} tokens = {h:.2f} CPU-h')
    print(f'  total {total:.2f} CPU-h; peak RSS {C.peak_mb.max():.0f} MB')
    return C


# ------------------------------------------------------------------ reproduction gate

def check(variants=VARIANTS):
    """wb_prestated 2.3: per segment, nanmean of the saved X equals PRF level_* to 1e-9."""
    P = pd.read_csv(c.RES / 'prf_segments.csv', low_memory=False)
    P = P[(P['empty'].astype(str) != 'True') & P.variant.isin(variants)]
    rows = []
    for d, g in P.groupby('doc_id'):
        path = OUT / f'{d}.npz'
        if not path.exists():
            continue
        with np.load(path) as z:
            X, seg = z['X'], z['seg']
        for s in g.itertuples():
            m = seg == int(s.segment)
            rec = {'doc_id': d, 'variant': s.variant, 'segment': int(s.segment),
                   'n_windows': int(m.sum()), 'prf_n_windows': int(s.n_windows)}
            for j, a in enumerate('HSM'):
                v = float(np.nanmean(X[m, j])) if m.any() else np.nan
                rec[f'diff_{a}'] = abs(v - float(getattr(s, f'level_{a}')))
            rows.append(rec)
    C = pd.DataFrame(rows)
    C.to_csv(CHECK, index=False)
    if C.empty:
        print('no saved documents to check')
        return False
    worst = C[['diff_H', 'diff_S', 'diff_M']].max()
    nwin = (C.n_windows != C.prf_n_windows).sum()
    covered = C.doc_id.nunique()
    ok = bool((worst <= GATE).all() and nwin == 0)
    print(f'{covered} documents, {len(C)} segments checked; window-count mismatches {nwin}; '
          f'max |diff| H {worst.diff_H:.2e} S {worst.diff_S:.2e} M {worst.diff_M:.2e}; '
          f'gate {GATE:g}: {"PASS" if ok else "FAIL"}')
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=('run', 'cost', 'check'))
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--limit', type=int)
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--order', default='small', choices=('small', 'large'))
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--variants', nargs='*', default=list(VARIANTS))
    a = ap.parse_args(argv)
    if a.mode == 'run':
        run(a.only, a.jobs, a.limit, a.order, tuple(a.variants))
    elif a.mode == 'cost':
        cost(a.n, tuple(a.variants))
    else:
        raise SystemExit(0 if check(tuple(a.variants)) else 1)


if __name__ == '__main__':
    main()
