"""WB -- the headline-measure instrument: split, reference field, per-document scores, paired tests.

Implements trials/wb_prestated.md sections 2.4-2.5 (split, human reference field), 3 (shared
statistics) and 4 (the per-document scores B0, K4, K1, K3, K5-K8). It is used unchanged by
wb_fixtures.py (synthetic documents) and by the screening and confirmation scripts (real
documents). A document is a dict:

    {'id': str, 'X': (n, 3) float H, S, M per window (M may be NaN), 'seg': (n,) int segment,
     'stride': (k,) int indices into X, 'pos_counts': (k, 11) int POS counts at those windows}

Scores are computed against a Ref, which is the reference field minus a leave-out set. Units:
"z-units" divide each axis by the field's SD of document means (B0's sigma).

Implementation notes (wb_prestated section 13, added before the freeze):
- Field pool: per field paper, up to 400 of its stride windows, evenly spaced over all its stride
  windows (and so over its segments).
- K3: the cross term E|x - y| uses the whole pool; the within-field term E|y - y'| uses a fixed,
  seeded subsample of 4,000 pool points.
- K5: the 2-D KDE is computed on a 256 x 256 grid (a binned KDE: histogram, then a Gaussian filter
  at the Scott bandwidth h_j = sd_j * n^(-1/6)). Densities at points are read off by bilinear
  interpolation. lambda_80 is the 20% quantile of the pool's own densities (Hyndman's
  density-quantile method). Points outside the grid have density 0.
- K6: thinning is seeded from a CRC32 of the document's stride counts, so identical content gives
  an identical score.
- K8: the recurrence threshold is the 10% quantile of the off-diagonal distances of each segment's
  stride path (the line of identity excluded). DET is the share of off-diagonal recurrence points on
  diagonal lines of length >= 2.
- 'all'-axis candidates (K8) compete in both halves, against the larger comparator.

READ-ONLY with respect to takeX/.
"""

import zlib

import numpy as np
from scipy import ndimage, stats

import geo_core as gc
import prf_contrasts as pc

SEED = 20261208
FIELD_WINDOWS = 400
ENERGY_SUB = 4000
GRID = 256
HDR_MASS = 0.80
K6_SYMBOLS = 75
K6_LAGS = 3
K7_BINS = 3
K8_RR = 0.10
K8_MIN_POINTS = 10
K8_LMIN = 2
SWAPS = 5000

AXES = ('H', 'S', 'M')
PRESPECIFIED = ['b0_zH', 'b0_zS', 'b0_zM', 'b0_dHS', 'k4_pH', 'k4_pS', 'k4_pM']
SCREENED = ['k1_H', 'k1_S', 'k1_M', 'k3_HS', 'k3_M', 'k5_HS', 'k6_H', 'k7_HS', 'k7_M', 'k8_HSM']
SCORES = PRESPECIFIED + SCREENED
HALF = {'k1_H': 'HS', 'k1_S': 'HS', 'k3_HS': 'HS', 'k5_HS': 'HS', 'k6_H': 'HS', 'k7_HS': 'HS',
        'k1_M': 'M', 'k3_M': 'M', 'k7_M': 'M', 'k8_HSM': 'all'}
FAMILY = {'k1_H': 'WED', 'k1_S': 'WED', 'k1_M': 'WED', 'k3_HS': 'WED', 'k3_M': 'WED',
          'k5_HS': 'WED'}      # Wasserstein / energy / density family (R-L3): counts once
assert len(SCREENED) == 10 and len(PRESPECIFIED) == 7


# ------------------------------------------------------------------ split and field (2.4-2.5)

def split(ai_ids, discipline, seed=SEED):
    """{ai_id: 'A' | 'B'}, stratified by discipline: shuffle, alternate, coin for the odd one."""
    rng = np.random.default_rng(seed)
    by = {}
    for a in sorted(ai_ids):
        by.setdefault(discipline.get(a, ''), []).append(a)
    half = {}
    for d in sorted(by):
        ids = list(rng.permutation(by[d]))
        first = 'A' if rng.random() < 0.5 else 'B'
        other = 'B' if first == 'A' else 'A'
        for i, a in enumerate(ids):
            half[a] = first if i % 2 == 0 else other
    return half


def field_members(links, half):
    """Human papers linked only to half-A AI papers. links: {human_id: set of linked AI ids}."""
    return sorted(h for h, ais in links.items() if ais and all(half.get(a) == 'A' for a in ais))


# ------------------------------------------------------------------ documents

def seg_means(doc):
    """Document reading: the mean over segments of each segment's window nanmean (Rule 1)."""
    X, seg = doc['X'], doc['seg']
    rows = [np.nanmean(X[seg == s], axis=0) for s in np.unique(seg)]
    return np.nanmean(np.vstack(rows), axis=0)


def field_windows(doc, k=FIELD_WINDOWS):
    st = doc['stride']
    if len(st) > k:
        st = st[np.unique(np.linspace(0, len(st) - 1, k).round().astype(int))]
    return doc['X'][st]


class Ref:
    """The frozen field minus a leave-out set; everything a score needs."""

    def __init__(self, field_docs, seed=SEED):
        self.ids = [d['id'] for d in field_docs]
        if len(field_docs) < 3:
            raise ValueError('reference field needs at least 3 papers')
        self.means = np.vstack([seg_means(d) for d in field_docs])            # (F, 3)
        self.mu = self.means.mean(0)
        self.sd = self.means.std(0, ddof=1)
        self.pool = np.vstack([field_windows(d) for d in field_docs]) / self.sd   # z-units
        rng = np.random.default_rng([seed, 1])
        sub = rng.choice(len(self.pool), min(ENERGY_SUB, len(self.pool)), replace=False)
        self.sub = self.pool[np.sort(sub)]
        self.e_within = {'HS': _mean_abs(self.sub[:, :2], self.sub[:, :2]),
                         'M': _mean_abs(_finite(self.sub[:, 2:]), _finite(self.sub[:, 2:]))}
        self.cuts = {'HS': gc.quantile_cuts(_finite(self.pool[:, :2]), K7_BINS),
                     'M': gc.quantile_cuts(_finite(self.pool[:, 2:]), K7_BINS)}
        self._kde()

    def _kde(self):
        P = self.pool[:, :2]
        P = P[np.isfinite(P).all(1)]
        n = len(P)
        h = P.std(0, ddof=1) * n ** (-1 / 6)
        lo, hi = P.min(0) - 4 * h, P.max(0) + 4 * h
        H2, ex, ey = np.histogram2d(P[:, 0], P[:, 1], bins=GRID, range=[[lo[0], hi[0]],
                                                                      [lo[1], hi[1]]])
        step = np.array([ex[1] - ex[0], ey[1] - ey[0]])
        dens = ndimage.gaussian_filter(H2, sigma=h / step, mode='constant')
        dens /= dens.sum() * step.prod()
        self.grid = (dens, lo + step / 2, step)
        self.lam80 = float(np.quantile(self.density(P), 1 - HDR_MASS))

    def density(self, P):
        dens, origin, step = self.grid
        idx = (P - origin) / step
        out = ndimage.map_coordinates(dens, [idx[:, 0], idx[:, 1]], order=1, mode='constant',
                                      cval=0.0)
        return out


def _finite(A):
    return A[np.isfinite(A).all(1)]


def _mean_abs(A, B, budget=2_000_000):
    """Mean Euclidean distance over all pairs of rows of A and B (chunked to ~16 MB per step)."""
    if len(A) == 0 or len(B) == 0:
        return np.nan
    chunk = max(1, budget // (len(B) * A.shape[1]))
    tot = 0.0
    for i in range(0, len(A), chunk):
        a = A[i:i + chunk]
        tot += np.sqrt(((a[:, None, :] - B[None, :, :]) ** 2).sum(-1)).sum()
    return tot / (len(A) * len(B))


# ------------------------------------------------------------------ the scores (section 4)

def score(doc, ref):
    """All 17 per-document scores of one document against one Ref."""
    m = seg_means(doc)
    z = (m - ref.mu) / ref.sd
    out = {'b0_zH': z[0], 'b0_zS': z[1], 'b0_zM': z[2],
           'b0_dHS': (abs(z[0]) + abs(z[1])) / 2}
    for j, a in enumerate(AXES):
        col = ref.means[:, j]
        out[f'k4_p{a}'] = ((col < m[j]).sum() + 0.5 * (col == m[j]).sum()) / len(col)
    Xz = doc['X'] / ref.sd
    for j, a in enumerate(AXES):
        x = Xz[:, j]
        y = ref.pool[:, j]
        out[f'k1_{a}'] = stats.wasserstein_distance(x[np.isfinite(x)], y[np.isfinite(y)])
    S = Xz[doc['stride']]
    for key, cols in (('HS', slice(0, 2)), ('M', slice(2, 3))):
        x = _finite(S[:, cols])
        if len(x) < 2:
            out[f'k3_{key}'] = np.nan
            continue
        out[f'k3_{key}'] = 2 * _mean_abs(x, _finite(ref.pool[:, cols])) - _mean_abs(x, x) - \
            ref.e_within[key]
    hs = _finite(Xz[:, :2])
    out['k5_HS'] = float(np.mean(ref.density(hs) < ref.lam80)) if len(hs) else np.nan
    out['k6_H'] = k6(doc)
    out['k7_HS'] = k7(doc, Xz, ref, 'HS')
    out['k7_M'] = k7(doc, Xz, ref, 'M')
    out['k8_HSM'] = k8(doc, Xz)
    return out


def _per_segment(doc):
    """Yield (segment, positions in doc['stride']) per segment, in order."""
    sseg = doc['seg'][doc['stride']]
    for s in np.unique(sseg):
        yield s, np.flatnonzero(sseg == s)


def k6(doc):
    C = np.asarray(doc['pos_counts'], dtype=np.int64)
    rng = np.random.default_rng([SEED, zlib.crc32(C.tobytes())])
    vals = []
    for _, ix in _per_segment(doc):
        Cs = C[ix]
        Cs = Cs[Cs.sum(1) >= K6_SYMBOLS]
        if len(Cs) < K6_LAGS + 2:
            continue
        P = np.zeros(Cs.shape)
        for i, c in enumerate(Cs):
            pool = np.repeat(np.arange(len(c)), c)
            P[i] = np.bincount(rng.choice(pool, K6_SYMBOLS, replace=False),
                               minlength=len(c)) / K6_SYMBOLS
        v = gc.spread_slope(gc.lag_profile(gc.fr_matrix(P), K6_LAGS))
        if np.isfinite(v):
            vals.append(v)
    return float(np.mean(vals)) if vals else np.nan


def entropy_rate(codes, n_states, a=0.5):
    """Bits per step of a first-order chain: KT add-a transitions, empirical from-state weights.

    codes: integer states with -1 for a missing state (transitions touching it are skipped)."""
    z = np.asarray(codes)
    ok = (z[:-1] >= 0) & (z[1:] >= 0)
    if ok.sum() < 1:
        return np.nan
    N = np.zeros((n_states, n_states))
    np.add.at(N, (z[:-1][ok], z[1:][ok]), 1)
    row = N.sum(1)
    P = (N + a) / (row[:, None] + a * n_states)
    pi = row / row.sum()
    return float(-np.sum(pi[:, None] * P * np.log2(P)))


def _codes(Y, cuts):
    good = np.isfinite(Y).all(1)
    out = np.full(len(Y), -1, dtype=np.int64)
    if good.any():
        out[good], n = gc.codes(Y[good], cuts)
    else:
        n = int(np.prod([len(c) + 1 for c in cuts]))
    return out, n


def k7(doc, Xz, ref, key):
    cols = slice(0, 2) if key == 'HS' else slice(2, 3)
    vals = []
    for _, ix in _per_segment(doc):
        Y = Xz[doc['stride'][ix]][:, cols]
        z, n = _codes(Y, ref.cuts[key])
        v = entropy_rate(z, n)
        if np.isfinite(v):
            vals.append(v)
    return float(np.mean(vals)) if vals else np.nan


def det(D, rr=K8_RR, lmin=K8_LMIN):
    """RQA determinism at a fixed recurrence rate (line of identity excluded)."""
    n = len(D)
    iu = np.triu_indices(n, 1)
    eps = np.quantile(D[iu], rr)
    R = D <= eps
    np.fill_diagonal(R, False)
    total = R.sum()
    if total == 0:
        return np.nan
    on_lines = 0
    for k in range(1, n):
        for diag in (np.diagonal(R, k), np.diagonal(R, -k)):
            run = 0
            for v in np.append(diag, False):
                if v:
                    run += 1
                else:
                    if run >= lmin:
                        on_lines += run
                    run = 0
    return on_lines / total


def k8(doc, Xz):
    vals = []
    for _, ix in _per_segment(doc):
        Y = _finite(Xz[doc['stride'][ix]])
        if len(Y) < K8_MIN_POINTS:
            continue
        D = np.sqrt(((Y[:, None, :] - Y[None, :, :]) ** 2).sum(-1))
        v = det(D)
        if np.isfinite(v):
            vals.append(v)
    return float(np.mean(vals)) if vals else np.nan


# ------------------------------------------------------------------ paired statistics (section 3)

def paired(A, H, rng, swaps=SWAPS):
    """Two-sided, max-T over the columns: PRF's paired_test, unchanged."""
    return pc.paired_test(A, H, rng, swaps)


def paired_onesided(A, H, signs, rng, swaps=SWAPS):
    """One-sided in the given directions, Westfall-Young max-T over the columns (confirmation)."""
    A, H = np.asarray(A, float), np.asarray(H, float)
    sg = np.asarray(signs, float)
    obs = pc._stat(A.T, H.T)[0] * sg
    flips = rng.random((swaps, A.shape[0])) < 0.5
    null = np.empty((swaps, A.shape[1]))
    for j in range(A.shape[1]):
        a, h = A[:, j], H[:, j]
        null[:, j] = pc._stat(np.where(flips, h, a), np.where(flips, a, h))[0] * sg[j]
    mx = np.nanmax(null, axis=1)
    p_wy = (1 + (mx[:, None] >= obs[None, :]).sum(0)) / (swaps + 1)
    p_one = (1 + (null >= obs[None, :]).sum(0)) / (swaps + 1)
    return {'stat': obs * sg, 'p_one': p_one, 'p_wy': p_wy}


def pos_paired(a, h):
    """Paired probability of superiority: share of pairs on the side of the median difference."""
    d = np.asarray(a, float) - np.asarray(h, float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return np.nan
    s = np.sign(np.median(d)) or 1.0
    return float(np.mean(np.sign(d) == s) + 0.5 * np.mean(d == 0))


def pair_scores(pairs, docs, field_ids, frozen_ref=None, contrast='C1'):
    """Score every pair; returns (A, Hm) arrays (n_pairs x 17), the pair ids and, per pair, the
    ids of the field papers its Ref was built from.

    pairs: list of dicts {'ai', 'match', 'preds'}; docs: id -> document; field_ids: the field.
    frozen_ref: a Ref to use for every pair (half B); otherwise each pair gets the field minus
    its own human papers (leave own pair out)."""
    A, Hm, ids, used = [], [], [], []
    refs = {}
    for p in pairs:
        humans = [p['match']] if contrast == 'C1' else list(p['preds'])
        humans = [h for h in humans if h and h in docs]
        if not humans or p['ai'] not in docs:
            continue
        if frozen_ref is not None:
            ref = frozen_ref
        else:
            drop = {p['match'], *p['preds']}
            key = tuple(sorted(f for f in field_ids if f not in drop))
            if key not in refs:
                refs[key] = Ref([docs[f] for f in key])
            ref = refs[key]
        sa = score(docs[p['ai']], ref)
        sh = [score(docs[h], ref) for h in humans]
        A.append([sa[k] for k in SCORES])
        Hm.append([np.nanmean([s[k] for s in sh]) for k in SCORES])
        ids.append(p['ai'])
        used.append(ref.ids)
    return np.array(A, float), np.array(Hm, float), ids, used
