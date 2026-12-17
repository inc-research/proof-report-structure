"""GEO -- time-irreversible geometry of the core vector, the shared library (gs_GEO.md).

    import geo_core as gc
    w = gc.windows(sl.tokens, sl.event_positions, sl.event_lemmas, r=40, named=named)
    gc.levy(gc.standardise(w['core']))

Everything is read on the THINNED series: windows [c - r, c + r] at centres c = r, r + s, r + 2s, ...
with s = 2r + 1, so consecutive windows are adjacent and disjoint (the independence scale of
GS_CORE 1.1). The geometry line closed on 2026-09-14 (takeX/prototype_phase/
decision_geometry_closed.md) because DERIVATIVE quantities on overlapping windows measured noise.
Nothing here differentiates the path: every reading is an integral (Levy area, signature), a
transition count (entropy production) or a distance between windows (Fisher-Rao, Bures).

  window     H, S, M through cs.window_values (the core's own code), lemma H on the window's event
             lemmas, punctuation share and event count (control channels), the POS distribution
             p in the 11-simplex, rho_plus (the PSD matrix whose entropy S is; the core's own
             co-occurrence matrix is indefinite), and the return mass
             max(c - 1, 0) of each named Multiple_M slot (seam_hsm3d.slot_returns, per window)
  A          Levy area: the antisymmetric level-2 signature of the piecewise-linear path, per step.
             Reversing time negates it exactly. A_ij > 0: channel i moves before channel j
  sig        signature to level 3 (Chen's identity on linear segments)
  sigma      entropy production of the coarse-grained chain, bits per step:
             sum_ij N_ij / N * log2((N_ij + a) / (N_ji + a)), a = 1/2. Zero for a reversible chain
             up to sampling; read only against nulls
  FR         Fisher-Rao distance on the simplex, 2 arccos sum sqrt(p q); Bures on density matrices,
             sqrt(2 (1 - sqrt F)) with F the Uhlmann fidelity
  D(tau)     mean distance between windows tau steps apart; its log-log slope says how the path
             spreads (0 exchangeable, 1/2 diffusive, 1 ballistic)
  TwoNN      intrinsic dimension from second / first neighbour distance ratios (Facco et al. 2017)
  shadow     Spearman rho between pairwise upstairs distances and pairwise core (H, S, M) distances

READ-ONLY with respect to takeX/.
"""
# Part of a larger module. Only what this paper's results need is kept here; the kept code is unchanged.
import pathlib
import sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
for p in (str(ROOT / 'takeX'), str(ROOT / 'takeX' / 'primal_chaos_sq'), str(ROOT / 'trials')):
    if p not in sys.path:
        sys.path.insert(0, p)
from gs_core.fields import LEGACY_POS_SYMBOLS  # noqa: E402
POS_INDEX = {s: i for i, s in enumerate(LEGACY_POS_SYMBOLS)}


def quantile_cuts(X, k):
    """Per-column interior cut points at the k-quantiles of X."""
    q = np.linspace(0, 1, k + 1)[1:-1]
    return [np.quantile(X[:, j], q) for j in range(X.shape[1])]


def codes(X, cuts):
    k = [len(c) + 1 for c in cuts]
    out = np.zeros(len(X), dtype=np.int64)
    for j, c in enumerate(cuts):
        out = out * k[j] + np.searchsorted(c, X[:, j], side='right')
    return out, int(np.prod(k))


def fr_matrix(P):
    R = np.sqrt(np.clip(P, 0, None))
    return 2 * np.arccos(np.clip(R @ R.T, -1.0, 1.0))


def lag_profile(D, tau_max):
    """D(tau) = mean distance between windows tau steps apart, tau = 1..tau_max."""
    n = len(D)
    return np.array([np.mean(np.diagonal(D, offset=t)) for t in range(1, min(tau_max, n - 1) + 1)])


def spread_slope(profile):
    """Least-squares slope of log D(tau) on log tau."""
    t = np.arange(1, len(profile) + 1)
    ok = profile > 0
    if ok.sum() < 3:
        return np.nan
    return float(np.polyfit(np.log(t[ok]), np.log(profile[ok]), 1)[0])
