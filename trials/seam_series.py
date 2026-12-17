#!/usr/bin/env python3
"""Seam study, step 1 -- observed series for both documents, under two windowings.

    python trials/seam_series.py [--radii 40 20 80]

human.control.txt and 4th_entry.GPT5.2.txt are byte-identical for their first 18,337 tokens and
diverge at line 326. The test document therefore carries a ground-truth author change at a known
position; the control carries a topic change at the same position with no author change.

TWO WINDOWINGS, because punctuation is a confound with a known mechanism. `token_role` makes
punctuation a SPACER -- never a symbol, so it never enters H's alphabet -- but it still occupies
window slots. The GPT region carries 68.8 symbols per 81-token window against the control's 75.0,
and an entropy estimated from fewer symbols is biased downward.

    token   windows of 2r+1 TOKENS. The project's construction, unchanged, so every previous
            result is comparable.
    symbol  windows of a fixed number of SYMBOLS. Only the window boundaries change: the span is
            handed to the same cs.window_values, so H, S and M are computed by the same code. The
            two documents then hold symbol count constant by construction and the dilution is gone.

Every window is tagged by region -- shared, replaced, or straddling the seam -- so later steps can
exclude straddling windows rather than silently average across the boundary.

READ-ONLY with respect to takeX/. Writes trials/cache/seam_<doc>_<windowing>_r<r>.npz.
"""
# Part of a larger module. Only what this paper's results need is kept here; the kept code is unchanged.
import pathlib
import sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
CORE = ROOT / 'takeX' / 'primal_chaos_sq'
sys.path.insert(0, str(CORE))
sys.path.insert(0, str(CORE.parent))
import chaos_series as cs               # noqa: E402
from gs_core.fields import punct_fraction, token_role  # noqa: E402


def symbol_index(doc):
    """Token indices that are symbols. Punctuation is a spacer and is excluded."""
    return np.array([i for i, tok in enumerate(doc.tokens) if token_role(tok) == 'symbol'],
                    dtype=np.int64)


def token_series(doc, channel, r, with_S):
    s = cs.compute_series(doc, channel, r, with_S=with_S)
    return s['pos'], s['X'], s['n_symbols'], s['n_events'], s['punct_fraction'], \
        np.full(len(s['pos']), 2 * r + 1, dtype=np.int64)


def symbol_series(doc, channel, r, with_S, k):
    """Windows holding exactly k symbols, centred on each interior symbol.

    The span [lo, hi] handed to window_values is a TOKEN span, as always -- what changes is that it
    is chosen to contain k symbols rather than 2r+1 tokens.
    """
    symbols, seq = cs.channel_symbols(doc, channel)
    fc = cs.calculator(symbols)
    ev_pos, ev_lab = list(doc.event_positions), list(doc.event_lemmas)
    S_idx = symbol_index(doc)
    half = k // 2
    js = np.arange(half, len(S_idx) - half)
    n = len(js)
    X = np.empty((n, 3))
    centre = np.empty(n, dtype=np.int64)
    n_sym = np.empty(n, dtype=np.int64)
    n_ev = np.empty(n, dtype=np.int64)
    punct = np.empty(n)
    span = np.empty(n, dtype=np.int64)
    for i, j in enumerate(js):
        lo, hi = int(S_idx[j - half]), int(S_idx[j + half])
        H, Sv, M, ns, ne = cs.window_values(fc, seq, ev_pos, ev_lab, lo, hi, with_S)
        X[i] = (H, Sv, M)
        centre[i] = int(S_idx[j])
        n_sym[i], n_ev[i] = ns, ne
        punct[i] = punct_fraction(doc.tokens[lo:hi + 1])
        span[i] = hi - lo + 1
    return centre, X, n_sym, n_ev, punct, span
