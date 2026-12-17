"""Dense H, S, M state series per channel (spec_primal_chaos.md §2-§3).

    import chaos_series as cs
    docs = cs.load_pilots()                        # the four pilot texts, cross-checked
    out = cs.compute_series(docs[0], 'pos', r=20)

A document is anything with `tokens` [(surface, pos)], `event_positions`,
`event_lemmas`, `sentence_of_token` and `name`: a pilot DocView or a
synthetic.SyntheticDoc. H and S come from gs_core.fields.FieldCalculator with
the construction unchanged; the channels differ only in the symbol each token
maps to. M is recurrence.return_stats over the schema events in the window.

Also here: the P0 and P1 text-level surrogates (spec §4.4), the split-half
noise floor, degeneracy counts, and document-level targets for the synthetic
generators. Nothing here computes an exponent.
"""
# Part of a larger module. Only what this paper's results need is kept here; the kept code is unchanged.
import bisect
import pathlib
import sys
from collections import Counter
from dataclasses import dataclass
from typing import List, Optional
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(ROOT / 'prototype')):
    if p not in sys.path:
        sys.path.insert(0, p)
from gs_core.fields import LEGACY_POS_SYMBOLS, FieldCalculator, pos_alphabet, punct_fraction, token_role  # noqa: E402
import recurrence as rc  # noqa: E402
CO_WINDOW = 2
BLOCK = 2 * CO_WINDOW + 1          # split-half block length (tuning log #2)
NAN = float('nan')


@dataclass
class DocView:
    name: str
    task: str
    generator: str
    tokens: List[tuple]
    event_positions: List[int]
    event_lemmas: List[str]
    sentence_of_token: np.ndarray

    @property
    def T(self) -> int:
        return len(self.tokens)


def channel_symbols(doc, channel: str, symbols=None):
    """(symbols, per-token symbol or None) for a channel. Spacers (token_role) are never symbols.

    `symbols` overrides the ordered alphabet; only the parallelism fixture uses it.
    """
    if channel == 'pos':
        return (symbols or LEGACY_POS_SYMBOLS), [pos_alphabet(tok) for tok in doc.tokens]
    if channel == 'lemma':
        seq: List[Optional[str]] = [None] * len(doc.tokens)
        for p, lemma in zip(doc.event_positions, doc.event_lemmas):
            if token_role(doc.tokens[p]) == 'symbol':
                seq[p] = lemma
        return (symbols or tuple(sorted(set(doc.event_lemmas)))), seq
    raise ValueError(channel)


def calculator(symbols) -> FieldCalculator:
    # The map is recorded for completeness; windows are passed as mapped symbol sequences.
    return FieldCalculator(symbols, lambda token: token, co_window=CO_WINDOW)


def window_values(fc: FieldCalculator, seq, events_pos, events_lab, lo: int, hi: int, with_S: bool = True):
    """H, S, M and counts over tokens [lo, hi] of a mapped symbol sequence. S is NaN when with_S is False."""
    window = seq[lo:hi + 1]
    H = fc.symbol_entropy_of(window)
    if not with_S:
        S = NAN
    else:
        S = fc.spectral_entropy(fc.cooccurrence_density(window)) if len(window) >= 3 else 0.0
    i0, i1 = bisect.bisect_left(events_pos, lo), bisect.bisect_right(events_pos, hi)
    stats = rc.return_stats(Counter(events_lab[i0:i1]))
    n_symbols = sum(s in fc.index for s in window)
    return H, S, stats['return_mass'], n_symbols, stats['n_events']


def compute_series(doc, channel: str, r: int, edges: str = 'primary', split_half: bool = False,
                   symbols=None, with_S: bool = True) -> dict:
    """State series x_t = (H, S, M) over [t - r, t + r] (spec §3).

    edges: 'primary' keeps full windows only; 'all' includes truncated edge windows.
    split_half: also compute each coordinate on the two 5-token-block halves.
    symbols: alphabet override, for the parallelism fixture only.
    with_S: False leaves S as NaN and skips its eigendecomposition; H and M are unchanged
            (spec_primordial_sequence.md §2.2, for the lemma channel whose state drops S).
    """
    symbols, seq = channel_symbols(doc, channel, symbols)
    fc = calculator(symbols)
    T = len(doc.tokens)
    ev_pos, ev_lab = list(doc.event_positions), list(doc.event_lemmas)
    if edges == 'primary':
        centres = np.arange(r, T - r)
    elif edges == 'all':
        centres = np.arange(T)
    else:
        raise ValueError(edges)
    n = len(centres)
    X = np.empty((n, 3))
    n_sym = np.empty(n, dtype=np.int64)
    n_ev = np.empty(n, dtype=np.int64)
    punct = np.empty(n)
    halves = np.full((2, n, 3), np.nan) if split_half else None
    if split_half:
        half_of = (np.arange(T) // BLOCK) % 2
        masked = [[s if half_of[t] == h else None for t, s in enumerate(seq)] for h in (0, 1)]
        ev_half = [[i for i, p in enumerate(ev_pos) if half_of[p] == h] for h in (0, 1)]
        ev_pos_h = [[ev_pos[i] for i in idx] for idx in ev_half]
        ev_lab_h = [[ev_lab[i] for i in idx] for idx in ev_half]
    for i, t in enumerate(centres):
        lo, hi = max(0, t - r), min(T - 1, t + r)
        H, S, M, ns, ne = window_values(fc, seq, ev_pos, ev_lab, lo, hi, with_S)
        X[i] = (H, S, M)
        n_sym[i], n_ev[i] = ns, ne
        punct[i] = punct_fraction(doc.tokens[lo:hi + 1])
        if split_half:
            for h in (0, 1):
                Hh, Sh, Mh, _, _ = window_values(fc, masked[h], ev_pos_h[h], ev_lab_h[h], lo, hi, with_S)
                halves[h, i] = (Hh, Sh, Mh)
    out = {'document': doc.name, 'channel': channel, 'r': r, 'edges': edges, 'pos': centres, 'X': X,
           'n_symbols': n_sym, 'n_events': n_ev, 'n_tokens': np.minimum(centres + r, T - 1) - np.maximum(centres - r, 0) + 1,
           'punct_fraction': punct, 'alphabet_size': len(symbols)}
    if split_half:
        out['halves'] = halves
    return out


@dataclass
class SurrogateDoc:
    name: str
    tokens: List[tuple]
    event_positions: List[int]
    event_lemmas: List[str]
    sentence_of_token: np.ndarray

    @property
    def T(self) -> int:
        return len(self.tokens)


def _rebuild(doc, order: np.ndarray, name: str) -> SurrogateDoc:
    lemma_at = dict(zip(doc.event_positions, doc.event_lemmas))
    tokens = [doc.tokens[i] for i in order]
    ev = [(new, lemma_at[old]) for new, old in enumerate(order) if old in lemma_at]
    return SurrogateDoc(name=name, tokens=tokens, event_positions=[p for p, _ in ev],
                        event_lemmas=[l for _, l in ev], sentence_of_token=np.asarray(doc.sentence_of_token)[order])


def surrogate_p0(doc, rng: np.random.Generator) -> SurrogateDoc:
    """P0: token order permuted; each token keeps its POS, event status and lemma."""
    return _rebuild(doc, rng.permutation(len(doc.tokens)), f'{doc.name}|P0')


def surrogate_p1(doc, rng: np.random.Generator) -> SurrogateDoc:
    """P1: sentence order permuted; token order inside each sentence kept."""
    sent = np.asarray(doc.sentence_of_token)
    ids = list(dict.fromkeys(sent.tolist()))
    order = np.concatenate([np.flatnonzero(sent == ids[i]) for i in rng.permutation(len(ids))])
    return _rebuild(doc, order, f'{doc.name}|P1')
