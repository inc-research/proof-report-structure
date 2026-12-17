#!/usr/bin/env python3
"""Recurrence quantities and trajectory geometry on the four pilot texts.

    .venv/bin/python prototype/recurrence.py [--run closeout_v01] [--draws 200]

Implements prototype_phase/prototype_spec_recurrence.md §3-§5 and the §6.7
shuffle null, and writes, under prototype/:

    fixtures.md       the §6.0 fixture results (they run first; if any fails,
                      nothing else is computed)
    windows.csv       one row per (document, J, h, window), §3 sweep
    geometry.csv      §5 trajectory geometry at the default settings
    shuffle_null.csv  §6.7, default settings only

Standalone. It reads from gs_core and gs_core_stage1 and changes neither, and
nothing in gs_core imports it. No occurrence threshold is applied (§3.1):
every schema event counts, singletons included.

Interpretations the spec leaves open, all recorded in report.md:
  * tau = t / (T - 1) over all T tokens, so every token lies in [0, 1].
  * Window membership |tau - tau_j| <= h is decided in exact rational
    arithmetic, so no token sits on a floating-point boundary.
  * 'Excluding l itself' excludes every token whose lemma is l, not only
    the occurrence at the centre.
  * Near a document edge, an occurrence with fewer than k in-alphabet symbols
    on one side takes the shortfall from the other side, so every
    neighbourhood holds exactly 2k symbols (operator decision; the spec says
    k per side).
  * Occurrences are window-local (§10 Q1); neighbourhoods reach outside the
    window into the whole document.
"""
# Part of a larger module. Only what this paper's results need is kept here; the kept code is unchanged.
import pathlib
import sys
from collections import Counter
from typing import Sequence
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
NAN = float('nan')


def gini(values: Sequence[int]) -> float:
    """Gini coefficient, as gs_core_stage2.gini_coefficient: 0 uniform, 1 concentrated."""
    arr = sorted(values)
    n, total = len(arr), sum(arr)
    if n == 0 or total == 0:
        return NAN
    weighted = sum(i * x for i, x in enumerate(arr, start=1))
    return (2 * weighted) / (n * total) - (n + 1) / n


def return_stats(counts: Counter) -> dict:
    """§4.1-§4.2 over one set of lemma occurrence counts n_l >= 1."""
    N = sum(counts.values())
    V = len(counts)
    excess = [n - 1 for n in counts.values() if n >= 2]
    out = {
        'n_events': N,
        'n_distinct_lemmas': V,
        'n_returning_lemmas': len(excess),
        'return_mass': (N - V) / N if N else NAN,
        'return_mass_identity': 1 - (V / N) if N else NAN,
        'return_top_share': max(excess) / sum(excess) if excess else NAN,
        'return_gini': gini(excess) if excess else NAN,
    }
    return out
