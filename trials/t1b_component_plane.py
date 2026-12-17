#!/usr/bin/env python3
"""T1b -- the per-component occupancy/stack plane, and the named-slot view.

    python trials/t1b_component_plane.py [--draws 2000]

MULTIPLE_M.md section B0. The breadth x depth split of section 4 holds one level down. For an
origin word l over W windows, with A_l the windows in which it is RETURNING (present twice or more):

    occupancy  O_l = A_l / W                          over how much of the document it is live
    stack      S_l = mean c_l,t over active windows   how deep it piles up when it is live
    excess     E_l = mean (c_l,t - 1)/N_t over active windows

    M_total_l = W * O_l * E_l                         exact, by the same argument as section 4

So each word gets a two-coordinate signature. A word used steadily throughout scores high occupancy
and low stack; a word introduced once and hammered in a single passage scores the reverse. Both can
carry the same M_total -- which is why M_total alone ranked the words as a frequency list.

Slots are indexed by M rank, not by word: M_c1 is always this document's heaviest schema. That is
what makes the descriptor fixed-length and vocabulary-free (MULTIPLE_M section 3.3), and it is what
T0 needs in order to compare documents that share no vocabulary.

READ-ONLY with respect to takeX/. Every output lands in trials/results and trials/figures.
"""
# Part of a larger module. Only what this paper's results need is kept here; the kept code is unchanged.
import bisect
import pathlib
import sys
from collections import Counter
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
CORE = ROOT / 'takeX' / 'primal_chaos_sq'
sys.path.insert(0, str(CORE))
import m_origins as mo             # noqa: E402


def component_plane(positions, lemmas, T, r, words):
    """Occupancy, stack and excess for each named word, in one sweep of the windows."""
    pos = np.asarray(positions)
    ctr = mo.centres(T, r)
    W = len(ctr)
    keep = set(words)
    active = {w: 0 for w in words}
    stack = {w: 0 for w in words}
    excess = {w: 0.0 for w in words}
    for t in ctr:
        i0, i1 = bisect.bisect_left(pos, t - r), bisect.bisect_right(pos, t + r)
        c = Counter(lemmas[i0:i1])
        N = sum(c.values())
        if not N:
            continue
        # only the returning schemas contribute, and there are few of them per window
        for w, k in c.items():
            if k >= 2 and w in keep:
                active[w] += 1
                stack[w] += k
                excess[w] += (k - 1) / N
    out = {}
    for w in words:
        A = active[w]
        out[w] = {'occupancy': A / W,
                  'stack': stack[w] / A if A else np.nan,
                  'excess': excess[w] / A if A else np.nan,
                  'M_total': excess[w],
                  'active_windows': A, 'windows': W}
    return out
