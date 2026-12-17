#!/usr/bin/env python3
"""T1c -- the relational frames R2 and R3.

    python trials/t1c_relational.py [--draws 2000] [--state-draws 200]

MULTIPLE_M.md section 6.3. R1 (T1b) described each schema on its own. These describe the schemas
against each other and against the state vector.

  R2  between words. For the ordered pair (a, b), the CROSS NEAREST-NEIGHBOUR RATIO: the mean
      distance from each instance of a to the closest instance of b, over T / (2|b|), the distance
      expected if b were spread uniformly. Below 1 the two schemas attract, above 1 they keep
      away. Symmetrised over the two directions, so it is a property of the pair. Ten slots give
      45 pairs.

  R3  against the state vector. H, S and M at the windows where each slot's instances land,
      standardised within the document. Ten slots give 30 readings.

Both are indexed by M rank, not by word, so pair (i, j) means the same role in every document and
the descriptor is fixed-length whatever the vocabulary (section 3.3).

DRAW COUNTS DIFFER, and the reason is structural. R2 needs only event positions, which regenerate
from the seed recipe, so it runs at 2,000 draws. R3 needs each draw's H and S series, and step C
cached exactly 200 of those, so it is capped there. The empirical p floor is 1/2001 for R2 and
1/201 for R3.

A GATE RUNS FIRST. The trial's stated failure mode is that the cross-NN ratio may be biased by the
target schema's count; normalising by the uniform expectation handles that to first order but the
residual has to be measured, not assumed. `--gate-only` runs just that check.

READ-ONLY with respect to takeX/. Every output lands in trials/results.
"""
# Part of a larger module. Only what this paper's results need is kept here; the kept code is unchanged.
import pathlib
import sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
CORE = ROOT / 'takeX' / 'primal_chaos_sq'
sys.path.insert(0, str(CORE))


def _nn_mean(A, B):
    """Mean distance from each point of A to the nearest point of B."""
    idx = np.searchsorted(B, A)
    left = np.where(idx > 0, A - B[np.clip(idx - 1, 0, len(B) - 1)], np.inf)
    right = np.where(idx < len(B), B[np.clip(idx, 0, len(B) - 1)] - A, np.inf)
    return float(np.minimum(left, right).mean())


def cross_nn(A, B, T):
    """One direction: observed mean NN distance over the uniform expectation T / (2|B|)."""
    A, B = np.sort(np.asarray(A, float)), np.sort(np.asarray(B, float))
    if len(A) == 0 or len(B) == 0:
        return np.nan
    return _nn_mean(A, B) / (T / (2 * len(B)))


def pair_ratio(A, B, T):
    """Symmetrised, so the value belongs to the pair rather than to an arbitrary direction."""
    ab, ba = cross_nn(A, B, T), cross_nn(B, A, T)
    return np.nan if not (np.isfinite(ab) and np.isfinite(ba)) else 0.5 * (ab + ba)


def instances(positions, lemmas, words):
    pos = np.asarray(positions)
    out = {w: [] for w in words}
    for p, l in zip(pos, lemmas):
        if l in out:
            out[l].append(p)
    return {w: np.sort(np.asarray(v, float)) for w, v in out.items()}
