#!/usr/bin/env python3
"""Shared loading for the seam study -- tagging the two documents costs ~31 s, so cache it.

Every seam_* script needs the same three things: the event table of each document, the token POS
sequence (to rebuild the symbol index), and the seam position. This caches them on first use so a
later step does not pay the tagger again.
"""
# Part of a larger module. Only what this paper's results need is kept here; the kept code is unchanged.
import pathlib
import sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
CORE = ROOT / 'takeX' / 'primal_chaos_sq'
for p in (str(CORE), str(CORE.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)
