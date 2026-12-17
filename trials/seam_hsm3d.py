#!/usr/bin/env python3
"""Seam pair in core-vector space: time x, H y, S z, with M as diamonds coloured by Multiple_M slot.

    python trials/seam_hsm3d.py

  line      the core H/S series (token windowing, POS channel, r = 40), centred moving average over
            SMOOTH tokens (5 strides); the raw series is drawn faintly behind it
  diamonds  one per stride 2r + 1 = 81 tokens (the independent-step grid), sitting on the smoothed
            line; size ~ raw core M at that centre, colour = the Multiple_M slot M_c1..M_c10 (the
            document's top 10 schemas by M_total, sx1_nulls.rank) carrying the most return mass
            (count - 1) in the window [t - r, t + r]; grey = no named slot returns in the window
  plane     the seam (first token where the two documents differ)

Colours are fixed per word across both panels. The words in both documents' top 10 take the eight
categorical hues in the control's rank order; a word in only one document's top 10 is drawn in
ink (filled, then hollow), so it never borrows a hue. Each legend also gives the word's M_c rank in
that document.
Writes figures/seam_hsm3d.png (two panels) and seam_hsm3d_<doc>.png (one per document, larger).
READ-ONLY with respect to takeX/.
"""
# Part of a larger module. Only what this paper's results need is kept here; the kept code is unchanged.
import matplotlib
matplotlib.use('Agg')
INK, MUTED, GRID, SURFACE = '#1f1f1e', '#6b6a63', '#e4e3df', '#fcfcfb'
