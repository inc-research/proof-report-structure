#!/usr/bin/env python3
"""How closely does H track the number of arrangements a window's composition allows?

Descriptive check for WHITEBOARD.md section 14 (2026-12-14, post hoc, not a test). A window with
word-class counts c_1..c_d (n in all) shares its composition with exactly n! / prod(c_i!) sequences.
The asymptotic value of log2 of that count is n * H. This compares the two on PRF's stride windows
(r = 40, variant ph) for the 199 C1 pairs. Reads trials/cache/wb_windows; runs no new tagging.

    python trials/wb_type_count.py     # -> trials/results/wb_type_count.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

ROOT = Path(__file__).resolve().parent
lg = lambda a: gammaln(a + 1) / np.log(2)                                     # noqa: E731


def doc(rid):
    with np.load(ROOT / 'cache' / 'wb_windows' / f'{rid}-ph.npz') as z:
        c = z['pos_counts'].astype(float)
    n = c.sum(1)
    c, n = c[n > 0], n[n > 0]
    p = c / n[:, None]
    H = -(p * np.log2(np.where(p > 0, p, 1))).sum(1)
    bits = lg(n) - lg(c).sum(1)
    assert (bits <= n * H + 1e-9).all()                # the upper bound 2^(nH) holds exactly
    return {'n': n.mean(), 'H': H.mean(), 'exact_per_symbol': (bits / n).mean(),
            'exact_bits': bits.mean(), 'r_within': np.corrcoef(H, bits / n)[0, 1]}


def main():
    P = pd.read_csv(ROOT / 'results' / 'wb_split.csv')
    P = P[P.c1]
    assert len(P) == 199
    a = pd.DataFrame([doc(r) for r in P.ai])
    b = pd.DataFrame([doc(r) for r in P.match])
    d = a - b
    out = pd.DataFrame({'ai_median': a.median(), 'human_median': b.median(),
                        'median_paired_diff': d.median(), 'share_ai_lower': (d < 0).mean()})
    out.to_csv(ROOT / 'results' / 'wb_type_count.csv', index_label='quantity')
    print(out.round(4).to_string())


if __name__ == '__main__':
    main()
