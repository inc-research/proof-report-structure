#!/usr/bin/env python3
"""Do the gaps on H, S and M depend on Anthropic's four reports? For the Disclosure in the academic paper.

Post hoc, descriptive (2026-12-15). Changes no stored result. Effect sizes as in prf_contrasts.

    python trials/wb_disclosure_check.py     # -> results/wb_disclosure_check.csv
"""
import numpy as np
import pandas as pd

import prf_common as c
import prf_contrasts as pc
import wb_m_check as w

match, pp, c1, c2 = w.pairs()
lab = pd.read_csv(c.RES / 'wb_paper_list.csv').set_index('id').lab
rows = []
for con, ids in (('C1', c1), ('C2', c2)):
    for which, use in (('all', ids), ('without_anthropic', [a for a in ids if lab[a] != 'anthropic'])):
        for k in ('level_H', 'level_S', 'level_M'):
            A = w.D.loc[use, k].to_numpy(float)
            H = np.array([np.nanmean(w.D.loc[[match[a]] if con == 'C1' else pp[a], k].to_numpy(float)) for a in use])
            rows.append(dict(contrast=con, reports=which, pairs=len(use), reading=k,
                             d=float(np.ravel(pc._stat(A[None], H[None])[0])[0]), share_lower=float(np.mean(A < H))))
R = pd.DataFrame(rows)
R.to_csv(c.RES / 'wb_disclosure_check.csv', index=False)
print(R.round(3).to_string(index=False))
