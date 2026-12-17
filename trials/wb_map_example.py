#!/usr/bin/env python3
"""The two papers of Figure 3, as numbers and schema names only -> results/wb_map_example.json.

Positions, clusters and M per window, with none of the papers' sentences, so that the paper can be built without the
papers' text. The pair is the first one by the rule in wb_mm_pairs.pairs(). Needs the caches made by prf_tag.py and
wb_windows.py.

    python trials/wb_map_example.py
"""
import json

import prf_common as c
import wb_mm_pairs as mm

P, D = mm.pairs()
man = c.manifest()
man = man[(man.variant == 'ph') & ~man.doc_id.str.contains('@')].set_index('report_id', drop=False)
out = {}
for side in ('ai', 'match'):
    d = mm.document(P.loc[0, side], man, D)
    out[side] = {k: d[k] for k in ('id', 'title', 'T', 'first', 'again')} | {
        'M': [float(x) for x in d['M']], 'words': [{k: v for k, v in w.items() if k != 'ctx'} for w in d['words']]}
p = c.RES / 'wb_map_example.json'
p.write_text(json.dumps(out, ensure_ascii=False, default=lambda x: x.item()))
print(p.name, f'{p.stat().st_size / 1e3:.0f} kB', out['ai']['id'], out['match']['id'])
