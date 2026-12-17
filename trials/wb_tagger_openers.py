#!/usr/bin/env python3
"""How many tagger errors in the hand check are clause-opening words, and how formula placeholders are tagged.

POST HOC (2026-12-16), after scoring. Changes neither the marks nor the score. "since", "if", "when", "whenever" and
"where" are conjunctions in our marking guide; the marker chose adposition or adverb, the tagger conjunction.

    python trials/wb_tagger_openers.py    # -> results/wb_tagger_openers.csv
"""
import json

import numpy as np
import pandas as pd

import prf_common as c
import wb_m_check as w
import wb_shape as sh

OPENERS = {'since', 'if', 'when', 'whenever', 'where'}
D = c.ROOT / 'trials' / 'tagger_check'
K = pd.read_csv(D / 'key.csv', keep_default_na=False)
A = json.loads((D / 'tagger_answers_complete.json').read_text())['answers']
K = K[K.repeat_of == '']
K['first'], K['second'] = ([A[str(n)][f] for n in K['item']] for f in ('first', 'second'))
bad = K[(K.tag != K['first']) & (K.tag != K.second)]
op = bad[bad.word.str.lower().isin(OPENERS) & (bad.tag == 'CONJ') & bad['first'].isin(['ADP', 'ADV'])]
match, _, c1, _ = w.pairs()
rows = []
for g, ids in (('ai', c1), ('human', [match[a] for a in c1])):
    tags = []
    for r in ids:
        with np.load(c.CACHE / f'{r}-ph.npz', allow_pickle=True) as z:
            tags.append(z['token_pos'].astype(str)[np.isin(z['surface'].astype(str), list(sh.PH))])
    tags = np.concatenate(tags)
    rows.append(dict(group=g, errors=int((bad.group == g).sum()), clause_openers=int((op.group == g).sum()),
                     placeholders=len(tags), placeholder_propn=(tags == 'PROPN').mean()))
R = pd.DataFrame(rows)
R.to_csv(c.RES / 'wb_tagger_openers.csv', index=False)
print(R.to_string(index=False))
