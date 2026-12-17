#!/usr/bin/env python3
"""The 58 words on which the tagger and the marker disagreed, each read again in its sentence. POST HOC (2026-12-16).

Made by Claude after the score, with the source, the tagger's class and the marker's class in view, so it is not
blind and does not replace the planned score. One reading per case:
  mistake     the tagger's class does not fit the word in its sentence
  borderline  could be counted either way
  convention  grammars or tag sets differ on such words (clause openers, capitalised labels, list numbers)
  tagger      the tagger's class fits, and the marker's does not or fits less well
Words on which the two agreed were not read again, so a mistake shared by both would not show.
The output holds single words, no sentences.

    python trials/wb_tagger_cases.py     # -> results/wb_tagger_cases.csv
"""
import json

import pandas as pd

import prf_common as c

READ = {
    'mistake': 'ADJ>NOUN set|ADJ>PROPN Hopf|CONJ>ADP for|NOUN>ADJ uniform|NOUN>NUM 1.1.7|NOUN>NUM i|NOUN>VERB maps|'
               'NOUN>VERB satisfies|PROPN>NOUN torus|PROPN>NOUN algorithm|VERB>ADJ underlying|VERB>NOUN bound|VERB>NOUN Level-0',
    'borderline': 'ADJ>NOUN tangent|PROPN>ADJ Excess|VERB>ADJ tilted',
    'convention': 'ADJ>ADV most|ADP>ADV out|CONJ>ADP Since|CONJ>ADP If|CONJ>ADV when|CONJ>ADV whenever|CONJ>ADV where|'
                  'OTHER>NUM 1|OTHER>NUM 3|PROPN>NOUN Definition|PROPN>NOUN Problems|PROPN>NOUN Cost|'
                  'PROPN>NOUN Proposition|PROPN>NOUN Functions|PROPN>NOUN Theorem',
    'tagger': 'ADJ>NOUN exterior|ADJ>NOUN disjoint|ADV>ADJ finitely|CONJ>ADP that|CONJ>DET that|CONJ>NOUN and|CONJ>VERB and|'
              'DET>ADP that|DET>CONJ both|NOUN>ADJ polar|NOUN>VERB approximation|PRON>ADV there|PRON>DET There|'
              'PRON>DET that|PRON>DET which|PRON>DET These',
}
READ = {w: k for k, v in READ.items() for w in v.split('|')}

D = c.ROOT / 'trials' / 'tagger_check'
k = pd.read_csv(D / 'key.csv', keep_default_na=False)
a = json.load(open(D / 'tagger_answers_complete.json'))['answers']
k['marker'] = [a[str(i)]['first'] for i in k['item']]
second = [a[str(i)]['second'] for i in k['item']]
b = k[(k.repeat_of == '') & (k.tag != k.marker) & (k.tag != second)]
out = pd.DataFrame({'group': b.group, 'word': b.word, 'tagger': b.tag, 'marker': b.marker,
                    'reading': [READ[f'{r.tag}>{r.marker} {r.word}'] for r in b.itertuples()]})
assert len(out) == 58 and {f'{r.tagger}>{r.marker} {r.word}' for r in out.itertuples()} == set(READ)
out = out.sort_values(['reading', 'tagger', 'marker', 'word', 'group'])
out.to_csv(c.RES / 'wb_tagger_cases.csv', index=False)
print(pd.crosstab(out.reading, out.group, margins=True).to_string())
