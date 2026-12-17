#!/usr/bin/env python3
"""Score the tagger hand check as fixed in trials/wb_tagger_plan.md. Run only when marking has ended.

    python trials/wb_tagger_score.py ANSWERS.json     # -> results/wb_tagger_check.csv
    python trials/wb_tagger_score.py --test           # made-up answers with known error rates; writes nothing
"""
import json
import sys

import numpy as np
import pandas as pd

import prf_common as c

CLASSES = ('NOUN', 'PROPN', 'VERB', 'ADJ', 'ADV', 'DET', 'PRON', 'ADP', 'CONJ', 'NUM', 'OTHER')


def score(key, ans, seed=20261216):
    k = key.copy()
    k['first'] = [ans.get(str(n), {}).get('first', '') for n in k['item']]
    k['second'] = [ans.get(str(n), {}).get('second', '') for n in k['item']]
    whole = [s for s, g in k.groupby('set') if (g['first'] != '').all()]
    if len(whole) < 5:
        raise SystemExit(f'{len(whole)} whole sets marked; the plan needs at least 5')
    k = k[k['set'].isin(whole)]
    k['wrong'] = np.where(k['first'] == 'SKIP', np.nan, (k.tag != k['first']) & (k.tag != k.second))
    k['wrong_first'] = np.where(k['first'] == 'SKIP', np.nan, k.tag != k['first'])
    m = k[k.repeat_of == '']
    out = [('sets', len(whole)), ('words', len(m)), ('cannot_judge', int((m['first'] == 'SKIP').sum()))]
    rng = np.random.default_rng(seed)
    for col in ('wrong', 'wrong_first'):
        P = m.pivot(index='pair', columns='group', values=col)[['ai', 'human']].to_numpy(float)
        B = np.nanmean(P[rng.integers(len(P), size=(5000, len(P)))], 1)
        e = np.nanmean(P, 0)
        lo, hi = np.percentile(B[:, 1] - B[:, 0], [2.5, 97.5])
        out += [(f'{col}_ai', e[0]), (f'{col}_human', e[1]), (f'{col}_extra', e[1] - e[0]), (f'{col}_extra_lo', lo), (f'{col}_extra_hi', hi)]
    hi = dict(out)['wrong_extra_hi']
    out.append(('verdict', 'does not account for the differences' if hi < .10 else 'report as a limit' if hi < .30 else 'reopen S'))
    orig = m.assign(w=m.report_id + ':' + m.token.astype(str)).set_index('w')['first']
    r = k[k.repeat_of != '']
    r = r[r.repeat_of.isin(orig.index)]
    out.append(('repeats', len(r)))
    out.append(('repeats_same', int((r['first'].to_numpy() == orig[r.repeat_of].to_numpy()).sum())))
    bad = m[m.wrong == 1]
    for (g, t, f), n in bad.groupby(['group', 'tag', 'first']).size().sort_values(ascending=False).items():
        out.append((f'{g}: tagger {t}, marker {f}', n))
    return pd.DataFrame(out, columns=['quantity', 'value'])


def test():
    key = pd.read_csv(c.ROOT / 'trials' / 'tagger_check' / 'key.csv', keep_default_na=False)
    for ea, eh in ((.05, .05), (.05, .45), (0, 0)):
        rng = np.random.default_rng(1)
        ans, seen = {}, {}
        for r in key.itertuples():
            w = f'{r.report_id}:{r.token}'
            if w not in seen:
                tag = r.tag if r.tag in CLASSES else 'OTHER'
                wrong = rng.random() < (ea if r.group == 'ai' else eh)
                seen[w] = rng.choice([x for x in CLASSES if x != tag]) if wrong else tag
            ans[str(r.item)] = {'first': str(seen[w]), 'second': ''}
        v = score(key, ans).set_index('quantity').value
        print(ea, eh, {q: (round(v[q], 3) if isinstance(v[q], float) else v[q]) for q in ('wrong_ai', 'wrong_human', 'wrong_extra_lo', 'wrong_extra_hi', 'verdict', 'repeats_same')})
        assert v['repeats_same'] == 24 and v['wrong_extra_lo'] <= eh - ea + .02 and v['wrong_extra_hi'] >= eh - ea - .02
        half = {n: a for n, a in ans.items() if int(n) <= 230}
        assert score(key, half).set_index('quantity').value['sets'] == 5
    print('test passed')


if __name__ == '__main__':
    if sys.argv[1:] == ['--test']:
        test()
    else:
        R = score(pd.read_csv(c.ROOT / 'trials' / 'tagger_check' / 'key.csv', keep_default_na=False), json.load(open(sys.argv[1]))['answers'])
        R.to_csv(c.RES / 'wb_tagger_check.csv', index=False)
        print(R.to_string(index=False))
