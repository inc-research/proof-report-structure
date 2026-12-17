#!/usr/bin/env python3
"""Blind sample for the tagger hand check. Plan: trials/wb_tagger_plan.md.

One word from each paper of the matched pairs, drawn evenly from the segments analysed; words only (no placeholder,
no punctuation, no token without a letter or digit). 10 sets, both papers of a pair in the same set, order shuffled.
24 words from sets 1-5 return in sets 6-10, to measure the marker's own consistency.
The page holds text from the papers, so the output folder is kept out of git. It shows no source and no tag.

    python trials/wb_tagger_sample.py    # -> trials/tagger_check/{marking.html, key.csv}
"""
import hashlib
import html
import json
import re

import numpy as np
import pandas as pd

import prf_common as c
import wb_m_check as w
import wb_shape as sh

SEED, SETS, REPEATS = 20261216, 10, 24
FRENCH = {'hum-match-0151'}
OUT = c.ROOT / 'trials' / 'tagger_check'
rng = np.random.default_rng(SEED)
SEG = pd.read_csv(c.RES / 'prf_segment_table.csv')
SEG = SEG[(SEG.variant == 'ph') & ~SEG.excluded & ~SEG['empty']]
PHRE = re.compile(r'(?<![A-Za-z])([XDC])q(?![A-Za-z])')


def show(s):
    s = html.escape(re.sub(r'\s+', ' ', s))
    return PHRE.sub(lambda m: f'<i class="f">{dict(X="formula", D="displayed formula", C="code")[m[1]]}</i>', s)


def draw(rid):
    with np.load(c.CACHE / f'{rid}-ph.npz', allow_pickle=True) as z:
        s, at, sid, tag = z['surface'].astype(str), z['token_char'], z['sentence_of_token'], z['token_pos'].astype(str)
    g = SEG[SEG.report_id == rid]
    pool = np.concatenate([np.arange(a, b) for a, b in zip(g.tok_lo, g.tok_hi)])
    pool = [i for i in pool if re.search(r'\w', s[i]) and not PHRE.search(s[i])]
    i = int(rng.choice(pool))
    text = c.end.read_text(c.CORPUS / 'docs' / f'{rid}-ph.txt')
    a, b = int(at[i]), int(at[i]) + len(s[i])
    assert text[a:b] == s[i], (rid, text[a:b], s[i])
    near = np.flatnonzero(np.abs(sid - sid[i]) <= 1)
    lo, hi = max(int(at[near[0]]), a - 450), min(int(at[near[-1]]) + len(s[near[-1]]), b + 450)
    while lo > at[near[0]] and not text[lo - 1].isspace():
        lo -= 1
    while hi < len(text) and not text[hi].isspace():
        hi += 1
    return dict(report_id=rid, token=i, word=s[i], tag=tag[i]), f'{show(text[lo:a])}<mark>{show(s[i])}</mark>{show(text[b:hi])}'


def main():
    match, _, c1, _ = w.pairs()
    pairs = [(a, match[a]) for a in c1 if match[a] not in FRENCH]
    rng.shuffle(pairs)
    sets, key = [[] for _ in range(SETS)], []
    for n, p in enumerate(pairs):
        for g, rid in zip(('ai', 'human'), p):
            k, ctx = draw(rid)
            sets[n % SETS].append((k | dict(group=g, pair=n, repeat_of=''), ctx))
    first = [(s, j) for s in range(5) for j in range(len(sets[s]))]
    for n, r in enumerate(rng.choice(len(first), REPEATS, replace=False)):
        k, ctx = sets[first[r][0]][first[r][1]]
        sets[5 + n % 5].append((k | dict(repeat_of=f"{k['report_id']}:{k['token']}"), ctx))
    items = []
    for s in range(SETS):
        for j in rng.permutation(len(sets[s])):
            k, ctx = sets[s][j]
            n = len(items) + 1
            key.append(dict(item=n, set=s + 1) | k)
            items.append(dict(n=n, s=s + 1, t=ctx))
    OUT.mkdir(exist_ok=True)
    (OUT / '.gitignore').write_text('# text from the papers, and the key: not for git\n*\n')
    K = pd.DataFrame(key)
    K.to_csv(OUT / 'key.csv', index=False)
    page = (c.ROOT / 'trials' / 'wb_tagger_page.html').read_text(encoding='utf-8')
    assert page.count('/*ITEMS*/[]') == 1
    (OUT / 'marking.html').write_text(page.replace('/*ITEMS*/[]', json.dumps(items, ensure_ascii=False).replace('</', '<\\/')), encoding='utf-8')
    print(len(items), 'words;', len(pairs), 'pairs;', K.groupby('set').size().tolist(), K[K.repeat_of == ''].group.value_counts().to_dict())
    print('key sha256', hashlib.sha256((OUT / 'key.csv').read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
