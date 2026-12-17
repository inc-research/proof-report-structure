#!/usr/bin/env python3
"""Schema Recurrence Maps of the 13 eligible pairs -> trials/WB_MM_PAIRS_REVIEW.html (for the user).

Eligible (WHITEBOARD.md section 15, D2): both papers in English, from LaTeX, under 5,000 tokens and so
read whole. Pairs are ordered by distance from the median AI-human difference (M, raw Coverage, adjusted
Coverage, in SD units over all 199 pairs); the first is the paper's example. Descriptive: it tests
nothing. Every displayed document value is checked against prf_documents.csv.

    python trials/wb_mm_pairs.py
"""
# Part of a larger module. Only what this paper's results need is kept here; the kept code is unchanged.
import html
import json
import numpy as np
import pandas as pd
import prf_common as c
import prf_readings as pr
import sx1_nulls as sn
import burst_map as bm
KEYS = ['level_M', 'occupancy_mean', 'occupancy_mean_z']
FRENCH = {'hum-match-0151'}
COL = {'ai': '#c2410c', 'hu': '#1d4ed8'}
W, LEFT, RIGHT, ROW, M_H = 1080, 190, 20, 19, 66


def pairs():
    D = pd.read_csv(c.RES / 'prf_documents.csv')
    D = D[(D.variant == 'ph') & (D.genre == 'paper') & ~D.doc_id.str.contains('@')].set_index('report_id')
    S = pd.read_csv(c.RES / 'wb_split.csv')
    S = S[S.c1].reset_index(drop=True)
    a, h = (D.loc[S[k], KEYS].to_numpy(float) for k in ('ai', 'match'))
    d = (a - h) / np.sqrt((a.var(0, ddof=1) + h.var(0, ddof=1)) / 2)
    S['dist'] = np.sqrt(((d - np.median(d, 0)) ** 2).sum(1))
    ok = [D.route[x] == D.route[y] == 'latex' and max(D.T_ph[x], D.T_ph[y]) < 5000 and y not in FRENCH
          for x, y in zip(S.ai, S.match)]
    return S[ok].sort_values(['dist', 'ai']).reset_index(drop=True), D


def context(surface, p, k=11):
    s = ' '.join(str(x) for x in surface[max(0, p - k):p]), str(surface[p]), ' '.join(str(x) for x in surface[p + 1:p + 1 + k])
    return [x.replace(' ,', ',').replace(' .', '.').replace(' )', ')').replace('( ', '(') for x in s]


def document(rid, man, D):
    g = pr.doc_arrays(man.loc[rid])
    T = len(g['surface'])
    sl = pr.as_slice(pr.segment_view(g, 0, T, rid))
    rk = sn.rank(sl)
    scored = [r[0] for r in rk]
    inst = sn.instances(sl.event_positions, sl.event_lemmas, scored)
    obs = sn.reading_vector(sl.event_positions, sl.event_lemmas, T, scored, scored[:10])[0]
    with np.load(c.ROOT / 'trials/cache/wb_windows' / f'{rid}-ph.npz') as z:
        M = z['X'][:, 2]
    row = D.loc[rid]
    assert abs(np.nanmean(M) - row.level_M) < 1e-9 and len(M) == T - 80, rid
    for k in ('occupancy_mean', 'burst_share'):
        assert abs(obs[('cloud', k)] - row[k]) < 1e-9, (rid, k)
    words = []
    for l, total, share, count, active in rk[:10]:
        p = [int(x) for x in inst[l]]
        runs = [[int(a), int(b), int(n)] for a, b, n in bm.bursts(p, T)]
        words.append({'w': l, 'p': p, 'share': share, 'cover': active / len(M), 'runs': runs,
                      'clustered': sum(r[2] for r in runs) / len(p), 'ctx': [context(g['surface'], x) for x in p]})
    seen, first, again = set(), [], []
    for p, l in zip(sl.event_positions, sl.event_lemmas):
        (again if l in seen else first).append(int(p))
        seen.add(l)
    return {'id': rid, 'title': man.loc[rid].title, 'T': T, 'M': M, 'words': words, 'first': first,
            'again': again, 'row': row}


def panel(d, side, span):
    col, X = COL[side], lambda p: LEFT + p / span * (W - LEFT - RIGHT)
    top = M_H + 26
    H = top + 12 * ROW + 34
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Schema Recurrence Map of {d["id"]}">']
    for t in range(0, int(span) + 1, 500):
        s.append(f'<line class="grid" x1="{X(t):.1f}" x2="{X(t):.1f}" y1="8" y2="{H - 24}"/>'
                 f'<text x="{X(t):.1f}" y="{H - 8}" text-anchor="middle">{t:,}</text>')
    Y = lambda v: 8 + M_H * (1 - min(v, 0.6) / 0.6)
    s.append(f'<text x="{LEFT - 10}" y="{8 + M_H / 2}" text-anchor="end">M per window, 0 to 0.6</text>')
    s.append(f'<line class="axis" x1="{LEFT}" x2="{X(d["T"]):.1f}" y1="{Y(0):.1f}" y2="{Y(0):.1f}"/>')
    pts, pen = [], 'M'
    for i in range(0, len(d['M']), 4):
        v = d['M'][i]
        if np.isfinite(v):
            pts.append(f'{pen}{X(i + 40):.1f},{Y(v):.1f}')
            pen = 'L'
        else:
            pen = 'M'
    s.append(f'<path d="{"".join(pts)}" fill="none" stroke="{col}" stroke-width="1.6"/>')
    for k, (name, ps) in enumerate((('first uses, all schemas', d['first']), ('repeat uses, all schemas', d['again']))):
        y = top + k * ROW
        s.append(f'<text x="{LEFT - 10}" y="{y + 13}" text-anchor="end">{name}</text>')
        s.append(f'<path d="{"".join(f"M{X(p):.1f},{y + 3}v12" for p in ps)}" stroke="#737373" stroke-width=".8"/>')
    for k, w in enumerate(d['words']):
        y = top + (k + 2) * ROW + 6
        s.append(f'<text class="w" x="{LEFT - 10}" y="{y + 13}" text-anchor="end">{html.escape(w["w"])} ×{len(w["p"])}</text>')
        s.append(f'<line class="grid" x1="{LEFT}" x2="{X(d["T"]):.1f}" y1="{y + 9}" y2="{y + 9}"/>')
        for a, b, n in w['runs']:
            s.append(f'<rect x="{X(a) - 2:.1f}" y="{y + 1}" width="{X(b) - X(a) + 4:.1f}" height="16" rx="3" fill="{col}" opacity=".2"/>')
        for j, p in enumerate(w['p']):
            s.append(f'<rect x="{X(p) - 1:.1f}" y="{y + 2}" width="2" height="14" fill="{col}"/>')
            if j == 0:
                s.append(f'<circle cx="{X(p):.1f}" cy="{y + 9}" r="4" fill="#fff" stroke="{col}" stroke-width="2"/>')
            tip = html.escape(json.dumps([w['w'], j + 1, len(w['p']), p, *w['ctx'][j]]), quote=True)
            s.append(f'<rect class="hit" x="{X(p) - 5:.1f}" y="{y}" width="10" height="18" data-t="{tip}"/>')
    s.append(f'<line class="end" x1="{X(d["T"]):.1f}" x2="{X(d["T"]):.1f}" y1="8" y2="{H - 24}"/>')
    return ''.join(s) + '</svg>'
