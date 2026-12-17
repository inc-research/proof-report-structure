#!/usr/bin/env python3
"""Match list and synthetic power for the lab pilot (trials/wb_lab_prestated.md).

Reads only metadata: lab, discipline, word count, family, title. It opens no reading, so the list can
be fixed before anything is computed. Each Google and Anthropic paper gets K = 2 OpenAI papers from
its discipline (theoretical computer science where OpenAI has none), by the assignment that minimises
the summed |log length ratio|, without reuse inside a lab. The two labs are matched separately.

    python trials/wb_lab_match.py     # -> results/wb_lab_match.csv, wb_lab_power.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent
K, SEED, NEAREST = 2, 20261214, 'Theoretical computer science'


def match():
    m = pd.read_csv(ROOT.parent / 'prove/corpus_proofs/manifest.csv', low_memory=False)
    m = m[(m.variant == 'ph') & (m.genre == 'paper') & ~m.doc_id.str.contains('@')].set_index('report_id')
    s = pd.read_csv(ROOT / 'results/wb_split.csv')
    s = s[s.c1].sort_values('ai').reset_index(drop=True)
    s['words'], s['family'] = m.n_words.reindex(s.ai).values, m.family.reindex(s.ai).values
    o = s[s.ai.str.startswith('oai')].reset_index(drop=True)
    rows = []
    for lab in ('goo', 'ant'):
        g = s[s.ai.str.startswith(lab)]
        g = g.loc[g.index.repeat(K)].reset_index(drop=True)
        strict = g.discipline.isin(set(o.discipline))
        disc = g.discipline.where(strict, NEAREST)
        C = np.abs(np.log(g.words.to_numpy(float)[:, None] / o.words.to_numpy(float)))
        C[disc.to_numpy()[:, None] != o.discipline.to_numpy()] = 1e6
        i, j = linear_sum_assignment(C)
        assert C[i, j].max() < 1e6 and len(set(j)) == len(j)
        for a, b in zip(i, j):
            rows.append({'paper': g.ai[a], 'paper_human': g.match[a], 'discipline': g.discipline[a],
                         'strict_discipline': bool(strict[a]), 'words': int(g.words[a]),
                         'openai': o.ai[b], 'openai_human': o.match[b], 'openai_words': int(o.words[b]),
                         'openai_family': o.family[b], 'length_ratio': round(float(np.exp(C[a, b])), 2)})
    return pd.DataFrame(rows).sort_values(['paper', 'openai']).reset_index(drop=True)


def power(n=10, reps=2000, draws=1000):
    """Section 5.2's test on synthetic normals: a shift on one of three independent readings."""
    rng, out = np.random.default_rng(SEED), []
    for k in (1, 2, 3):
        for d in (0, 1, 1.5, 2):
            hit = 0
            for _ in range(reps):
                z = rng.normal(size=(n, k + 1, 3))
                z[:, 0, 0] += d
                c = z - (z.sum(1, keepdims=True) - z) / k
                idx = rng.integers(0, k + 1, (draws, n))
                null = np.abs(c[np.arange(n), idx].mean(1)).max(1)
                obs = np.abs(c[:, 0].mean(0))
                p = (1 + (null[:, None] >= obs - 1e-12).sum(0)) / (draws + 1)
                hit += (p.min() if d == 0 else p[0]) < 0.05
            out.append({'openai_per_paper': k, 'shift_sd': d, 'reject_share': hit / reps})
    return pd.DataFrame(out)


if __name__ == '__main__':
    M = match()
    M.to_csv(ROOT / 'results/wb_lab_match.csv', index=False)
    print(M.to_string())
    print('OpenAI papers', M.openai.nunique(), 'human papers', len({*M.paper_human, *M.openai_human}))
    P = power()
    P.to_csv(ROOT / 'results/wb_lab_power.csv', index=False)
    print(P.to_string())
