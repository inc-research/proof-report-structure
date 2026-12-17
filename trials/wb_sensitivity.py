#!/usr/bin/env python3
"""WB Amendment 4.10 -- POST-HOC sensitivity to the two non-English human papers.

What this does: recomputes B0 and K4 (d on C1 and C2, both halves) and the trimming ledger with
  and without hum-match-0151 and hum-pred-0275.
Why: both papers are French, read by an English tagger, and the first is
  in the reference field. It gives no new pass or fail and replaces nothing from W4 or W5.

    ../.venv/bin/python wb_sensitivity.py

Check: the "as run" arm must reproduce the d columns of wb_screen.csv and wb_confirm.csv first.
Outputs: results/wb_sensitivity.csv, results/wb_trim_sensitivity.csv.
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd

import wb_confirm as wc
import wb_core as wb
import wb_screen as ws
import wb_trim as wt

RES = ws.RES
WIN = wc.WIN
DROP = {'hum-match-0151', 'hum-pred-0275'}


def light_ref(means):
    M = np.vstack(means)
    return SimpleNamespace(means=M, mu=M.mean(0), sd=M.std(0, ddof=1))


def arm(S, field, docs, M, drop):
    """{(half, contrast): (d, n, share of pairs with AI lower)} over the 7 scores."""
    out = {}
    for half in 'AB':
        C1, C2 = [], []
        for r in S[S.half == half].itertuples():
            preds = [x for x in r.preds.split('|') if x]
            own = {r.match, *preds} if half == 'A' else set()
            ref = light_ref([M[f] for f in field if f not in own and f not in drop])
            sc = lambda x: np.array([wc.b0k4(docs[x], ref)[k] for k in WIN])     # noqa: E731
            a = sc(r.ai)
            if r.match and r.match not in drop:
                C1.append((a, sc(r.match)))
            ps = [x for x in preds if x not in drop]
            if ps:
                C2.append((a, np.mean([sc(x) for x in ps], axis=0)))
        for name, L in (('C1', C1), ('C2', C2)):
            A, H = (np.array(v) for v in zip(*L))
            out[half, name] = (ws.stat_d(A, H), len(L), np.mean(A < H, axis=0))
    return out


def main():
    S = pd.read_csv(RES / 'wb_split.csv', keep_default_na=False)
    F = pd.read_csv(RES / 'wb_field.csv')
    field = sorted(F[F.in_field].human)
    need = set(field) | set(S.ai) | {x for r in S.itertuples() for x in [r.match, *r.preds.split('|')]
                                     if x}
    docs = {}
    for x in sorted(need):                              # b0k4 needs only the windows and segments
        d = ws.load_doc(x, 'ph')
        docs[x] = {'id': x, 'X': d['X'], 'seg': d['seg']}
    M = {x: wb.seg_means(d) for x, d in docs.items()}
    run, without = arm(S, field, docs, M, set()), arm(S, field, docs, M, DROP)

    scr = pd.read_csv(RES / 'wb_screen.csv').set_index('score').loc[WIN]
    con = pd.read_csv(RES / 'wb_confirm.csv').set_index('score').loc[WIN]
    for key, ref in ((('A', 'C1'), scr.d_c1), (('B', 'C1'), con.d_B), (('B', 'C2'), con.d_c2_B)):
        err = np.abs(run[key][0] - ref.to_numpy()).max()
        assert err < 1e-9, (key, err)
        print(f'as-run arm reproduces {key}: max diff {err:.1e}')
    rows = [{'half': h, 'contrast': c, 'score': k, 'n_run': run[h, c][1], 'd_run': run[h, c][0][j],
             'ai_lower_run': run[h, c][2][j], 'n_without': without[h, c][1],
             'd_without': without[h, c][0][j], 'ai_lower_without': without[h, c][2][j]}
            for h, c in run for j, k in enumerate(WIN)]
    R = pd.DataFrame(rows)
    R.to_csv(RES / 'wb_sensitivity.csv', index=False)
    print(R.round(3).to_string())

    D, match, pred, ai, fld, d_pub, claim = wt.load()
    base = wt.ledger(D, match, pred, ai, fld, d_pub, claim)
    m2 = {a: h for a, h in match.items() if h not in DROP}
    L = wt.ledger(D, m2, pred, ai, [f for f in fld if f not in DROP], d_pub, claim)
    assert (L.n_pairs == 97).all() and (L.n_human == 273).all()
    L['status_run'] = base.status
    L['changed'] = L.status != base.status
    L.to_csv(RES / 'wb_trim_sensitivity.csv', index=False)
    print(L[['reading', 'd_halfA', 'ci90_lo', 'ci90_hi', 'nearest', 'rho_ai', 'rho_human',
             'status', 'status_run', 'changed']].round(3).to_string())


if __name__ == '__main__':
    main()
