#!/usr/bin/env python3
"""WB fixtures F1-F10 (trials/wb_prestated.md section 9): gates on synthetic window series.

What this checks: that the WB instrument (wb_core.py) behaves as stated before it touches a real
  reading. That covers the null rate, power for planted differences, leave-own-pair-out, the
  split, the K7 and K8 estimators, determinism, and the frozen core.
Why: a freeze condition of wb_prestated.md. The F3/F4 power table also feeds standard S2(b).

    ../.venv/bin/python wb_fixtures.py [--reps-null 200] [--reps 100] [--swaps 2000]

Generative model (section 9). Each synthetic paper has 1-2 segments of 1,215 windows (15 stride
points each). Each axis is an AR(1) series, phi = 0.9 at the window step, around a paper mean
drawn per group:
  H ~ 3.00, S ~ 1.10, M ~ 0.18; between-paper SD tau = (0.04, 0.08, 0.03); window SD
  sigma = (0.15, 0.25, 0.09); 2% of M windows are NaN (no event).
POS counts at stride windows: 70-81 symbols, drawn from a slowly drifting 11-tag distribution.
A battery has 100 C1 pairs and a separate reference field of 60 human papers (a frozen Ref, so
no paired paper is in the field). The real run uses 5,000 swaps; the fixtures use 2,000.

Outputs: trials/wb_fixtures.md (gate table) and trials/results/wb_fixture_power.csv.
"""
# Part of a larger module. Only what this paper's results need is kept here; the kept code is unchanged,
# except that check F10 (our unpublished modules are untouched) is left out.
import argparse
import sys
import time
import numpy as np
import pandas as pd
import wb_core as wb
ROOT = wb.gc.ROOT
MEAN = np.array([3.00, 1.10, 0.18])
TAU = np.array([0.04, 0.08, 0.03])
SIGMA = np.array([0.15, 0.25, 0.09])
PHI = 0.9
SEG_WIN = 1215
N_PAIRS = 100
N_FIELD = 60
P0 = np.array([.24, .04, .13, .09, .04, .11, .04, .12, .05, .05, .09])


def ar1(rng, n, sd, phi=PHI):
    e = np.empty(n)
    e[0] = rng.normal(0, sd)
    s = sd * np.sqrt(1 - phi ** 2)
    eps = rng.normal(0, s, n)
    for t in range(1, n):
        e[t] = phi * e[t - 1] + eps[t]
    return e


def make_doc(name, rng, shift=np.zeros(3), noise_scale=np.ones(3), regime_axis=None):
    mean = MEAN + rng.normal(0, TAU) + shift
    n_seg = int(rng.integers(1, 3))
    Xs, segs, strides, counts = [], [], [], []
    n0 = 0
    for s in range(n_seg):
        X = np.empty((SEG_WIN, 3))
        for j in range(3):
            sd = SIGMA[j] * noise_scale[j]
            if regime_axis == j:
                delta = 0.8 * sd
                e = ar1(rng, SEG_WIN, np.sqrt(sd ** 2 - delta ** 2))
                state = np.empty(SEG_WIN)
                cur = 1.0 if rng.random() < 0.5 else -1.0
                flips = rng.random(SEG_WIN) < 0.01
                for t in range(SEG_WIN):
                    cur = -cur if flips[t] else cur
                    state[t] = cur
                X[:, j] = mean[j] + e + delta * state
            else:
                X[:, j] = mean[j] + ar1(rng, SEG_WIN, sd)
        X[:, 2] = np.clip(X[:, 2], 0, None)
        X[rng.random(SEG_WIN) < 0.02, 2] = np.nan
        k = np.arange(0, SEG_WIN, 81)
        logit = np.log(P0) + np.cumsum(rng.normal(0, 0.05, (len(k), 11)), axis=0)
        p = np.exp(logit)
        p /= p.sum(1, keepdims=True)
        n_sym = rng.integers(70, 82, len(k))
        C = np.vstack([rng.multinomial(n, q) for n, q in zip(n_sym, p)]).astype(np.int16)
        Xs.append(X)
        segs.append(np.full(SEG_WIN, s, dtype=np.int16))
        strides.append(k + n0)
        counts.append(C)
        n0 += SEG_WIN
    return {'id': name, 'X': np.vstack(Xs), 'seg': np.concatenate(segs),
            'stride': np.concatenate(strides), 'pos_counts': np.vstack(counts)}


def battery(rng, ai_kw=None):
    """Score one synthetic battery: returns (A, Hm) over the 17 scores."""
    ai_kw = ai_kw or {}
    field = [make_doc(f'f{i}', rng) for i in range(N_FIELD)]
    ref = wb.Ref(field)
    docs, pairs = {}, []
    for i in range(N_PAIRS):
        docs[f'a{i}'] = make_doc(f'a{i}', rng, **ai_kw)
        docs[f'h{i}'] = make_doc(f'h{i}', rng)
        pairs.append({'ai': f'a{i}', 'match': f'h{i}', 'preds': []})
    A, Hm, _, _ = wb.pair_scores(pairs, docs, [], frozen_ref=ref)
    return A, Hm


def rejections(A, Hm, rng, swaps):
    """Per score: rejected at 0.05 by p_wy within its family (B0 4, K4 3, screened 10)."""
    out = np.zeros(len(wb.SCORES), dtype=bool)
    fams = [wb.SCORES[:4], wb.SCORES[4:7], wb.SCREENED]
    for fam in fams:
        ix = [wb.SCORES.index(k) for k in fam]
        r = wb.paired(A[:, ix], Hm[:, ix], rng, swaps)
        out[ix] = r['p_wy'] < 0.05
    return out


def power_run(label, reps, swaps, seed, ai_kw):
    rng = np.random.default_rng([wb.SEED, seed])
    hits = np.zeros(len(wb.SCORES))
    t0 = time.time()
    for r in range(reps):
        A, Hm = battery(rng, ai_kw)
        hits += rejections(A, Hm, rng, swaps)
        if (r + 1) % 20 == 0:
            print(f'  {label}: {r + 1}/{reps} ({time.time() - t0:.0f}s)', flush=True)
    return hits / reps


def doc_mean_sd():
    """Expected SD of a synthetic paper's mean, per axis (between-paper + AR sampling)."""
    n_eff = 1.5 * SEG_WIN * (1 - PHI) / (1 + PHI)
    return np.sqrt(TAU ** 2 + SIGMA ** 2 / n_eff)


def f1(reps, swaps):
    rng = np.random.default_rng([wb.SEED, 11])
    any_screened = 0
    any_b0 = 0
    t0 = time.time()
    for r in range(reps):
        A, Hm = battery(rng)
        rej = rejections(A, Hm, rng, swaps)
        any_screened += rej[7:].any()
        any_b0 += rej[:4].any()
        if (r + 1) % 20 == 0:
            print(f'  F1: {r + 1}/{reps} ({time.time() - t0:.0f}s)', flush=True)
    fw = any_screened / reps
    return {'gate': 'F1', 'what': 'null: one generator, max-T family-wise rate (screened 10)',
            'value': f'{fw:.3f} (B0 family {any_b0 / reps:.3f}; {reps} batteries)',
            'pass': fw <= 0.075}


def f5():
    rng = np.random.default_rng([wb.SEED, 15])
    field = {f'f{i}': make_doc(f'f{i}', rng) for i in range(12)}
    twin = make_doc('h0', rng)
    docs = dict(field)
    docs['h0'] = twin
    docs['a0'] = {**twin, 'id': 'a0'}
    docs['p0'] = make_doc('p0', rng)
    field_ids = sorted(field) + ['h0', 'p0']
    pair = [{'ai': 'a0', 'match': 'h0', 'preds': ['p0']}]
    A, Hm, _, used = wb.pair_scores(pair, docs, field_ids)
    d = A - Hm
    zero = bool(np.all((d == 0) | (np.isnan(A) & np.isnan(Hm))))
    clean = 'h0' not in used[0] and 'p0' not in used[0]
    return {'gate': 'F5', 'what': 'leave own pair out: AI paper identical to its matched human',
            'value': f'max |diff| {np.nanmax(np.abs(d)):.1e}; own humans in field: '
                     f'{not clean}', 'pass': zero and clean}


def real_c1_disciplines():
    h = pd.read_csv(ROOT / 'prove' / 'catalog_human.csv', dtype=str).fillna('')
    D = pd.read_csv(ROOT / 'trials' / 'results' / 'prf_documents.csv', low_memory=False)
    D = D[(D.variant == 'ph')]
    disc = dict(zip(D.report_id, D.discipline.fillna('')))
    match = {r.matched_to: r.report_id for r in h.itertuples() if r.matched_to}
    c1 = [a for a, m in match.items() if a in disc and m in disc]
    hd = dict(zip(h.report_id, h.discipline))
    return c1, {a: disc[a] or hd.get(match[a], '') for a in c1}


def f6():
    c1, disc = real_c1_disciplines()
    s1, s2 = wb.split(c1, disc), wb.split(c1, disc)
    same = s1 == s2
    by = pd.DataFrame({'ai': list(s1), 'half': list(s1.values()),
                       'disc': [disc[a] for a in s1]})
    t = by.groupby(['disc', 'half']).size().unstack(fill_value=0)
    worst = int((t.get('A', 0) - t.get('B', 0)).abs().max())
    nA = int((by.half == 'A').sum())
    return {'gate': 'F6', 'what': 'split: same seed, same split; per discipline |A - B| <= 1',
            'value': f'identical {same}; worst |A-B| {worst}; {len(c1)} C1 papers, '
                     f'A {nA} / B {len(c1) - nA}', 'pass': same and worst <= 1}


def f7():
    P = np.array([[.6, .3, .1], [.2, .5, .3], [.25, .25, .5]])
    w, v = np.linalg.eig(P.T)
    pi = np.real(v[:, np.argmin(np.abs(w - 1))])
    pi /= pi.sum()
    h_true = float(-np.sum(pi[:, None] * P * np.log2(P)))
    rng = np.random.default_rng([wb.SEED, 17])
    errs = []
    for _ in range(200):
        z = [int(rng.choice(3, p=pi))]
        for _ in range(199):
            z.append(int(rng.choice(3, p=P[z[-1]])))
        errs.append(wb.entropy_rate(np.array(z), 3) - h_true)
    errs = np.array(errs)
    med = float(np.median(np.abs(errs)))
    return {'gate': 'F7', 'what': 'K7 entropy rate on a planted 3-state chain, 200 steps',
            'value': f'true {h_true:.3f} bits; median |error| {med:.3f}; mean error '
                     f'{errs.mean():+.3f} (200 chains)', 'pass': med <= 0.05}


def f8():
    rng = np.random.default_rng([wb.SEED, 18])
    rrs = []
    for _ in range(100):
        Y = np.cumsum(rng.normal(size=(60, 3)), axis=0) * 0.2 + rng.normal(size=(60, 3))
        D = np.sqrt(((Y[:, None] - Y[None]) ** 2).sum(-1))
        iu = np.triu_indices(60, 1)
        eps = np.quantile(D[iu], wb.K8_RR)
        R = D <= eps
        np.fill_diagonal(R, False)
        rrs.append(R.sum() / (60 * 59))
    rrs = np.array(rrs)
    return {'gate': 'F8', 'what': 'K8 fixed recurrence rate (60-point paths)',
            'value': f'achieved RR {rrs.min():.4f}-{rrs.max():.4f}',
            'pass': bool(np.all(np.abs(rrs - wb.K8_RR) <= 0.005))}


def f9():
    out = []
    for _ in range(2):
        rng = np.random.default_rng([wb.SEED, 19])
        A, Hm = battery(rng)
        out.append(np.concatenate([A, Hm]).tobytes())
    return {'gate': 'F9', 'what': 'determinism: two runs, byte-identical scores',
            'value': f'identical {out[0] == out[1]}', 'pass': out[0] == out[1]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps-null', type=int, default=200)
    ap.add_argument('--reps', type=int, default=100)
    ap.add_argument('--swaps', type=int, default=2000)
    a = ap.parse_args(argv)
    t0 = time.time()
    gates = []
    for f in (f5, f6, f7, f8, f9):
        gates.append(f())
        print(gates[-1], flush=True)
    gates.append(f1(a.reps_null, a.swaps))
    print(gates[-1], flush=True)

    sd = doc_mean_sd()
    plants = {
        'F2 shift d=0.5 on S': {'shift': np.array([0, 0.5 * sd[1], 0])},
        'F3 shape: bimodal S windows': {'regime_axis': 1},
        'F4 spread: AI window SD x0.8 (all axes)': {'noise_scale': np.full(3, 0.8)},
    }
    power = {}
    for i, (label, kw) in enumerate(plants.items()):
        power[label] = power_run(label, a.reps, a.swaps, 20 + i, kw)
    PW = pd.DataFrame(power, index=wb.SCORES)
    PW.index.name = 'score'
    PW.to_csv(wb.gc.ROOT / 'trials' / 'results' / 'wb_fixture_power.csv')
    f2p = PW.loc['b0_zS', 'F2 shift d=0.5 on S']
    gates.insert(-1, {'gate': 'F2', 'what': 'planted shift d = 0.5 on S: B0 power on that axis',
                      'value': f'{f2p:.2f}', 'pass': f2p >= 0.8})
    b0max = PW.loc[wb.SCORES[:4], 'F4 spread: AI window SD x0.8 (all axes)'].max()
    elig = [k for k in wb.SCREENED
            if PW.loc[k, 'F4 spread: AI window SD x0.8 (all axes)'] >= 0.8 and b0max <= 0.2]
    gates.append({'gate': 'F3', 'what': 'planted shape difference: power reported per candidate',
                  'value': 'see the power table', 'pass': True})
    gates.append({'gate': 'F4', 'what': 'planted spread-only difference: power per candidate',
                  'value': f'B0 max power {b0max:.2f}; S2(b)-eligible: '
                           f'{", ".join(elig) or "none"}', 'pass': True})
    order = ['F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7', 'F8', 'F9']
    G = pd.DataFrame(gates).set_index('gate').loc[order].reset_index()
    ok = bool(G['pass'].all())
    lines = ['# WB fixtures (wb_prestated.md section 9)', '',
             f'*Run {time.strftime("%Y-%m-%d %H:%M")}, {time.time() - t0:.0f} s; '
             f'{a.reps_null} null batteries, {a.reps} per plant, {a.swaps} swaps, '
             f'{N_PAIRS} pairs and a {N_FIELD}-paper field per battery.*', '',
             f'**Overall: {"PASS" if ok else "FAIL"} ({int(G["pass"].sum())}/{len(G)}).**', '',
             '| gate | what | value | pass |', '|---|---|---|---|']
    lines += [f'| {r.gate} | {r.what} | {r.value} | {"PASS" if r["pass"] else "FAIL"} |'
              for _, r in G.iterrows()]
    lines += ['', '## Power per score (rejection rate at p_wy < 0.05 within its family)', '',
              '| score | ' + ' | '.join(PW.columns) + ' |',
              '|---|' + '---:|' * len(PW.columns)]
    lines += [f'| {k} | ' + ' | '.join(f'{v:.2f}' for v in PW.loc[k]) + ' |' for k in PW.index]
    lines += ['', 'Families: B0 = b0_* (4), K4 = k4_* (3), screened = the other 10. '
              'S2(b) requires power >= 0.8 on F4 where every B0 score has power <= 0.2.', '']
    (wb.gc.ROOT / 'trials' / 'wb_fixtures.md').write_text('\n'.join(lines))
    print('\n'.join(lines))
    return 0 if ok else 1
if __name__ == '__main__':
    sys.exit(main())
