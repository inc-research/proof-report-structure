#!/usr/bin/env python3
"""The lab pilot (trials/wb_lab_prestated.md), in two stages.

    python trials/wb_lab_pilot.py fixtures   # synthetic data and known values only
    python trials/wb_lab_pilot.py time       # five documents that are NOT in the pilot
  All of the following refuse to run unless the pre-statement is FROZEN:
    python trials/wb_lab_pilot.py stage1     # the comparison on PRF's existing readings
    python trials/wb_lab_pilot.py build      # PDF -> text -> tags, resumable
    python trials/wb_lab_pilot.py check      # PDF words against LaTeX words
    python trials/wb_lab_pilot.py read       # H, S, M from PDF, resumable
    python trials/wb_lab_pilot.py map        # Amendment 2: the map from PDF, resumable
    python trials/wb_lab_pilot.py stage2     # the comparison with every paper on PDF

The pilot has its own store (trials/cache/labpilot/). It never writes to prove/corpus_proofs or to
PRF's caches: PRF seeds its draws by a document's place in the sorted manifest, so one added row would
change the draws of every later document. Run alone: one job, 1.2 GB guard per build.
"""
import argparse
import contextlib
import gc
import hashlib
import json
import pathlib
import re
import shutil
import sys
import tempfile
import time

import numpy as np
import pandas as pd

import prf_common as c
import prf_ir as ir
import prf_build as pb
import prf_ir_pdf as pdf
import prf_readings as pr
import prf_segment as sg
from prf_agree import f1, prose_words

TR = pathlib.Path(__file__).resolve().parent
RES, STORE = TR / 'results', TR / 'cache' / 'labpilot'
PRE = TR / 'wb_lab_prestated.md'
MAIN = {'corpus': c.CORPUS, 'cache': c.CACHE, 'ir': ir.IR_DIR}
AXES = ['level_H', 'level_S', 'level_M']
MAPS = ['occupancy_mean', 'burst_share', 'occupancy_mean_z', 'burst_share_z']
COLS = AXES + MAPS
SEED, DRAWS, BAR, N_GOO = 20261214, 5000, 9, 10


def use(root):
    """Point PRF's modules at a pilot store (root) or back at the main corpus (None)."""
    corpus = MAIN['corpus'] if root is None else root / 'corpus'
    c.CORPUS = pb.CORPUS = ir.CORPUS = corpus
    pb.DOCS, pb.MATH, ir.IR_DIR = corpus / 'docs', corpus / 'math', corpus / 'ir'
    c.CACHE = MAIN['cache'] if root is None else root / 'tags'


def frozen():
    if '**Status: FROZEN' not in PRE.read_text():
        raise SystemExit('wb_lab_prestated.md is not FROZEN; refusing to touch pilot documents')


def fingerprint():
    """Hash of the main corpus's manifest and checksums, and every PRF/WB result table."""
    h = hashlib.sha256()
    for p in [MAIN['corpus'] / 'manifest.csv', MAIN['corpus'] / 'SHA256SUMS',
              *sorted(RES.glob('prf_*.csv')), *sorted(RES.glob('wb_confirm*.csv'))]:
        h.update(p.name.encode() + p.read_bytes())
    return h.hexdigest()


def todo():
    M = pd.read_csv(RES / 'wb_lab_match.csv')
    return M, sorted({*M.openai, *M.openai_human, *M.paper_human, 'ant-003', 'ant-004'})


# ------------------------------------------------------------------ Amendment 1: conversion repairs
def no_contents_line(doc, plain=pdf.page_lines):
    """Drop a 'References' line in the contents list: early in the paper, no entries after it."""
    L, n = plain(doc), len(doc)
    return [l for i, l in enumerate(L) if not (
        pdf.REF_HEAD.match(pdf.text_of_spans(l['spans']).strip()) and l['page'] < 0.4 * n
        and not pdf.entries_follow(L, i))]


REPAIR = {
    # the contents list's bold "References" opened the bibliography, which swallowed the body
    'oai-0330': {'page_lines': no_contents_line}, 'oai-0493': {'page_lines': no_contents_line},
    # NimbusRomNo9L-Medi is bold; unrecognised, the appendix heading never closed the bibliography
    'hum-match-0011': {'BOLD_FONT': re.compile(pdf.BOLD_FONT.pattern + '|Medi(Ital)?$', re.I)},
    # STIXGeneral is this paper's text face; only the other STIX fonts are mathematics
    'hum-match-0014': {'MATH_FONT': re.compile(pdf.MATH_FONT.pattern.replace('STIX', 'STIX(?!General)'), re.I)}}


@contextlib.contextmanager
def repaired(rid):
    old = {k: getattr(pdf, k) for k in REPAIR.get(rid, {})}
    for k, v in REPAIR.get(rid, {}).items():
        setattr(pdf, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(pdf, k, v)


# ------------------------------------------------------------------ documents
def build(rid, root, catalog):
    """PDF -> text -> tags (ph) -> segment rows. Returns seconds."""
    done = root / 'segments' / f'{rid}.csv'
    if done.exists():
        return 0.0, 0.0
    use(root)
    t0 = time.time()
    with repaired(rid):
        rows, _, _ = pb.guarded(pb.build_one, catalog[rid], 'pdf', 'labpilot', True)
    t1 = time.time()
    rows = pd.DataFrame(rows).astype(str)
    recs = {r.variant: r for r in rows.itertuples() if r.variant == 'ph'}
    for r in recs.values():
        c.tagged(r)
    dix = sg.doc_index_table(pd.read_csv(MAIN['corpus'] / 'manifest.csv', usecols=['doc_id']))
    seeds = {f'{rid}@pdf-{v}': dix[f'{rid}-{v}'] for v in recs}
    S = pd.DataFrame(sg.segment_report(recs, seeds, False))
    (root / 'segments').mkdir(parents=True, exist_ok=True)
    rows.to_csv(root / 'segments' / f'{rid}.manifest.csv', index=False)
    S.to_csv(done, index=False)
    use(None)
    return t1 - t0, time.time() - t1


def read_rows(S, manifest):
    """PRF's H, S and M per ph segment."""
    out = []
    for r in manifest[manifest.variant == 'ph'].itertuples():
        g = pr.doc_arrays(r)
        for s in S[(S.variant == 'ph') & ~S.excluded.astype(bool)].itertuples():
            v = pr.segment_view(g, int(s.tok_lo), int(s.tok_hi), f'{s.doc_id}|{s.segment}')
            lv = pr.level_layer(v)
            out.append({'doc_id': s.doc_id, 'report_id': s.report_id, 'variant': 'ph',
                        'segment': s.segment, **{k: lv[k] for k in AXES}})
    return pd.DataFrame(out)


def read(rid, root):
    done = root / 'readings' / f'{rid}.csv'
    if done.exists():
        return 0.0
    use(root)
    t0 = time.time()
    S = pd.read_csv(root / 'segments' / f'{rid}.csv')
    m = pd.read_csv(root / 'segments' / f'{rid}.manifest.csv', dtype=str, keep_default_na=False)
    R = read_rows(S, m)
    done.parent.mkdir(parents=True, exist_ok=True)
    R.to_csv(done.with_suffix('.tmp'), index=False)
    done.with_suffix('.tmp').replace(done)
    use(None)
    return time.time() - t0


def read_map(rid, root, draws=pr.DRAWS):
    """Amendment 2: Coverage and Clustering, raw and against sentence shuffles, per ph segment."""
    done = root / 'maps' / f'{rid}.csv'
    if done.exists():
        return 0.0
    use(root)
    t0 = time.time()
    S = pd.read_csv(root / 'segments' / f'{rid}.csv')
    m = pd.read_csv(root / 'segments' / f'{rid}.manifest.csv', dtype=str, keep_default_na=False)
    g, out = pr.doc_arrays(next(m[m.variant == 'ph'].itertuples())), []
    for s in S[~S.excluded.astype(bool)].itertuples():
        v = pr.segment_view(g, int(s.tok_lo), int(s.tok_hi), f'{s.doc_id}|{s.segment}')
        r = pr.component_layer(pr.as_slice(v), int(s.doc_index), int(s.segment), draws, families=('P1',))
        out.append({'report_id': rid, 'variant': 'ph', 'segment': s.segment, **{k: r[k] for k in MAPS}})
    done.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(done.with_suffix('.tmp'), index=False)
    done.with_suffix('.tmp').replace(done)
    use(None)
    return time.time() - t0


# ------------------------------------------------------------------ section 5
def contrast(x):
    """x: sets x 3 members x axes, member 0 the Google paper. Its value less the mean of its two."""
    return (x[:, 0] - x[:, 1:].mean(1)).mean(0)


def label_test(x, draws=DRAWS, seed=SEED):
    """Two-sided single-step max-T over the axes; the Google label moves within each set."""
    x = np.asarray(x, float)
    sd = x.reshape(-1, x.shape[2]).std(0, ddof=1)
    c_ = (x - (x.sum(1, keepdims=True) - x) / 2) / sd
    idx = np.random.default_rng(seed).integers(0, 3, (draws, len(x)))
    top = np.abs(c_[np.arange(len(x)), idx].mean(1)).max(1)
    obs = contrast(x) / sd
    return obs, (1 + (top[:, None] >= np.abs(obs) - 1e-12).sum(0)) / (draws + 1), sd


def q_b(diff, human, strict, draws=DRAWS):
    """All four conditions of section 5.2, per axis."""
    obs, p, sd = label_test(diff, draws)
    sign = np.sign(obs)
    loo = np.all([np.sign(contrast(np.delete(diff, i, 0))) == sign for i in range(len(diff))], 0)
    st = np.sign(contrast(diff[strict])) == sign
    hum = contrast(human) / sd
    return pd.DataFrame({'axis': AXES, 'stat': obs, 'p_adj': p, 'loo_same_sign': loo,
                         'strict_stat': contrast(diff[strict]) / sd, 'strict_same_sign': st,
                         'human_stat': hum, 'human_below_half': np.abs(hum) < 0.5 * np.abs(obs)}).assign(
        difference=lambda d: (d.p_adj < 0.05) & d.loo_same_sign & d.strict_same_sign & d.human_below_half)


def existing():
    """PRF's per-document readings on each paper's primary route."""
    D = pd.read_csv(RES / 'prf_documents.csv')
    return D[(D.genre == 'paper') & ~D.doc_id.str.contains('@')]


def from_pdf():
    """ph readings with every paper on PDF: the new builds, and PRF's own for papers already there."""
    _, ids = todo()
    P, Q = (pd.concat([pd.read_csv(STORE / d / f'{i}.csv') for i in ids]).groupby(
        ['report_id', 'variant'])[k].mean() for d, k in (('readings', AXES), ('maps', MAPS)))
    P = P.join(Q, validate='1:1').reset_index()
    assert len(P) == len(ids)
    D = pd.read_csv(RES / 'prf_documents.csv')
    D = D[(D.genre == 'paper') & (D.variant == 'ph') & (D.route == 'pdf') & D.report_id.str.match('goo|ant')]
    return pd.concat([P, D[['report_id', 'variant'] + AXES + MAPS]])


def compare(X, M, cols, tag):
    """Q-A counts and the Q-B table for one set of per-document readings (indexed by report_id)."""
    assert X.index.is_unique
    human = {**dict(zip(M.paper, M.paper_human)), **dict(zip(M.openai, M.openai_human))}
    diff = {a: X.loc[a, cols] - X.loc[h, cols] for a, h in human.items()}
    T = pd.DataFrame(diff).T.astype(float).rename_axis('report_id').reset_index()
    T['lab'] = T.report_id.str[:3].map({'oai': 'OpenAI', 'goo': 'Google', 'ant': 'Anthropic'})
    T.to_csv(RES / f'wb_lab_pairs_{tag}.csv', index=False)
    low = T.groupby('lab')[cols].agg(lambda s: int((s < 0).sum())).assign(n=T.lab.value_counts())
    low.to_csv(RES / f'wb_lab_extension_{tag}.csv')
    print(f'\n[{tag}] papers below their matched human paper\n{low.to_string()}')
    g = M[M.paper.str.startswith('goo')].groupby('paper', sort=True)
    sets = [[p, *q.openai] for p, q in g]
    strict = np.array([bool(q.strict_discipline.iloc[0]) for _, q in g])
    d = np.array([[diff[a][AXES].to_numpy(float) for a in s] for s in sets])
    h = np.array([[X.loc[human[a], AXES].to_numpy(float) for a in s] for s in sets])
    assert d.shape == (N_GOO, 3, 3) and strict.sum() == 5
    B = q_b(d, h, strict)
    B.to_csv(RES / f'wb_lab_difference_{tag}.csv', index=False)
    print(B.round(3).to_string())
    return low, B


def stage1():
    M, D = todo()[0], existing()
    for v in ('ph', 'prose'):
        compare(D[D.variant == v].set_index('report_id'), M, AXES + MAPS, f'stage1_{v}')


def stage2():
    M, ids = todo()
    X = from_pdf().set_index('report_id')[COLS].astype(float)
    Y = existing().query("variant == 'ph'").set_index('report_id')[COLS]
    o = M.drop_duplicates('openai')
    share = np.mean(X.loc[o.openai, 'level_S'].to_numpy() < X.loc[o.openai_human, 'level_S'].to_numpy())
    print(f'OpenAI papers below their human paper on S, from PDF: {share:.0%} of {len(o)} (needs 70%)')
    if share < 0.70:
        print('STOP (section 8): stage 2 is not usable; stage 1 stands, with its formats mixed')
    else:
        compare(X, M, COLS, 'stage2_ph')
    # section 5.3: PDF minus LaTeX, for every paper read both ways
    D = pd.read_csv(RES / 'prf_documents.csv')
    G = D[(D.doc_id == 'goo-010@pdf-ph')].set_index('report_id')[COLS]
    P = pd.concat([X.loc[ids], G])
    s = P - Y.loc[P.index]
    S = pd.read_csv(RES / 'wb_split.csv')
    S = S[S.c1]
    sd = np.sqrt((Y.loc[S.ai].var(ddof=1).to_numpy() + Y.loc[S.match].var(ddof=1).to_numpy()) / 2)
    pair = s.loc[o.openai].to_numpy() - s.loc[o.openai_human].to_numpy()
    hum = s.index.str.startswith('hum')
    R = pd.DataFrame({'axis': COLS, 'ai_median_shift': s[~hum].median().to_numpy(),
                      'human_median_shift': s[hum].median().to_numpy(),
                      'pair_shift_sd': np.median(pair, 0) / sd}).assign(flag=lambda d: d.pair_shift_sd.abs() >= 0.3)
    s.rename_axis('report_id').to_csv(RES / 'wb_lab_route_papers.csv')
    R.to_csv(RES / 'wb_lab_route.csv', index=False)
    print(f'\nroute, PDF minus LaTeX, {len(s)} papers\n{R.round(4).to_string()}')


# ------------------------------------------------------------------ fixtures and timing
def fixtures():
    ok = []

    def gate(name, good, note):
        ok.append(bool(good))
        print(f'{name} {"PASS" if good else "FAIL"}: {note}', flush=True)
    rng = np.random.default_rng(SEED)
    hit = [label_test(rng.normal(size=(N_GOO, 3, 3)), 1000, b)[1].min() < 0.05 for b in range(2000)]
    gate('F1 null', np.mean(hit) <= 0.075, f'{np.mean(hit):.4f} of 2,000 null batteries reject (gate 0.075)')
    x = np.zeros((2, 3, 3))
    x[0, :, 0], x[1, :, 0] = (5, 1, 3), (2, 4, 0)
    x[:, :, 1:] = rng.normal(size=(2, 3, 2))
    # contrasts 5-2=3 and 2-2=0, so 1.5; SD of 5,1,3,2,4,0 = sqrt(3.5)
    obs, _, sd = label_test(x, 10)
    from itertools import product
    full = [np.mean([x[i, k, 0] - np.delete(x[i, :, 0], k).mean() for i, k in enumerate(z)])
            for z in product(range(3), repeat=2)]
    y = np.zeros((2, 3, 1))
    y[:, :, 0] = x[:, :, 0]
    _, p, _ = label_test(y, 40000)
    want = np.mean(np.abs(full) >= 1.5 - 1e-12)
    gate('F2 hand case', np.isclose(obs[0], 1.5 / np.sqrt(3.5)) and abs(p[0] - want) < 0.01,
         f'statistic {obs[0]:.4f} = {1.5 / np.sqrt(3.5):.4f}; p {p[0]:.4f} against {want:.4f} by enumeration')
    base = rng.normal(size=(N_GOO, 3, 3)) * 0.3
    d = base.copy()
    d[:, 0, 0] += 3
    strict = np.arange(N_GOO) < 5
    same = q_b(d, base, strict)
    moved = q_b(d, d, strict)
    gate('F2 conditions', same.difference.tolist() == [True, False, False] and not moved.difference.any(),
         'a planted shift on one axis is reported; the same shift in the human papers blocks it')
    a, b = q_b(d, base, strict), q_b(d, base, strict)
    gate('F3 rerun', a.equals(b), 'identical output')
    M, ids = todo()
    used = {*ids, *M.paper}
    D = pd.read_csv(RES / 'prf_documents.csv')
    D = D[(D.variant == 'ph') & (D.genre == 'paper') & ~D.report_id.isin(used) & ~D.doc_id.str.contains('@')]
    rid = D[D.n_segments == 2].sort_values('T_ph').report_id.iloc[0]
    S = pd.read_csv(sg.OUT)
    m = c.manifest()
    R = read_rows(S[(S.report_id == rid) & ~S.doc_id.str.contains('@')],
                  m[(m.report_id == rid) & ~m.doc_id.str.contains('@')])
    old = pd.read_csv(pr.PARTS / f'{rid}-ph.csv').sort_values('segment')[AXES].to_numpy(float)
    worst = np.abs(R.sort_values('segment')[AXES].to_numpy(float) - old).max()
    gate('F4 readings', worst < 1e-9, f'{rid} (not in the pilot) reproduces PRF to {worst:.1e}')
    print('ALL PASS' if all(ok) else 'FAILED')
    return 0 if all(ok) else 1


def timing():
    before = fingerprint()
    M, ids = todo()
    used, cat = {*ids, *M.paper}, pb.catalog()
    D = pd.read_csv(RES / 'prf_documents.csv')
    D = D[(D.variant == 'ph') & (D.genre == 'paper') & (D.route == 'latex') & ~D.report_id.isin(used)]
    pick = []
    for pat, qs in (('oai', (.2, .5, .8)), ('hum-match', (.35, .65))):
        g = D[D.report_id.str.startswith(pat)].sort_values(['T_ph', 'report_id']).reset_index(drop=True)
        pick += [g.report_id[int(q * (len(g) - 1))] for q in qs]
    root = pathlib.Path(tempfile.mkdtemp(prefix='labtime_', dir=sys.argv[2] if len(sys.argv) > 2 else None))
    rows = []
    for rid in pick:
        b, t = build(rid, root, cat)
        r = read(rid, root)
        n = int((pd.read_csv(root / 'segments' / f'{rid}.csv').variant == 'ph').sum())
        wf = f1(prose_words(json.loads((MAIN['ir'] / f'{rid}.json').read_text())['blocks']),
                prose_words(json.loads((root / 'corpus/ir' / f'{rid}.pdf.json').read_text())['blocks']))
        rows.append({'doc': rid, 'ph_tokens': int(D.set_index('report_id').T_ph[rid]), 'segments': n, 'build_s': b,
                     'tag_s': t, 'read_s': r, 'word_f1': wf, 'peak_mb': c.peak_rss_mb()})
        print({k: round(x, 3) if isinstance(x, float) else x for k, x in rows[-1].items()}, flush=True)
        gc.collect()
    shutil.rmtree(root)                             # the readings of these five are never opened
    T = pd.DataFrame(rows)
    T.to_csv(RES / 'wb_lab_cost.csv', index=False)
    A = pd.read_csv(RES / 'prf_documents.csv')
    A = A[(A.variant == 'ph') & ~A.doc_id.str.contains('@')].set_index('report_id').loc[ids]
    full = pd.read_csv(sg.OUT)
    full = full[(full.variant == 'ph') & full.report_id.isin(ids) & ~full.doc_id.str.contains('@')]
    est = (A.T_ph.sum() * (T.build_s.sum() + T.tag_s.sum()) / T.ph_tokens.sum()
           + len(full) * T.read_s.sum() / T.segments.sum())
    print(f'{len(ids)} pilot documents, {len(full)} segments: about {est / 3600:.1f} h, one job')
    assert fingerprint() == before
    print('main corpus and results unchanged')


def run(mode):
    frozen()
    before = fingerprint()
    _, ids = todo()
    cat = pb.catalog() if mode == 'build' else None
    bad = []
    for i, rid in enumerate(ids, 1):
        try:
            if mode == 'build':
                note = 'build %.0fs tag %.0fs' % build(rid, STORE, cat)
            elif mode == 'read':
                note = f'{read(rid, STORE):.0f}s'
            elif mode == 'map':
                note = f'{read_map(rid, STORE):.0f}s'
            else:
                a, b = (json.loads(p.read_text())['blocks'] for p in
                        (MAIN['ir'] / f'{rid}.json', STORE / 'corpus/ir' / f'{rid}.pdf.json'))
                w = f1(prose_words(a), prose_words(b))
                bad += [{'doc': rid, 'word_f1': round(w, 4), 'below_0.90': w < 0.90}]
                note = f'word F1 {w:.3f}{"  INSPECT" if w < 0.90 else ""}'
        except Exception as e:                      # logged, listed at the end; rerun resumes
            bad.append(rid) if mode != 'check' else None
            note = f'FAILED {type(e).__name__}: {str(e)[:160]}'
        finally:
            use(None)
        print(f'[{i}/{len(ids)}] {rid:16s} {note}  peak {c.peak_rss_mb():.0f} MB', flush=True)
        gc.collect()
    if mode == 'check':
        pd.DataFrame(bad).to_csv(RES / 'wb_lab_conversion.csv', index=False)
    elif bad:
        print('failed:', bad)
    assert fingerprint() == before
    print('main corpus and results unchanged')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=('fixtures', 'time', 'stage1', 'build', 'check', 'read', 'map', 'stage2'))
    ap.add_argument('tmp', nargs='?', help='scratch folder for the timing')
    m_ = ap.parse_args().mode
    if m_ == 'fixtures':
        sys.exit(fixtures())
    if m_ == 'time':
        timing()
    elif m_ in ('stage1', 'stage2'):
        frozen()
        {'stage1': stage1, 'stage2': stage2}[m_]()
    else:
        run(m_)
