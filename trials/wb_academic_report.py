#!/usr/bin/env python3
"""The paper -> paper.html

One self-contained HTML page (inline SVG and embedded PNGs, no scripts). Every result in the prose and tables is read
from trials/results. Design constants (window size, swaps, date ranges, corpus counts by lab) and figures quoted from
other papers are typed. Sentences of the form "in every ..." are guarded by an assert.

    python trials/wb_academic_report.py
"""
import base64
import html
import json
import re
import sys

import numpy as np
import pandas as pd

import prf_common as c
import wb_mm_pairs as mm

OUT = c.ROOT / 'paper.html'
FIG = c.ROOT / 'trials' / 'figures'
csv = lambda n: pd.read_csv(c.RES / f'{n}.csv')
T, CONF, SCR, TRIM, SENS = (csv(n) for n in ('prf_contrasts', 'wb_confirm', 'wb_screen', 'wb_trim',
                                             'wb_sensitivity'))
C5, SPLIT, DOCS = csv('prf_c5_check'), csv('wb_split'), csv('prf_documents')
SCORES = pd.concat([csv('wb_scores'), csv('wb_confirm_scores')])
E = json.loads((c.RES / 'prf_explore.json').read_text())
CONF, SCR, TRIM = CONF.set_index('score'), SCR.set_index('score'), TRIM.set_index('reading')
AI, HU, INK, INK2, RULE = '#c2410c', '#1d4ed8', '#171717', '#525252', '#d4d4d4'

NAMES = {
    'level_H': ('Word-Class Entropy (H)', 'Form'),
    'level_S': ('Local Combinatorial Entropy (S)', 'Form'),
    'step_S': ('Local Combinatorial Shift', 'Form'),
    'level_M': ('Schema Recurrence (M)', 'Schema'),
    'level_H_lemma': ('Schema Entropy', 'Schema'),
    'events_per_window': ('Schema Density', 'Schema'),
    'occupancy_mean_z': ('Recurrence Coverage (adjusted)', 'Map'),
    'burst_share_z': ('Recurrence Clustering (adjusted)', 'Map'),
    # outside the locked set: plain descriptions, lower case on purpose
    'step_M': ('window-to-window change in M', ''),
    'step_H': ('window-to-window change in H', ''),
    'lemma_gap_cv_z': ('irregularity of gaps between repeats (adjusted)', ''),
    'r2_mean_z': ('joint recurrence of word pairs, mean (adjusted)', ''),
    'r2_sd_z': ('joint recurrence of word pairs, spread (adjusted)', ''),
    'math_H': ('symbol entropy of the formulas', ''),
    'math_S': ('co-occurrence entropy of the formulas', ''),
    'math_M': ('recurrence of symbols in the formulas', ''),
    'punct_fraction': ('punctuation, share of tokens', ''),
}
SNAME = {'b0_zH': 'z on H', 'b0_zS': 'z on S', 'b0_zM': 'z on M', 'b0_dHS': 'Δ<sub>HS</sub>',
         'k4_pH': 'percentile on H', 'k4_pS': 'percentile on S', 'k4_pM': 'percentile on M'}
CAND = {
    'k1_H': 'Wasserstein distance, H', 'k1_S': 'Wasserstein distance, S',
    'k1_M': 'Wasserstein distance, M', 'k3_HS': 'energy distance, (H, S)',
    'k3_M': 'energy distance, M', 'k5_HS': 'share of windows outside the field’s 80% region, (H, S)',
    'k6_H': 'Fisher–Rao spread slope', 'k7_HS': 'entropy rate of a Markov chain, (H, S)',
    'k7_M': 'entropy rate of a Markov chain, M', 'k8_HSM': 'recurrence determinism, (H, S, M)'}


def f(x, d=2, sign=True):
    if x is None or pd.isna(x):
        return '—'
    s = f'{abs(x):.{d}f}'
    neg = x < 0 and float(s) != 0
    return ('−' if neg else '+' if sign and float(s) != 0 else '') + s


pv = lambda p: '&lt;&nbsp;0.001' if p < 0.001 else f'{p:.3f}'
pc = lambda x: f'{100 * x:.0f}%'
yn = lambda b: '<span class="y">yes</span>' if b else '<span class="x">no</span>'
nm = lambda k: NAMES[k][0]


def get(contrast, k, col='stat', variant='ph', scope='all'):
    x = T[(T.contrast == contrast) & (T.variant == variant) & (T.scope == scope) & (T.descriptor == k)]
    return float(x[col].iloc[0])


def c5(arm, k, col, scope='all'):
    return C5[(C5.arm == arm) & (C5.scope == scope) & (C5.reading == k)][col].iloc[0]


NF = len(csv('wb_field').query('in_field'))

# ------------------------------------------------------------ derived numbers and guards
CRIT = T[T.contrast == 'criteria_ai_human'].set_index('descriptor')
CLAIMS = [k for k in CRIT.index if bool(CRIT.loc[k, 'claim'])]
ORDER = sorted(CRIT.index, key=lambda k: -abs(get('C1', k)))
N1, N2 = int(get('C1', 'level_S', 'n')), int(get('C2', 'level_S', 'n'))
PAIRS = SPLIT[SPLIT.c1]
NA, NB = int((PAIRS.half == 'A').sum()), int((PAIRS.half == 'B').sum())
assert (len(CLAIMS), N1, N2, NA, NB) == (9, 199, 177, 98, 101)
assert [k for k in CAND if SCR.loc[k, 'S2']] == ['k5_HS'] and not SCR.loc['k5_HS', 'S7']
assert CONF.confirmed.all() and not SCR.loc[list(CAND)].pass_S1_S5_S7.any()
OV = {o['k']: o for o in E['overlap']}
ROWS = {g: [r for r in E[g]] for g in ('discipline', 'length')}
for g in ROWS.values():
    assert all(r[k] * get('C1', k) > 0 for r in g for k in CLAIMS)
assert all(x[p]['gap_sd'] * get('C1', x['k']) > 0 for x in E['position']['rows'] for p in ('front', 'middle', 'back'))
for sc, v in (('prose', dict(variant='prose')), ('no_pdf', dict(scope='no_pdf')), ('resid', dict(scope='resid'))):
    assert all(get('C1', k, **v) * get('C1', k) > 0 for k in CLAIMS), sc
assert (np.sign(SENS.d_run) == np.sign(SENS.d_without)).all()
assert not TRIM[~TRIM.status.eq('covariate')].tost_inside.any()

PH = DOCS[(DOCS.variant == 'ph') & (DOCS.genre == 'paper') & ~DOCS.doc_id.str.contains('@')].set_index('report_id')
# the axis z scores are an affine map of PRF's document means, so d on half B must be identical
for k, z in (('level_H', 'b0_zH'), ('level_S', 'b0_zS'), ('level_M', 'b0_zM')):
    g = PAIRS[PAIRS.half == 'B']
    a, b = PH.loc[g.ai, k].to_numpy(float), PH.loc[g.match, k].to_numpy(float)
    assert abs(np.median(a - b) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) - CONF.loc[z, 'd_B']) < 1e-9


def side(k, half):
    g = PAIRS[PAIRS.half == half]
    a, b = PH.loc[g.ai, k].to_numpy(float), PH.loc[g.match, k].to_numpy(float)
    return np.nanmedian(a), np.nanmedian(b), np.mean(a > b)


def med(role, k, half='B'):
    ids = set(PAIRS[PAIRS.half == half].ai)
    x = SCORES[(SCORES.variant == 'ph') & (SCORES.role == role) & SCORES.pair.isin(ids)]
    assert len(x) == len(ids)
    return x[k].median()


def sens(half, contrast, score, col):
    return SENS[(SENS.half == half) & (SENS.contrast == contrast) & (SENS.score == score)][col].iloc[0]


# ------------------------------------------------------------ figures
def png(name, alt, n, cap):
    b = base64.b64encode((FIG / name).read_bytes()).decode()
    return (f'<figure id="fig{n}"><img src="data:image/png;base64,{b}" alt="{html.escape(alt)}">'
            f'<figcaption><b>Figure {n}.</b> {cap}</figcaption></figure>')


def forest():
    W, L, top, rh = 900, 330, 40, 27
    H = top + len(ORDER) * rh + 36
    X = lambda v: L + (v + 3.7) / 6.5 * (W - L - 20)
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Standardised differences for the 17 readings">']
    for t in range(-3, 3):
        s.append(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{top - 6}" y2="{H - 26}" stroke="{"#8a8a8a" if t == 0 else "#e5e5e5"}"/>'
                 f'<text x="{X(t):.1f}" y="{H - 8}" text-anchor="middle">{f(t, 0)}</text>')
    s.append(f'<text x="{X(-3.6):.1f}" y="18">← AI-lab reports lower</text><text x="{W - 20}" y="18" text-anchor="end">AI-lab reports higher →</text>')
    for i, k in enumerate(ORDER):
        y, on = top + i * rh + rh / 2, k in CLAIMS
        a, b, fl = get('C1', k), get('C2', k), get('floor_topic', k)
        col = INK if on else '#8a8a8a'
        s.append(f'<rect x="{X(-fl):.1f}" y="{y - 8}" width="{X(fl) - X(-fl):.1f}" height="16" fill="#e7e5e4"/>'
                 f'<text x="{L - 10}" y="{y + 4}" text-anchor="end" fill="{col}" font-weight="{700 if on else 400}">{nm(k)}</text>'
                 f'<line x1="{X(a):.1f}" x2="{X(b):.1f}" y1="{y}" y2="{y}" stroke="{col}"/>'
                 f'<circle cx="{X(b):.1f}" cy="{y}" r="5" fill="#fff" stroke="{col}" stroke-width="2"/>'
                 f'<circle cx="{X(a):.1f}" cy="{y}" r="5.5" fill="{col}"/>')
    return ''.join(s) + '</svg>'


# ------------------------------------------------------------ tables
def table(head, rows, cap):
    th = ''.join(f'<th{"" if i == 0 else " class=n"}>{h}</th>' for i, h in enumerate(head))
    tr = ''.join('<tr>' + ''.join(f'<td{"" if i == 0 else " class=n"}>{x}</td>' for i, x in enumerate(r)) + '</tr>' for r in rows)
    return f'<div class="scroll"><table><caption>{cap}</caption><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'


def t_claims():
    rows = []
    for k in [k for k in ORDER if k in CLAIMS]:
        h, d = E['hist'][k], 3 if abs(E['hist'][k]['ai_median']) < 1 else 2
        lo, hi = OV[k]['ci_c1']
        rows.append([nm(k), f'{h["ai_median"]:.{d}f}', f'{h["human_median"]:.{d}f}', f(get('C1', k)),
                     f'[{f(lo)}, {f(hi)}]', pv(get('C1', k, 'p_wy')), f(get('C2', k)), pv(get('C2', k, 'p_wy')),
                     pc(OV[k]['pair_share_c1'])])
    return table(['reading', 'AI', 'human', 'C1 d', '95% CI', 'C1 p', 'C2 d', 'C2 p', 'pairs on the median’s side'], rows,
                 '<b>Table 2. The nine readings that met all six criteria.</b> AI and human columns are medians over documents. p is Westfall–Young adjusted over 17 readings. The intervals are descriptive bootstraps added after the test. C2 averages up to three predecessors, which reduces their spread and raises d, so a larger C2 d is not a stronger effect.')


def t_screen():
    rows = []
    for k, name in CAND.items():
        r = SCR.loc[k]
        rows.append([name, f(r.d_c1), pc(r.pos_c1), f'{r.comparator_abs_d:.2f}', yn(r.S1), yn(r.S2), yn(r.S3), yn(r.S4), yn(r.S7)])
    return table(['candidate', 'd (half A)', 'pairs on side', 'baseline |d|', 'S1 differs', 'S2 beats baseline',
                  'S3 robust', 'S4 stable', 'S7 reliable'], rows,
                 f'<b>Table A2. The ten candidates on half A ({NA} pairs).</b> S2 asks for a |d| at least 0.3 above the baseline’s, or for the ability to see a difference in spread that the baseline misses without duplicating it. One candidate met S2, by the second route, and then failed S7. S5 (cost) was met by all; S6 (legibility) was judged only for the final choice.')


def t_confirm():
    rows = [[SNAME[k], f(r.d_halfA), f(r.d_B), f'[{f(r.ci_lo_B)}, {f(r.ci_hi_B)}]', pv(r.p_wy_B), pc(r.pos_dir_B),
             f(r.d_c2_B), f(r.d_all_c1), pv(r.p_wy_all_c1), f(r.d_all_c2), pv(r.p_wy_all_c2)] for k, r in CONF.iterrows()]
    return table(['score', 'half A d', 'half B d', '95% CI (B)', 'p (B)', 'pairs on side (B)', 'C2 d (B)',
                  'all C1 d', 'all C1 p', 'all C2 d', 'all C2 p'], rows,
                 f'<b>Table 5. The headline scores.</b> Half B: {NB} C1 pairs and {int(CONF.n_c2_B.iloc[0])} C2 pairs, tested one-sided in half A’s direction, adjusted over the seven scores. The last four columns use all pairs, two-sided, and are descriptive.')


def t_map():
    rows = []
    for k, name in (('occupancy_mean', 'Recurrence Coverage'), ('burst_share', 'Recurrence Clustering')):
        for suf, lab, d in (('', 'raw', 3), ('_z', 'adjusted for the paper’s own shuffle', 2)):
            for h in 'AB':
                a, b, s = side(k + suf, h)
                rows.append([f'{name}, {lab}', h, f'{a:.{d}f}', f'{b:.{d}f}', pc(s)])
    return table(['reading', 'half', 'AI median', 'human median', 'AI higher in'], rows,
                 '<b>Table 4. The Schema Recurrence Map, raw and adjusted, by half.</b> The two versions point in opposite directions.')


def t_set():
    lab = {'kept (axis)': 'kept, headline axis', 'kept': 'kept', 'MM map': 'on the Schema Recurrence Map',
           'covariate': 'covariate only'}
    rows = []
    for k, r in TRIM.iterrows():
        st = 'kept, supporting reading' if k == 'events_per_window' else f'merged into {nm(r.merged_into)}' if r.status == 'merged' else lab.get(r.status, r.status)
        rows.append([nm(k), f(r.prf_d), f(r.d_halfA), f'[{f(r.ci90_lo)}, {f(r.ci90_hi)}]', f'{f(r.rho_ai)} / {f(r.rho_human)}', st])
    return table(['reading', 'd, all pairs', 'd, half A', '90% CI', 'ρ with nearest relative, AI / human', 'outcome'], rows,
                 '<b>Table A3. Reducing the 17 readings.</b> Two readings merge when |ρ| ≥ 0.8 among AI-lab reports and among human papers.')


def t_sens():
    rows = [[SNAME[k]] + [x for h, ct in (('A', 'C1'), ('B', 'C1'), ('B', 'C2'))
                          for x in (f(sens(h, ct, k, 'd_run')), f(sens(h, ct, k, 'd_without')))] for k in CONF.index]
    return table(['score', 'A, C1: as run', 'without', 'B, C1: as run', 'without', 'B, C2: as run', 'without'], rows,
                 '<b>Table A4. Leaving out the two French papers (post hoc).</b>')


def t_robust():
    rows = [[nm(k), f(get('C1', k)), f(get('C1', k, variant='prose')), f(get('C1', k, scope='no_pdf')),
             f(get('C1', k, scope='resid')), f(get('C1', k, scope='k75')), f'{get("floor_topic", k):.2f}',
             yn(k in CLAIMS)] for k in ORDER]
    return table(['reading', 'primary', 'prose only', 'no PDF sources', 'adjusted for math density and punctuation',
                  '75-symbol windows', 'topic floor', 'all six criteria'], rows,
                 '<b>Table A1. C1 d for all 17 readings under each check.</b>')


# ------------------------------------------------------------ formulas (MathML: no scripts, no fonts to load)
def ml(t):
    """Tokens to MathML. 'a_b' subscript, 'a^b' superscript, 'a_b^c' both; words in quotes are text."""
    out = []
    for w in t.split():
        if w.startswith('<'):
            out.append(w.replace('~', ' '))
        elif w[0] == '"':
            out.append(f'<mtext>{w.strip(chr(34)).replace("~", "&nbsp;")}</mtext>')
        else:
            m = re.fullmatch(r'([^_^]+)(?:_([^_^]+))?(?:\^([^_^]+))?', w)
            b, lo, hi = (atom(x) if x else None for x in m.groups())
            out.append(f'<msubsup>{b}{lo}{hi}</msubsup>' if lo and hi else f'<msub>{b}{lo}</msub>' if lo
                       else f'<msup>{b}{hi}</msup>' if hi else b)
    return ''.join(out)


def atom(x):
    if re.fullmatch(r'[\d.,]+', x):
        return f'<mn>{x}</mn>'
    if len(x) > 1 and any(ch in '+−=,' for ch in x):
        return '<mrow>' + ''.join(atom(y) for y in re.findall(r'\w+|.', x)) + '</mrow>'
    if x in ('log', 'max', 'median'):
        return f'<mi>{x}</mi>'
    if re.fullmatch(r'\w+', x):
        return f'<mi mathvariant="normal">{x}</mi>' if len(x) > 1 else f'<mi>{x}</mi>'
    if x in ('|', '(', ')'):
        return f'<mo stretchy="false" form="{dict(zip("()", ("prefix", "postfix"))).get(x, "infix")}" lspace="0.08em" rspace="0.08em">{x}</mo>'
    return f'<mo>{html.escape(x)}</mo>'


gl = lambda t: ml(t).replace(' ', '~')
fr = lambda a, b: f'<mfrac><mrow>{gl(a)}</mrow><mrow>{gl(b)}</mrow></mfrac>'.replace(' ', '~')
sm = lambda lo, hi='': (f'<munderover><mo>∑</mo><mrow>{gl(lo)}</mrow><mrow>{gl(hi)}</mrow></munderover>' if hi
                        else f'<munder><mo>∑</mo><mrow>{gl(lo)}</mrow></munder>').replace(' ', '~')
EQN = []


def eq(t, n=True):
    EQN.append(t) if n else None
    tag = f'<span class="no">({len(EQN)})</span>' if n else ''
    return f'<div class="eq"><math display="block"><mrow>{ml(t)}</mrow></math>{tag}</div>'


im = lambda t: f'<math><mrow>{ml(t)}</mrow></math>'
LOG = '<mspace~width="0.17em"/> log_2 <mspace~width="0.17em"/>'
E_H = eq(f'H = − {sm("i = 1", "11")} p_i {LOG} p_i , <mspace~width="1.5em"/> p_i = {fr("n_i", "n")}')
E_S = eq(f'S = − {sm("k")} q_k {LOG} q_k , <mspace~width="1.5em"/> q_k = {fr("max ( λ_k , 0 )", sm("j") + " max ( λ_j , 0 )")}')
E_M = eq(f'M = {fr("N − V", "N")}')
E_SHIFT = eq(f'"Shift" = {fr("1", "W − 1")} {sm("t = 1", "W−1")} | S_t+1 − S_t |')
E_SE = eq(f'"Schema~Entropy" = − {sm("ℓ")} {fr("c_ℓ", "N")} {LOG} {fr("c_ℓ", "N")}')
E_SD = eq(f'"Schema~Density" = {fr("1", "W")} {sm("t = 1", "W")} N_t')
E_COV = eq(f'"Coverage" = {fr("1", "| A |")} {sm("ℓ ∈ A")} {fr("a_ℓ", "W")}')
E_CLU = eq(f'"Clustering" = {fr("1", "| B |")} {sm("ℓ ∈ B")} {fr("b_ℓ", "m_ℓ")}')
E_ADJ = eq(f'x_adj = <mfrac><mrow>{gl("x −")}<msub><mover><mi>x</mi><mo>¯</mo></mover><mtext>sh</mtext></msub></mrow><mrow>{gl("s_sh")}</mrow></mfrac>')
E_Z = eq(f'z_a = {fr("x_a − μ_a", "σ_a")} , <mspace~width="1.5em"/> Δ_HS = {fr("| z_H | + | z_S |", "2")}')
E_D = eq(f'd = {fr("median ( x_AI − x_human )", "s_p")} , <mspace~width="1.5em"/> s_p = <msqrt>{fr("s_AI^2 + s_human^2", "2")}</msqrt>')
E_P = eq('p_j = ' + fr('"1~+~number~of~swaps~in~which~the~largest~" | d | ≥ | d_j |', '5,000 + 1'))
E_B = eq('"P(s)" = <munder><mo>∏</mo><mi>i</mi></munder> '
         '<msubsup><mi>p</mi><mi>i</mi><msub><mi>n</mi><mi>i</mi></msub></msubsup> = 2^−nH')
sys.path.insert(0, str(c.ROOT / 'takeX'))
from gs_core_stage1 import SchemaEventExtractor                                 # noqa: E402
STOP = sorted(SchemaEventExtractor.SCHEMA_STOPWORDS)
COVCHK = csv('wb_coverage_check').set_index(['contrast', 'reading'])
COVN = csv('wb_coverage_check_counts').iloc[0]
assert abs(COVCHK.loc[('C1', 'z_used'), 'd'] - get('C1', 'occupancy_mean_z')) < 1e-9
assert COVCHK.loc[('C1', 'z_all'), 'd'] > get('floor_topic', 'occupancy_mean_z')
PAPERS = csv('wb_paper_list')
PRED = PAPERS[(PAPERS.role == 'cited predecessor') & (PAPERS.read_from != 'not analysed')]
MATCHED = PAPERS[(PAPERS.role == 'matched human paper') & (PAPERS.read_from != 'not analysed')]
assert (PRED.date.min()[:4], PRED.date.max()[:4], MATCHED.date.min()[:4], MATCHED.date.max()[:4]) == ('1990', '2022', '2010', '2022')

CSS = f"""
*{{box-sizing:border-box}} body{{margin:0;background:#fff;color:{INK};font:17px/1.6 Charter,"Bitstream Charter",Georgia,serif}}
main{{max-width:940px;margin:0 auto;padding:40px 24px 90px}} main>p,main>ul,main>ol,.abs{{max-width:72ch}}
h1,h2,h3,table,figcaption,svg{{font-family:"Helvetica Neue",Arial,sans-serif}}
h1{{font-size:32px;line-height:1.2;margin:10px 0 14px}} h2{{font-size:23px;margin:46px 0 8px;padding-top:14px;border-top:2px solid {INK}}}
h3{{font-size:17px;margin:26px 0 4px}}
.abs{{border-left:4px solid {INK};padding:2px 20px;margin:24px 0}} li{{margin:6px 0}}
.scroll{{overflow-x:auto;margin:20px 0}} table{{border-collapse:collapse;width:100%;font-size:13px;line-height:1.4}}
caption{{text-align:left;color:{INK2};font-size:13.5px;padding-bottom:8px}} caption b,figcaption b{{color:{INK}}}
th,td{{padding:6px 8px;border-bottom:1px solid {RULE};text-align:left;vertical-align:top}} th{{border-bottom:2px solid {INK};vertical-align:bottom}}
.n{{text-align:right;font-variant-numeric:tabular-nums}} .y{{color:#166534;font-weight:700}} .x{{color:#9f1239}}
h4{{font:700 15px "Helvetica Neue",Arial,sans-serif;margin:20px 0 4px}} .stop{{font-size:15px;color:{INK2}}} figure{{margin:26px 0}} img,svg{{width:100%;height:auto;display:block}} svg{{font-size:12.5px}}
figcaption{{font-size:13.5px;line-height:1.5;color:{INK2};margin-top:8px;max-width:88ch}}
.post{{font:700 12px "Helvetica Neue",Arial,sans-serif;color:#854d0e}} a{{color:{HU}}} .refs li{{font-size:15px}}
svg .grid{{stroke:#ececec}} svg .axis,svg .end{{stroke:#a3a3a3}} svg .end{{stroke-dasharray:3 3}} .map svg text{{font-size:11.5px;fill:{INK2}}} .map svg text.w{{fill:{INK}}}
.eq{{display:flex;align-items:center;max-width:72ch;margin:12px 0;overflow-x:auto;overflow-y:hidden}} .eq math{{flex:1;font-size:1.08em;padding:4px 0}} .eq .no{{color:{INK2};font-size:15px;padding-left:12px}}
.lab{{font:600 14px "Helvetica Neue",Arial,sans-serif;margin:14px 0 2px}} .lab i{{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:8px}}
@page{{size:letter;margin:0.75in 0.7in 0.8in;@bottom-center{{content:counter(page) " / " counter(pages);font:10px "Helvetica Neue",Arial,sans-serif;color:#737373}}}}
@media print{{main{{max-width:none}} figure,tr,table{{break-inside:avoid}} h1,h2,h3,h4{{break-after:avoid}}}}
"""

S, H_, M_ = CONF.loc['b0_zS'], CONF.loc['b0_zH'], CONF.loc['b0_zM']
k1s = SCR.loc['k1_S']
disc = [r['level_S'] for r in ROWS['discipline']]
spread = {o['k']: o['ratio_c1'] for o in E['spread']}
cov = {o['k']: o for o in E['covariates']}
occ = {h: side('occupancy_mean', h)[2] for h in 'AB'}
occz = {h: side('occupancy_mean_z', h)[2] for h in 'AB'}
L = lambda url, t: f'<a href="{url}">{t}</a>'
LI = L('https://arxiv.org/abs/2611.16527', 'Li et al., 2026')
ARYAL = L('https://arxiv.org/abs/2610.25357', 'Aryal, 2026')
KAPK = L('https://arxiv.org/abs/2611.03739', 'Kapulkin &amp; Kershaw, 2026')
GUO = L('https://arxiv.org/abs/2611.08412', 'Guo et al., 2026')
DING = L('https://arxiv.org/abs/2609.17779', 'Ding, 2026')
FIRST = L('https://arxiv.org/abs/2606.18119', 'Abouzaid et al., 2026')
CHEN = L('https://arxiv.org/abs/2606.07410', 'Chen &amp; Wang, 2026')
ZAN = L('https://arxiv.org/abs/2507.13614', 'Zanotto &amp; Aroyehun, 2025')
HEM = L('https://arxiv.org/abs/2606.26781', 'Hemerik, 2026')
FAF = L('https://web.stanford.edu/~fafchamp/samplesplit.pdf', 'Fafchamps &amp; Labonne, 2017')
HOOV = L('https://mimno.infosci.cornell.edu/info3350/readings/delta.pdf', 'Hoover, 2004')

# ------------------------------------------------------------ second draft: pilot, map example, page
PILOT = csv('wb_lab_extension_stage2_ph').set_index('lab')
PDIFF = csv('wb_lab_difference_stage2_ph').set_index('axis')
P1 = csv('wb_lab_difference_stage1_ph').set_index('axis')
ROUTE = csv('wb_lab_route').set_index('axis')
TYPES = csv('wb_type_count').set_index('quantity')
GOO, OAI, ANT = (PILOT.loc[k] for k in ('Google', 'OpenAI', 'Anthropic'))
assert (GOO[['level_H', 'level_S', 'level_M']] >= 9).all() and PDIFF.difference.tolist() == [True, False, False]
assert not ROUTE.flag.any() and GOO.occupancy_mean_z == 9 and GOO.burst_share_z == 8
EX_AI, EX_HU = mm.pairs()[0].loc[0, ['ai', 'match']]
assert (EX_AI, EX_HU) == ('oai-0059', 'hum-match-0037')
allside = lambda k: np.mean(PH.loc[PAIRS.ai, k].to_numpy(float) > PH.loc[PAIRS.match, k].to_numpy(float))
exv = lambda k, d: f'{PH.loc[EX_AI, k]:.{d}f} against {PH.loc[EX_HU, k]:.{d}f}'
MAPK = ('level_M', 'occupancy_mean', 'occupancy_mean_z', 'burst_share_z')
assert all((PH.loc[EX_AI, k] > PH.loc[EX_HU, k]) == (allside(k) > .5) for k in MAPK)
assert PH.loc[EX_AI, 'burst_share'] > PH.loc[EX_HU, 'burst_share'] and allside('burst_share') < .5


def map_example(n):
    X = json.loads((c.RES / 'wb_map_example.json').read_text())     # made by wb_map_example.py; no text from the papers
    a, h = ({**X[k], 'M': np.array(X[k]['M']), 'words': [{**w, 'ctx': [('', '', '')] * len(w['p'])} for w in X[k]['words']]}
            for k in ('ai', 'match'))
    assert (a['id'], h['id']) == (EX_AI, EX_HU)
    span = max(a['T'], h['T'])
    svg = [re.sub(r'<rect class="hit".*?/>', '', mm.panel(d, s, span)) for d, s in ((a, 'ai'), (h, 'hu'))]
    return (f'<figure id="fig{n}" class="map"><p class="lab"><i style="background:{AI}"></i>AI-lab report: {html.escape(a["title"])}</p>{svg[0]}'
            f'<p class="lab"><i style="background:{HU}"></i>Matched human paper: {html.escape(h["title"])}</p>{svg[1]}'
            f'<figcaption><b>Figure {n}. The Schema Recurrence Map of one pair.</b> Each row is one of the paper’s ten heaviest schemas. A tick is a use, an open circle the first use, and a shaded band a cluster. '
            f'The top line is M in the 81-token window centred there. The grey rows hold the first and repeat uses of all schemas. Both papers share one scale, in tokens. '
            f'This pair was chosen by a rule fixed before any map was drawn: among the 13 pairs in English, from LaTeX and short enough to read whole, it is nearest the typical difference. '
            f'It illustrates the map and is not evidence. The AI-lab report is from OpenAI. On raw Clustering it is an exception: {exv("burst_share", 2)}, where most AI-lab reports are lower.</figcaption></figure>')


SHP = csv('wb_shape').set_index('quantity')
sh = lambda k, col='ai_median': float(SHP.loc[k, col])
assert abs(sh('M', 'd') - get('C1', 'level_M')) < 1e-9
assert abs(sh('rep', 'd')) < .05 and sh('V', 'share_ai_higher') > .9 and abs(sh('H_nf', 'd')) > abs(get('C1', 'level_H'))
assert abs(sh('S_shuf', 'median_paired_diff')) < .4 * abs(sh('S', 'median_paired_diff'))
assert sh('top_q') > sh('top_q', 'human_median') and all(abs(get('C1', 'level_S')) > abs(get('C1', k)) for k in ORDER if k != 'level_S')
both = lambda k, d=1, m=100: f'{m * sh(k):.{d}f}% against {m * sh(k, "human_median"):.{d}f}%'
assert f(sh('rep'), 1) == f(sh('rep', 'human_median'), 1)
assert all(r[k] < 0 for g in ROWS.values() for r in g for k in ('level_H', 'level_S', 'level_M'))
assert all(get('C2', k) < 0 and get('C2', k, 'p_wy') < .05 for k in ('level_H', 'level_S'))
MCK = csv('wb_m_check').set_index('quantity')
mk = lambda k: float(MCK.loc[k, 'value'])
HELD = {k: (mk(f'{k} d of M with H and S held fixed'), float(MCK.loc[f'{k} d of M with H and S held fixed', 'note'].split()[2])) for k in ('C1', 'C2')}
HOLD = lambda k, ax: mk(f'{k} held-out pairs ordered correctly, {ax}')
assert abs(mk('C2 d of M') - get('C2', 'level_M')) < 1e-9 and mk('C2 p of M, step-down max-T') < .001 and mk('C2 p of M, unadjusted') < .001
assert HELD['C1'][0] < get('C1', 'level_M') and HELD['C2'][0] < get('C2', 'level_M') and HOLD('C1', 'H, S, M') > HOLD('C1', 'H, S')
assert all(mk(f'{k} rho of M with {a}, {g}') < 0 for k in ('C1', 'C2') for a in 'HS' for g in ('reports', 'human'))
FORMALISED = int(pd.read_csv(c.ROOT / 'prove' / 'catalog.csv').query("genre == 'paper' and stage1 == 1").formalized.astype(int).sum())
assert FORMALISED == 194


def t_corpus():
    rows = []
    for kind, name, lab in (('ai', 'AI-lab reports', 'AI-lab report'), ('human_matched', 'Matched human papers (C1)', 'matched human paper'),
                            ('human_pred', 'Cited predecessors (C2)', 'cited predecessor')):
        x = PH[PH.kind == kind]
        dates = PAPERS[(PAPERS.role == lab) & (PAPERS.read_from != 'not analysed')].date
        rows.append([name, len(x), f'{dates.min()[:4]}–{dates.max()[:4]}' if dates.min()[:4] != dates.max()[:4] else dates.min()[:4],
                     f'{(x.route == "latex").sum()} / {(x.route == "pdf").sum()}', f'{x.T_ph.median():,.0f}', int(x.n_segments.sum()),
                     f'{x.n_tokens.sum() / 1e6:.1f} million'])
    return table(['group', 'papers', 'years', 'read from LaTeX / PDF', 'median length, tokens', 'segments read', 'tokens read'], rows,
                 '<b>Table 1. The corpus as analysed.</b>')


def t_shape():
    pct = lambda k, name: [name, f'{100 * sh(k):.1f}%', f'{100 * sh(k, "human_median"):.1f}%', f(sh(k, 'd')), pc(sh(k, 'share_ai_higher'))]
    num = lambda k, name, d: [name, f'{sh(k):.{d}f}', f'{sh(k, "human_median"):.{d}f}', f(sh(k, 'd')), pc(sh(k, 'share_ai_higher'))]
    rows = [pct('share_NOUN', 'nouns, share of words'), pct('share_DET', 'determiners'), pct('share_ADJ', 'adjectives'),
            pct('share_PRON', 'pronouns'), pct('share_CONJ', 'conjunctions'),
            pct('K_NOUN_VERB', 'noun near verb, share of pairings'), pct('K_NOUN_ADJ', 'noun near adjective'), pct('K_VERB_PRON', 'verb near pronoun'),
            num('pat', 'effective number of pairing patterns, 2<sup>S</sup>', 2), pct('top_q', 'weight of the strongest pattern'),
            num('N', 'schema uses in a window', 1), num('V', 'different schemas in a window', 1), num('rep', 'repeat uses in a window', 1)]
    return table(['', 'AI median', 'human median', 'd', 'AI higher in'], rows,
                 f'<b>Table 3. What lies behind the core vector.</b> {N1} matched pairs. Descriptive, and computed after the tests. “Near” means at most two positions apart.')


def t_pilot():
    cols = ['level_H', 'level_S', 'level_M', 'occupancy_mean', 'burst_share', 'occupancy_mean_z', 'burst_share_z']
    rows = [[lab] + [f'{int(r[k])} of {int(r.n)}' for k in cols] for lab, r in (('Google', GOO), ('Anthropic', ANT), ('OpenAI, matched', OAI))]
    return table(['AI-lab reports', 'H', 'S', 'M', 'Coverage, raw', 'Clustering, raw', 'Coverage, adjusted', 'Clustering, adjusted'], rows,
                 '<b>Table A5. AI-lab reports that read below their own matched human paper, every paper read from PDF.</b> For H, S and M the bar for Google was 9 of 10, set in advance. The map columns are descriptive.')


AUSTIN = L('https://arxiv.org/abs/1701.03978', 'Austin et al., 2016')
SHANURL = 'https://people.csail.mit.edu/dmoshkov/courses/codes/shannon1948.pdf'
SHAN = L(SHANURL, 'Shannon, 1948')
assert all(OV[k]['pair_share_c1'] > .8 for k in ('level_H', 'level_S', 'level_M'))
_dc = csv('wb_disclosure_check').query("contrast == 'C1'").pivot(index='reading', columns='reports', values='d')
assert (_dc.without_anthropic - _dc['all']).abs().max() < .07
NOANT = {k[-1]: f'−{-v:.2f}' for k, v in _dc.without_anthropic.items()}
NIEL = L('https://arxiv.org/abs/1808.08271', 'Nielsen, 2020')
KRUG = L('https://arxiv.org/abs/2311.17432', 'Krug &amp; Oros, 2024')

_tg = csv('wb_tagger_check').set_index('quantity').value
TG = {k: float(_tg[k]) for k in _tg.index[:_tg.index.get_loc('repeats_same') + 1] if k != 'verdict'}
TG |= {k: int(TG[k]) for k in ('sets', 'words', 'cannot_judge', 'repeats', 'repeats_same')}
CASES = csv('wb_tagger_cases')
RD = CASES.reading.value_counts()
CLEAR = CASES[CASES.reading == 'mistake'].group.value_counts()
assert len(CASES) == 58 and abs(CLEAR['ai'] - CLEAR['human']) <= 1
OPEN, POW = csv('wb_tagger_openers').set_index('group'), csv('wb_tagger_power').set_index('extra_error')
pc1 = lambda v: f'{100 * v:.1f}%'
pts = lambda v: f'{100 * v:.1f}'.replace('-', '−')
assert TG['wrong_extra_hi'] < .10 and TG['sets'] == 10 and TG['cannot_judge'] == 0
assert OPEN.errors.sum() == round((TG['wrong_ai'] + TG['wrong_human']) * TG['words'] / 2) and OPEN.placeholder_propn.between(.9, .94).all()
MG = csv('wb_tagger_merge')
MG = {k: g.set_index('merged') for k, g in MG.groupby('contrast')}
ALL4 = 'the first four merges together'
assert all((g.d_S < -2).all() and (g.lower_S > .9).all() and (g.d_H.drop(ALL4) < 0).all() and abs(g.d_H[ALL4]) < .2 for g in MG.values())
MERGE = table(['classes merged', 'd on H, matched', 'd on H, predecessors', 'd on S, matched', 'd on S, predecessors'],
              [[k[0].upper() + k[1:]] + [f(MG[g].loc[k, q]) for q in ('d_H', 'd_S') for g in ('C1', 'C2')] for k in MG['C1'].index],
              '<b>Table A6.</b> H and S after merging word classes that are easily confused. Windows do not overlap, so the first row differs slightly from Table 2. The four classes left are verb; determiner + pronoun; noun + proper noun + adjective + number; and all others. <span class="post">POST HOC</span>')
TAGGER = f"""<h3 id="tagger">J. The tagger check</h3>
<p>H and S rest on an automatic tagger. The check, its sample and its pass mark were fixed before any word was marked. The question was whether the tagger errs more often in the human papers, because random errors raise H and S.</p>
<ul><li><b>Sample.</b> One word from each paper of {TG['words'] // 2} matched pairs, {TG['words']} words in all. The pair with a French paper was left out. The author marked each word’s class, with the source and the tagger’s answer hidden, and could give a second class where it was just as defensible. The two disagree when the tagger’s class matches neither.</li>
<li><b>Result.</b> The tagger and the marker disagreed on {pc1(TG['wrong_ai'])} of words in the AI-lab reports and {pc1(TG['wrong_human'])} in the human papers. The interval for the difference, {pts(TG['wrong_extra_lo'])} to {pts(TG['wrong_extra_hi'])} points, comes from 5,000 resamples of pairs. The bar was an upper end below 10 points. Counting only the first answer, the rates were {pc1(TG['wrong_first_ai'])} and {pc1(TG['wrong_first_human'])}.</li>
<li><b>Simulation.</b> Random errors were added to the AI-lab reports alone. With 10 points of extra error, d on S went from {f(POW.loc[0, 'd_S'])} to {f(POW.loc[.1, 'd_S'])}. With 40 points it was {f(POW.loc[.4, 'd_S'])}.</li>
<li><b>Consistency.</b> {TG['repeats']} words came back later in the marking, and {TG['repeats_same']} received the same class.</li>
<li><b>Convention.</b> {OPEN.clause_openers.sum()} disagreements ({OPEN.clause_openers['ai']} in AI-lab reports, {OPEN.clause_openers['human']} in human papers) are “since”, “if”, “when”, “whenever” or “where”. The tagger and the marking guide call such words conjunctions, and the marker chose adposition or adverb. They are counted as disagreements all the same. <span class="post">POST HOC</span></li>
<li><b>How many are tagger mistakes?</b> A disagreement can come from the tagger, from the marker, or from a word that grammars class in more than one way. After the score, Claude read each of the {len(CASES)} disagreements again in its sentence. <span class="post">POST HOC</span>
<ul><li><b>{RD['mistake']} are clear tagger mistakes</b> ({CLEAR['ai']} in AI-lab reports, {CLEAR['human']} in human papers), such as “satisfies” read as a noun.</li>
<li><b>{RD['borderline']} are borderline,</b> such as “tilted” in “tilted probability”, read as a verb.</li>
<li><b>{RD['convention']} are differences of convention:</b> the {OPEN.clause_openers.sum()} clause openers above, capitalised labels such as “Theorem” (noun or proper noun), list numbers, and two others.</li>
<li><b>In {RD['tagger']} the tagger’s class fits better,</b> such as “and” read as a conjunction.</li></ul>
The clear mistakes are {pc1(RD['mistake'] / TG['words'])} of the {TG['words']} words, and {pc1((RD['mistake'] + RD['borderline']) / TG['words'])} with the borderline cases. This suggests a true error near 4%. The estimate has limits: the reading was not blind to the tagger’s answer or the source, and words on which the tagger and the marker agreed were not read again. The planned score stands as the main result.</li>
<li><b>Merging classes.</b> Random errors are not the only risk: a tagger could confuse the same classes more often in one group. A confusion between two classes has no effect once they count as one. We merged the classes most easily confused and computed H and S again (Table A6). S stays lower in the AI-lab reports under every merge. H stays lower under each merge but one: with the first four together, the gap on H closes. Merging also removes real differences in grammar, so this does not show that the gap on H is an error. M was not tested. <span class="post">POST HOC</span></li></ul>
{MERGE}"""

FORMULAS = f"""<h3 id="formulas">H. How each reading and score is computed</h3>
<p><b>Symbols.</b> Each word and punctuation mark is one token. The tagger gives each word one of 11 classes: noun, proper noun, verb, adjective, adverb, determiner, pronoun, adposition, conjunction, number, other. Punctuation holds its position but belongs to no class. A <b>schema use</b> is a noun, proper noun or verb whose base form has at least three letters and is not one of these {len(STOP)} excluded forms: <span class="stop">{', '.join(STOP)}</span>.</p>
<p><b>Windows and averages.</b> A window is the 81 tokens from t − 40 to t + 40. It moves one token at a time, and only full windows count, so a segment of T tokens has W = T − 80 windows. Each reading is averaged over a segment’s windows, and a paper’s value is the plain mean of its segments’ values.</p>
<h4>The three axes, in one window</h4>
<p><b>H, equation (1).</b> {im('n_i')} is the number of words in class i and n is their total. A class that does not occur contributes 0.</p>
<p><b>S, equation (2).</b> Let {im('K_ij')} count the ordered pairs of words at most two positions apart, the first in class i and the second in class j. K is an 11 × 11 symmetric matrix with eigenvalues {im('λ_k')}. Negative eigenvalues are set to 0, and the rest are scaled to sum to 1. K can have negative eigenvalues, so it is not a density matrix and S is not a von Neumann entropy. The code also adds 10<sup>−8</sup> to the diagonal for numerical stability.</p>
<p><b>M, equation (3).</b> N is the number of schema uses in the window and V the number of different schemas. A window with no schema use is left out of the average.</p>
<h4>The supporting readings</h4>
<p>{im('S_t')} and {im('N_t')} are the values in window t, and {im('c_ℓ')} is the number of uses of schema ℓ in a window. Schema Entropy is then averaged over windows, like H.</p>
{E_SHIFT}{E_SE}{E_SD}
<h4>The Schema Recurrence Map, in one segment</h4>
<p>{im('m_ℓ')} is the number of uses of schema ℓ in the segment, and {im('a_ℓ')} the number of windows holding at least two of them. B is the set of schemas with {im('m_ℓ ≥ 3')}. A is the subset of B with {im('a_ℓ > 0')} in the real text (see Appendix G).</p>
{E_COV}
<p>Two neighbouring uses of a schema belong to one cluster when the gap between them is at most {im('0.35 T')}/{im('m_ℓ')} tokens. {im('b_ℓ')} is the number of uses that lie in a cluster, the first one included.</p>
{E_CLU}
<p>The adjusted value compares a raw value x with its mean and standard deviation over 200 shuffles of the segment’s sentences. Word order inside a sentence is kept.</p>
{E_ADJ}
<h4>Placing one document</h4>
<p>{im('x_a')} is the paper’s mean on axis a. {im('μ_a')} and {im('σ_a')} are the mean and standard deviation of that axis over the field’s paper means.</p>
{E_Z}
<p>The percentile on an axis is the share of field papers with a lower mean, plus half the share with an equal one.</p>
<h4>Comparing the groups</h4>
<p>The median runs over pairs. {im('s_AI')} and {im('s_human')} are the standard deviations within the two groups. For the predecessors, {im('x_human')} is the mean over the papers one AI-lab report cites.</p>
{E_D}
<p>Each of the 5,000 swaps exchanges the two labels in each pair with probability ½, and uses the same exchanges for every reading. The largest |d| over all the readings tested is compared with the observed one.</p>
{E_P}
<p>On half B the test is one-sided: d is taken in half A’s direction, without the absolute value.</p>
<h4>The bound on arrangements</h4>
<p>Take the window’s own frequencies {im('p_i')} and draw n words independently from them. Every arrangement s of the window’s composition then has the same probability:</p>
{E_B}
<p>These probabilities cannot sum to more than 1, so there are at most {im('2^nH')} such arrangements. The exact number is n! divided by the product of the {im('n_i')}!. Section 4.1 uses that exact number.</p>
<h4>The breakdown in Table 3</h4>
<p>Shares of words are over all words in the segments read, formula placeholders included. Pairings are the entries of K in equation (2), as shares of their total in each window, taken on windows that do not overlap. The strongest pattern is the largest {im('q_k')}. For the shuffled comparison, the words of each window were permuted among the word positions 20 times, with punctuation left in place. Repeat uses are {im('N − V')}.</p>
<h4>The checks on M in Section 4.2</h4>
<p>These were made after the planned tests.</p>
<ul>
<li><b>Adjustment.</b> The planned single-step max-T compares every reading with the largest |d| that label swaps produce in any of the 17. Swapping labels within pairs that differ strongly gives a wide spread, so S, the strongest reading, supplied that largest value in {pc(mk('  share of swaps in which the largest |d| is level_S'))} of the swaps. The step-down version sets aside the readings already found significant before judging the next. It also adjusts for all 17, and gives M p {pv(mk('C2 p of M, step-down max-T'))} against the predecessors. The planned value, {get('C2', 'level_M', 'p_wy'):.2f}, remains the reported result.</li>
<li><b>Holding H and S fixed.</b> M was regressed on H and S over papers, after subtracting each group’s own mean, so that the gap between the groups does not shape the slopes. d was then computed on what the regression leaves.</li>
<li><b>Separation.</b> A linear discriminant was fitted to nine tenths of the pairs and used to say which member of each remaining pair is the AI-lab report. Against the matched papers it was right in {pc(HOLD('C1', 'H, S'))} of pairs with H and S, {pc(HOLD('C1', 'M'))} with M alone and {pc(HOLD('C1', 'H, S, M'))} with all three. Against the predecessors H and S already reach {pc(HOLD('C2', 'H, S'))}, so M cannot add to them there.</li></ul>
<h4>The other readings in Table A1</h4>
<ul>
<li><b>Window-to-window change in H and in M:</b> equation (4), with H or M in place of S.</li>
<li><b>Irregularity of gaps:</b> for each schema in B, the standard deviation of the gaps between its uses divided by their mean; then the mean over schemas, adjusted as in equation (9).</li>
<li><b>Joint recurrence of word pairs:</b> taken over the ten schemas that contribute most to M. For two of them, it is the mean distance from a use of one to the nearest use of the other, divided by the distance expected if the uses were placed at random (T divided by twice the number of uses), averaged over both directions. The readings are the mean and the standard deviation over pairs, adjusted.</li>
<li><b>Formula readings:</b> H, S and M computed on the symbols of the formulas, in ten classes (identifier, number, operator, relation, function, large operator, structure, set, text, other) and in windows of 41 formula tokens. Identifiers, sets and functions take the place of schemas.</li>
<li><b>Punctuation:</b> its share of the tokens in a window.</li></ul>
<h4>The ten alternative scores in Table A2</h4>
<p>Axis values are first divided by {im('σ_a')}. “Separate windows” do not overlap: they are taken every 81 tokens.</p>
<ul>
<li><b>Wasserstein distance:</b> the area between the cumulative distributions of the document’s windows and the field’s.</li>
<li><b>Energy distance:</b> twice the mean distance between document and field windows, less the mean distance within each. Uses separate windows.</li>
<li><b>Share outside the 80% region:</b> the share of windows where a kernel density estimate of the field falls below the level that holds 80% of the field’s windows.</li>
<li><b>Fisher–Rao spread slope:</b> the slope of log mean distance against log lag, for lags of 1 to 3 separate windows. The distance between two windows is 2 arccos Σ<sub>i</sub> √(p<sub>i</sub> p′<sub>i</sub>), on word-class frequencies thinned to 75 words.</li>
<li><b>Entropy rate:</b> for a first-order Markov chain on separate windows, with each axis cut into the field’s thirds and ½ added to every transition count.</li>
<li><b>Recurrence determinism:</b> the share of recurrent pairs of separate windows that lie on diagonal runs of at least two, with the threshold set so that 10% of pairs recur.</li></ul>
<h3 id="repeat">I. Settings needed to repeat the study</h3>
<ul>
<li><b>Matching.</b> Seeded random draws from the arXiv listing, limited to the first 28 days of a month and its 200 latest papers. A draw was repeated up to six times, and up to six more at the wider tolerance. No paper was used as both a match and a predecessor.</li>
<li><b>Segments.</b> Each cut falls at the paragraph break nearest to 5,000 tokens after the last one. A paper of T tokens is cut at most T/5,000 times, rounded down, and any text left over is dropped. A paper with more than four segments keeps four, evenly spaced and including the first and last. A paper of 1,500 to 5,000 tokens is one segment, and a shorter one is excluded.</li>
<li><b>75-symbol windows (Table A1).</b> These hold exactly 75 words, whatever the punctuation.</li>
<li><b>Adjustment for math density and punctuation (criterion 5).</b> Residuals from a linear regression on both, over all segments.</li>
<li><b>Repetitions.</b> 200 sentence shuffles per segment, 5,000 label swaps per test, 2,000 resamples of pairs per bootstrap interval.</li>
<li><b>Seeds.</b> 20261126 for the first comparison and the shuffles, and 20261208 for the division into halves and the scores.</li>
<li><b>Software.</b> Python 3.11.2, spaCy 3.8.16 with en_core_web_sm 3.8.0, NumPy 2.4.3, SciPy 1.17.1, pandas 2.3.3.</li>
<li><b>Sources of the AI-lab reports.</b> <code>openai/math</code> at commit <code>3344da5</code>, <code>google-research/google-research</code> at <code>90d8da3</code>, <code>anthropics/formal-math</code> at <code>11b6c7e</code>, and two papers from hexagonmath.org (2611.00174v1 and 2611.00175v1). The supplementary list gives the full commits.</li></ul>
"""

page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>The informational structure of AI-lab proof reports, compared with human proof papers</title><style>{CSS}</style></head><body><main>
<h1>The informational structure of AI-lab proof reports, compared with human proof papers</h1>
<p><b>Ian Carleton</b><br>Independent researcher · <a href="mailto:software@inc-research.com">software@inc-research.com</a> · <span style="white-space:nowrap">ORCID {L('https://orcid.org/0009-0000-5071-0367', '0009-0000-5071-0367')}</span><br>Version 1.0.1, 17 December 2026 · DOI {L('https://doi.org/10.5281/zenodo.25362793', '10.5281/zenodo.25362793')} (all versions)</p>
<p>Prepared with Claude, a model made by Anthropic: see the <a href="#disclosure">Disclosure</a>.</p>
<div class="abs"><h3>Abstract</h3>
<p>AI laboratories now publish mathematical results, many of them with machine-checked proofs, in reports written in ordinary mathematical prose. We treat these AI-lab proof reports (below, AI-lab reports) as observable traces of how they were generated, and ask whether their sequential structure differs from that of human proof papers.</p>
<p>A text is one point in a combinatorial space: the space of all sequences that can be built from its symbols. We take a geometric view of information: measures built on information theory and recurrence give each text a position in a space. We observe that space through three readings. Word-Class Entropy (H) and Local Combinatorial Entropy (S) describe how a passage is built. Schema Recurrence (M) describes how far it returns to the words it has introduced.</p>
<p>We compared 200 AI-lab reports with human papers from before 2023: one matched on field and length ({N1} pairs), and the papers each AI-lab report cites ({N2} pairs). The AI-lab reports were lower on all three readings. The largest difference was on S, lower in {pc(OV['level_S']['pair_share_c1'])} of matched pairs (d = {f(get('C1', 'level_S'))}). Their passages also held more schema uses, and more varied ones, while a smaller share of those uses were repeats. A standardised distance that places one AI-lab report against the human field was chosen on half of the pairs and met its pre-stated bar on the other half. That guards the choice of score. It is not an independent replication, because the first comparison had used all the pairs.</p>
<p>Era and authorship cannot be separated here: every human paper predates 2023 and every AI-lab report is from 2026. Of the AI-lab reports, 93% come from one laboratory. We measured structure. We did not measure correctness, quality or the experience of reading. Within those limits, the core vector (H, S, M) clearly separates the two groups, and can place a single AI-lab report against the human field.</p></div>

{png('wbr_01_telescope.png', 'Two scatter plots of paper means on Word-Class Entropy and Local Combinatorial Entropy, one per half; AI-lab reports lie below their matched human papers', 1,
f'<b>Each paper’s mean position on H and S.</b> Triangles are AI-lab reports, circles are their matched human papers, and grey lines join pairs. The contours hold 50, 80 and 95% of the <i>windows</i> of {NF} human papers. Paper means vary less than windows, so a mean inside a contour can still be unusual for a paper; Section 4.3 gives the percentiles. The contours are descriptive and are not confidence regions.')}

<h2 id="s1">1. Introduction</h2>
<p>Mathematics is a practice of symbolic abstraction, and its results travel as sequences of symbols. A proof assistant can certify that a result is correct. It does not certify the report that carries the result to others. That report is how a new result enters the literature, so its form is worth studying separately from its correctness.</p>
<p>Whoever receives a report, a person or another system, must connect its parts to what they already hold. In this analysis we name this connection to existing parts <b>integration</b>. Once receivers have integrated information from any of the examined texts, they are able to build further structures on top of it, and to publish additional information structures into the field if they are so inclined. Integration is foundational to the application of knowledge. In the context of mathematical proofs, it precedes further progress, whether through further work on topics in the field or through education. Within education’s different generator–receiver dynamics, the integrated knowledge may be applied directly, or a student-receiver may go on to build further proofs on it.</p>
<p>Different information structures may call for differentiated processing workloads to facilitate functional integration within the human or AI receiver. Our motivation is to analyze and map the information structures in the combinatorial subspace of mathematical proofs, in a manner which provides a rigorous description of how the structures in AI-lab reports differ from those in human papers written before 2023. A differential analysis quantifies that difference. Such a difference may put pressure on receivers to switch their integration strategies. Whether and how a given receiver switches is individual to that receiver, a black box to this analysis.</p>
<p>Our analysis focuses on generators, with the understanding that our window into a receiver’s integration opens when that receiver becomes a generator and produces an output that can be evaluated with the proposed method. We ask the prior question, whether the structures differ at all.</p>
<p>The question is therefore descriptive: in what measurable ways does the sequential structure of AI-lab proof reports differ from that of human proof papers? We do not build an AI detector, we do not judge the quality or correctness of the machine-checked proofs, and we make no claim about AI-generated proofs beyond the differentiation provided by the measures used in this analysis.</p>
<h3>Related work</h3>
<p>Several recent preprints compare AI and human mathematics, each through a different object.</p>
<ul>
<li><b>Citations.</b> {LI} had three models reprove the 465 propositions of Euclid’s <i>Elements</i>. The AI runs agreed with one another on what to cite more than with the human proofs, and between 40% and 48% of AI citations went to foundations, depending on the model, against 13% in the human proofs.</li>
<li><b>Formal proofs.</b> {ARYAL} measured Lean proof terms. The main AI corpus there is the Lean code in <code>openai/math</code>. Most of our AI-lab reports come from the same repository, but we read the papers, not the code.</li>
<li><b>Refereed solutions.</b> {FIRST} had AI solutions to ten research problems refereed. Views of the exposition were mixed. A recurring theme in the referee reports was that the solutions handled routine parts “in meticulous detail while glossing over the most difficult steps”.</li>
<li><b>Word co-occurrence.</b> {KAPK} is the closest to our study. It paired 135 of the OpenAI manuscripts with human papers from the same field, cut to equal length, and followed which words appear together in a sentence as each text unfolds. Measured against shuffled text, the human paper had the simpler pattern in 93% of pairs. Word order within a sentence is not used.</li>
<li><b>Proof structure.</b> {GUO} extracted the dependencies between the results of 8,281 papers. In 700 pairs, a human paper was set against a version that a model rebuilt from a brief, and 265 of 342 structural features differed. So did 35 of 37 linguistic features, which are not described one by one. The OpenAI manuscripts form a separate group there, without matched human papers.</li>
<li><b>Research practices.</b> {DING} compared AI accounts of 11 problems with 58 human papers on the same problems. The AI accounts put more weight on resolving the problem, and the human papers more on methods, limits and further questions.</li>
<li><b>Reasoning steps.</b> {CHEN} annotated a model’s reasoning on competition problems step by step, and compared it with human solutions.</li>
</ul>
<p>On general text, {ZAN} found that machine-generated text varied less than human text on their linguistic features. The result was not uniform: on style embeddings, chat models were about as variable as human writers. Their eight domains included academic abstracts, some of them mathematical, but no full papers or proofs.</p>
<p>Our study adds the order of word classes and the local return of schemas, read in the running text of the AI-lab reports. In searches on 13 and 15 December 2026, we found no earlier study that measures either of these in AI-lab proof reports against matched human papers.</p>

<h2 id="s2">2. The space and its readings</h2>
<h3>Combinatorial space</h3>
<p>We call the set of all sequences of a given length over an alphabet a <b>combinatorial space</b>. The idea is a broad one: many fields study the space of everything that can be built by combining a set of parts. In biology, a <i>sequence space</i> holds every genotype of a given length ({KRUG}). In chemistry, <i>chemical space</i> holds the molecules that are theoretically possible, by some estimates more than 10<sup>60</sup> small, drug-like ones ({AUSTIN}). Communication theory starts from the same idea: a message is one “selected from a set of possible messages” ({SHAN}). Ours is the combinatorial space of symbolic abstraction in language. A text is one point in this space, and whatever generates texts is a probability distribution over its points.</p>
<p>Our alphabet has two parts. The 11 word classes are fixed in advance. The <b>schemas</b> are open: a text can always introduce another. A schema here is a word, which is a technological abstraction of an idea, used to construct the delivery of that idea from a generator to a receiver through combinatorial space. We count as schemas the nouns, proper nouns and verbs of a text, in their base form, that are at least three letters long and not on a stopword list. This paper covers natural language, with formulas held as placeholders or read aloud as words. It does not cover code or formal proofs.</p>
<h3>Three readings</h3>
<p>The space is far too large to observe directly. We take <b>readings</b> of it instead. A reading is a measurement that turns each window of the text into one number, describing one aspect of how that window is built.</p>
<ul>
<li><b>Word-Class Entropy, H,</b> reads <b>composition</b>: the mix of word classes in a window, meaning how many of its words are nouns, how many are verbs, and so on, whatever their order. H is the entropy of that mix. It is high when the words are spread evenly over the classes, and low when a few classes dominate. Read window by window as the text is constructed, it describes one aspect of the shape of the information structure that the receiver must integrate. It also has a direct meaning in the space: a window of n words whose mix has entropy H can be arranged in at most 2<sup>nH</sup> ways, so a lower H means a lower ceiling on the possible arrangements (proof in Appendix H). With n<sub>i</sub> of the window’s n words in class i:{E_H}</li>
<li><b>Local Combinatorial Entropy, S,</b> reads combination: how varied the pairings are between word classes at most two positions apart. It is the entropy of the normalised positive part of the co-occurrence matrix’s spectrum. It measures variety and does not count arrangements. With λ<sub>k</sub> the eigenvalues of that matrix:{E_S}</li>
<li><b>Schema Recurrence, M,</b> reads return: the share of schema uses in a window that repeat one already generated in the preceding assembly of the information structure within that window, whichever schema it is. With N schema uses, of V different schemas:{E_M}</li></ul>
<p>Appendix H gives the full definition of every reading and score.</p>
<p>H and S describe the <b>Form</b> of a passage, how it is built. M describes <b>Schema</b> invocation within the text: what it names and returns to. Three further readings support them. <b>Local Combinatorial Shift</b> is how much S changes, on average, as the window moves one token. <b>Schema Entropy</b> is how varied the schemas in a window are. <b>Schema Density</b> is how many schema uses it holds.</p>
<h3>The observed space</h3>
<p>Together, the three readings form the <b>core vector</b>, (H, S, M), and its values form our <b>observed space</b>. A window of 81 consecutive tokens, read through its word classes (H, S) and its lemmas (M), is a point in this space. A document is a path, and a set of human papers is a distribution. It is one observation among many that could be constructed, and we selected it for its utility.</p>
<p>That utility is to surface differences in the information structures that generators assemble and present to receivers for integration. In this corpus the core vector does so clearly. The AI-lab report lies below its matched human paper on S in {pc(OV['level_S']['pair_share_c1'])} of pairs, on H in {pc(OV['level_H']['pair_share_c1'])} and on M in {pc(OV['level_M']['pair_share_c1'])} (Section 4), and the separation is visible in Figure 1. Because every text has a position, a single AI-lab report can also be placed against the whole human field, and the distance between them measured.</p>
<p>This is a descriptive geometry. It sets out where texts lie, and does not model how one window determines the next. Nor does it use the Fisher metric of information geometry, the field that studies manifolds of probability distributions ({NIEL}), because S and M are not distributions of that kind.</p>
<h3>The Schema Recurrence Map</h3>
<p>M says how much schemas return. We introduce the <b>Schema Recurrence Map</b> to surface schema placement in detail, creating a fuller view of where schemas are located and how they are sequentially constructed in the generated document. The map adds two readings. <b>Coverage</b> is the share of windows in which a schema repeats. <b>Clustering</b> is the share of a schema’s uses that come in bursts. Each is given raw, and adjusted: scored against the same text with its sentences shuffled. A shuffle moves the text to another point of the space with the same words, so the adjusted score says how far the real arrangement stands from chance ones.</p>

<h2 id="s3">3. Data and methods</h2>
<h3>Corpus</h3>
<p>The corpus has three groups of papers (Table 1). Every paper is listed in the supplementary file <code>wb_paper_list.csv</code>, with its title, date, source and pair.</p>
{t_corpus()}
<ul>
<li><b>AI-lab reports.</b> 200 papers: 186 from OpenAI, 10 from Google and 4 from Anthropic. From OpenAI we took every current manuscript in its public repository that has a Lean formalisation and has not been withdrawn, out of 761 listed there. From Google and Anthropic we took all the papers we found. In all, {FORMALISED} of the 200 come with a stated formalisation. Such a check certifies the formal statement, and not the wording of the report ({ARYAL}). How far people edited the AI-lab reports is mostly unstated. OpenAI’s share, 93%, matters for everything that follows: a result for the whole corpus is largely a result about one laboratory.</li>
<li><b>Matched human papers (C1).</b> One per AI-lab report, drawn at random from arXiv. For each AI-lab report we drew a month between January 2010 and October 2022 and a category of the same field, and chose at random among the papers first submitted in that month whose stated page count was within 25% of the AI-lab report’s. Four long AI-lab reports needed a tolerance of 40%. Surveys, lecture notes, theses and withdrawn papers were excluded. One match fell below the length floor, which leaves {N1} pairs.</li>
<li><b>Cited predecessors (C2).</b> For each AI-lab report, up to three of the papers it cites: those it cites most often that are on arXiv. {N2} AI-lab reports have at least one. Where there are several, their values are averaged. These papers address closely related problems, so they test whether a difference is one of topic.</li></ul>
<p>Every human paper was first submitted before 30 November 2022, the day ChatGPT was released to the public. This makes AI assistance in the human group unlikely. It also means that the two groups come from different years.</p>
<h3>Preparing the text</h3>
<p>Papers were read from their LaTeX source where it was available, and otherwise from PDF. Titles, headings, theorem labels, paragraphs and lists were kept. References, footnotes, captions, tables, code and closing statements such as acknowledgements were removed, and each citation became the same short marker in every paper.</p>
<p>Mathematical notation needs a decision of its own, because formulas are part of the sentence but are not words. We prepared three versions of each paper:</p>
<ul>
<li><b>Primary.</b> Each formula is replaced by a two-letter placeholder. The tagger reads it as a proper noun in about nine cases of ten, in both groups, so the sentence keeps its grammar. It is too short to count as a schema, so it never enters M.</li>
<li><b>Prose only.</b> Headings, displayed formulas that stand alone, and paragraphs with more formulas than words are dropped. This checks that layout and notation do not drive a result.</li>
<li><b id="spoken">Read aloud.</b> Each formula is written out as a speaker would say it: “the sum over i equals 1 to n of x sub i”. Mathematical vocabulary then enters the text as words, and so can enter M. Comparing this version with the primary one shows how much repetition the mathematics itself carries.</li></ul>
<h3>Measuring the core vector</h3>
<p>Words were tagged with spaCy’s small English model (Honnibal et al., 2020). Longer papers give more room for schemas to return, so papers were compared on passages of similar length. Each was cut at paragraph breaks into segments of about 5,000 tokens, and at most four were read, spread evenly from front to back. A paper of 1,500 to 5,000 tokens was read as one segment, and a shorter one was excluded.</p>
<p>H, S and M were computed in a window of 81 tokens that moves one token at a time, and averaged over each segment and then over the paper. The paper is the unit of analysis. Appendix H gives every formula, and Appendix I the settings needed to repeat the study.</p>
<h3>Testing the core vector</h3>
<p>We tested the core vector in two ways: against other measures of the same texts, and against other ways of scoring a single document.</p>
<p><b>Among 17 readings.</b> H, S and M were tested beside 14 others: the window-to-window change in each, the variety and density of schemas, the placement of repeats, the mathematics inside the formulas, and punctuation. All 17 were fixed before any was computed. A reading counted as different only if all six of these held:</p>
<ol><li>adjusted p &lt; 0.05 against the matched papers;</li><li>the same direction against the predecessors, with |d| ≥ 0.3;</li><li>the same direction in the prose-only version;</li><li>the same direction and adjusted p &lt; 0.05 without papers taken from PDF;</li><li>the same direction after adjusting for math density and punctuation;</li><li>a larger |d| than the typical gap between human papers from different disciplines (the topic floor).</li></ol>
<p>The effect size d is the median paired difference (AI − human) divided by the pooled standard deviation, so a negative d means the AI-lab report is lower. Because it uses a median, it is not Cohen’s d. Significance comes from 5,000 random swaps of the labels within pairs, adjusted over all 17 readings by the single-step max-T method of Westfall and Young ({HEM}). This controls the family-wise error if the labels within a pair are exchangeable under the null.</p>
<p><b>Against ten alternative scores.</b> The core vector also places a single AI-lab report against human writing. For this stage, the pairs were divided at random within disciplines into half A ({NA} pairs) and half B ({NB}). An even split had the best power in the simulations of {FAF}. The <i>human field</i> is the {NF} human papers linked only to half-A AI-lab reports. When a half-A document was scored, its own pair was left out of the field. Each document receives:</p>
<ul><li><b>z</b> on H, S and M: its mean, less the field’s mean, divided by the standard deviation of the field’s paper means;</li>
<li><b>Δ<sub>HS</sub></b>: the mean of |z| on H and S;</li>
<li><b>percentile:</b> its rank among the field’s papers on each axis.</li></ul>
<p>Δ<sub>HS</sub> is a Burrows-type distance. Burrows’s Delta averages absolute differences in z-scores over many words, to compare a text with another text or an author’s texts (as quoted in {HOOV}). Ours uses two axes and measures distance from the field’s mean.</p>
<p>On half A, these scores were compared with ten more elaborate ones built from the same windows: Wasserstein and energy distances, a density region, a Fisher–Rao slope, Markov-chain entropy rates and recurrence analysis. To replace the simpler scores, an alternative had to meet standards fixed in advance, among them a clear gain in separation and reliability within a single document (Appendix B). The scores that were kept were then computed once on half B. Each had to reach adjusted p &lt; 0.05 in half A’s direction, hold in at least 70% of pairs, and agree with the predecessors at |d| ≥ 0.3.</p>
<h3>A pilot across laboratories</h3>
<p>Because one laboratory supplies 93% of the AI-lab reports, we asked whether the pattern appears in a second. Each of the 10 Google and 4 Anthropic reports was matched on field and length with two OpenAI reports, and all of them, with their human papers, were read from PDF so that file format could not separate them. The matching did not use the readings, and the plan was fixed before the test, although the direction on H and S was already known for these reports. Ten reports can show whether a direction recurs. They cannot rank laboratories. Section 4 gives the outcome beside each result, and Appendix E gives the details.</p>
<h3>Plan and later changes</h3>
<p>The readings, tests and criteria of each stage were written down and frozen before that stage was computed. Later changes and errors are listed in Appendix G. Results added afterwards are marked as such and carry less weight than the planned tests. The main ones are the breakdown in Table 3, the count of arrangements in Section 4.1, the checks on M in Section 4.2 and the patterns in Appendix F.</p>

<h2 id="s4">4. Results</h2>
<p>The core vector separates AI-lab reports from human papers. The AI-lab reports are lower on all three axes, and each axis met all six criteria (Table 2). Local Combinatorial Entropy shows the largest difference of the 17 readings tested: the AI-lab report is below its matched human paper in {pc(OV['level_S']['pair_share_c1'])} of pairs (d = {f(get('C1', 'level_S'))}).</p>
<p>The core vector earned this place in comparison with other measures. Eight of the other 14 readings did not meet the criteria. The six that did describe the same difference from other angles: three support the core vector, two make up the Schema Recurrence Map, and the last, the change in M from window to window, follows M so closely that we merged it into M. Nor did any of ten alternative scores meet the standards for replacing it (Section 4.3). The axes are not equally strong. S leads. H and M differ by less than some of the readings that support them, such as Schema Entropy (d = {f(get('C1', 'level_H_lemma'))}), and M did not reach significance against the cited predecessors in the planned test.</p>
{t_claims()}
<p>Sections 4.1 and 4.2 take the two halves of the core vector in turn, and ask what each difference says about how the passages are built. Table 3 gives the breakdown.</p>
{t_shape()}
<h3>4.1 Form: how the passages are built</h3>
<p>AI-lab reports are lower on H and S. Their passages draw on a narrower mix of word classes, and combine those classes in fewer ways. The gap on S holds in every discipline with at least 10 pairs, with d from {f(max(disc))} to {f(min(disc))}. The same direction appears in the second laboratory: Google’s reports were below their human papers on H in {int(GOO.level_H)} of 10 and on S in {int(GOO.level_S)} of 10.</p>
<p><b>The mix of word classes (H).</b> The AI-lab reports lean on nouns, which make up {both('share_NOUN', 0)} of words, and on the determiners and adjectives that accompany them. They use fewer pronouns ({both('share_PRON')}) and fewer conjunctions ({both('share_CONJ')}). They name things more, and more rarely refer to them by a pronoun or join them with a conjunction. A mix that leans on a few classes has a lower entropy. The formulas do not produce this: with their placeholders left out, the gap on H is wider (d = {f(sh('H_nf', 'd'))} against {f(get('C1', 'level_H'))}). This gap rests on fine distinctions between word classes. It holds under each single merge of the classes most easily confused, but closes when four merges are combined (d = {f(MG['C1'].loc[ALL4, 'd_H'])}), while S stays far apart under every merge. Merging also removes real differences, such as the lower shares of pronouns and conjunctions above, so this shows H’s dependence on fine classes, not an error (Section 6, Table A6).</p>
<p><b>What this means in combinatorial space.</b> A text is one point among all the sequences that could be built, and the mix of classes in a passage limits which of them are within its reach. The word classes of a typical human window could be put in about 2<sup>{TYPES.loc['exact_bits', 'human_median']:.0f}</sup> different orders, and those of a typical AI-lab window in about 2<sup>{TYPES.loc['exact_bits', 'ai_median']:.0f}</sup>. Both numbers are vast, but within the median pair the AI-lab report’s is roughly {2 ** abs(TYPES.loc['exact_bits', 'median_paired_diff']):.0f} times smaller, and it is the smaller of the two in {pc(TYPES.loc['exact_bits', 'share_ai_lower'])} of pairs. The AI-lab report’s passages are built inside a smaller region of the space.</p>
<p><b>How the classes combine (S).</b> Within that smaller region, the AI-lab reports also follow fewer paths. S treats the pairings in a window as a set of independent patterns. A human window has the equivalent of {sh('pat', 'human_median'):.1f} equally strong patterns and an AI-lab window {sh('pat'):.1f}, with the strongest one carrying {both('top_q', 0)} of the weight. In the AI-lab reports, nouns stand near verbs, determiners and adjectives more often, and verbs stand near pronouns about half as often ({both('K_VERB_PRON')} of pairings). Most of this is a matter of order. When the words of each window are shuffled, which keeps the mix of classes and removes their arrangement, the gap on S falls from {abs(sh('S', 'median_paired_diff')):.2f} to {abs(sh('S_shuf', 'median_paired_diff')):.2f} bits. So the AI-lab reports do not only draw on a narrower mix. They also arrange it more regularly.</p>
<p>This regularity is not uniform along the text: from one window to the next, S moves more in the AI-lab reports than in the human papers (Local Combinatorial Shift, d = {f(get('C1', 'step_S'))}).</p>
<p>Taken together, the Form of an AI-lab report is centred on nouns and regular in its grammar. What it presents to a receiver for integration names more, and frames what it names in fewer ways.</p>
<h3>4.2 Schema: what the passages name and return to</h3>
<p>AI-lab reports are lower on M, and the reason is not that they repeat less. A window of an AI-lab report holds more schema uses ({sh('N'):.1f} against {sh('N', 'human_median'):.1f}) and more different schemas ({sh('V'):.1f} against {sh('V', 'human_median'):.1f}), while the number of repeats is the same ({sh('rep'):.1f} and {sh('rep', 'human_median'):.1f}). The same amount of return is spread over a larger set of schemas, so each use is less likely to be a return. Google’s reports were below their human papers on M in {int(GOO.level_M)} of 10. Against the cited predecessors, M keeps its direction (d = {f(get('C2', 'level_M'))}; lower in {pc(mk('C2 share of pairs with the report lower on M'))} of pairs) but did not reach significance in the planned test (adjusted p = {get('C2', 'level_M', 'p_wy'):.2f}).</p>
<p><b>What M adds to H and S.</b> M carries a difference that Form does not. Within the AI-lab reports, and within the human papers, a paper that is lower on H and S tends to be higher on M. The AI-lab reports are lower on H and S, so on that pattern their M should be higher. It is lower. With H and S held fixed, the gap on M is therefore wider: d = {f(HELD['C1'][0])} against the matched papers and {f(HELD['C2'][0])} against the predecessors, with the AI-lab report lower in {pc(HELD['C1'][1])} and {pc(HELD['C2'][1])} of pairs. This was examined after the planned tests (Appendix H).</p>
<p><b>What this means in combinatorial space.</b> The schema part of the alphabet is open: a text can always introduce another. In the median pair, a window of the AI-lab report draws in {sh('V', 'median_paired_diff'):.1f} more schemas than its human counterpart, without returning to them more often. For a receiver, each passage holds more to connect, and no more repetition to connect it by.</p>
{png('wbr_04_windows.png', 'Window densities for H, S and M, and a scatter plot of Recurrence Coverage against Recurrence Clustering', 2, '<b>The windows behind the averages, and the map.</b> Left: the distribution of windows on each axis, dashed for half A and solid for half B, scaled to equal height. Right: adjusted Coverage and Clustering for each paper; 0 is the same document with its sentences shuffled.')}
<h4>Where the repeats fall</h4>
<p>M counts returns. The Schema Recurrence Map shows where they are. Figure 3 gives one pair as an example.</p>
{map_example(3)}
<p>Over the whole corpus, the map shows two things (Table 4). First, a given schema is at work in less of the text: raw Coverage was higher in the AI-lab report in only {pc(allside('occupancy_mean'))} of all {N1} pairs. Second, the placement of the repeats is further from chance. Shuffling a paper’s sentences keeps its words and scatters its repeats, and the AI-lab reports differ from their own shuffled text by a larger margin than human papers do: adjusted Coverage was higher in {pc(allside('occupancy_mean_z'))} of pairs. The raw and adjusted values point in opposite directions, so both are needed.</p>
{t_map()}
<p>The first of these also appears in the second laboratory, and the second does not. Raw Coverage was below the human paper in {int(GOO.occupancy_mean)} of 10 Google reports and {int(OAI.occupancy_mean)} of 26 matched OpenAI reports. Adjusted Coverage was below it in {int(GOO.occupancy_mean_z)} of 10 for Google but only {int(OAI.occupancy_mean_z)} of 26 for OpenAI, and adjusted Clustering in {int(GOO.burst_share_z)} of 10 and {int(OAI.burst_share_z)} of 26. The adjusted result therefore describes a corpus that is 93% OpenAI.</p>
<h4 id="c5">When the formulas are read aloud</h4>
<p>Reading the formulas aloud brings their vocabulary into the text, and with it more repetition. It adds less to AI-lab reports: M rose by less than in the matched human paper in {pc(c5('as_stated', 'dM_spoken_ph', 'ai_lower'))} of pairs (d = {f(c5('as_stated', 'dM_spoken_ph', 'd'))}, adjusted p {pv(c5('as_stated', 'dM_spoken_ph', 'p_wy'))}; Figure A3). So the mathematics carries less of the recurrence in the AI-lab reports than in human papers. They also hold fewer formulas per 1,000 words (median {cov['math_per_1k_words']['ai']:.0f} against {cov['math_per_1k_words']['matched']:.0f}), which may account for part of this.</p>

<h3>4.3 Placing one AI-lab report in the human field</h3>
<p>The core vector can also say where a single AI-lab report stands. On half B, the typical AI-lab report lay at percentile {100 * med('ai', 'k4_pS'):.0f} of the human field on S, {100 * med('ai', 'k4_pH'):.0f} on H and {100 * med('ai', 'k4_pM'):.0f} on M. For its matched human paper the percentiles were {100 * med('match', 'k4_pS'):.0f}, {100 * med('match', 'k4_pH'):.0f} and {100 * med('match', 'k4_pM'):.0f}. The AI-lab report was the lower of the two on S in {pc(S.pos_dir_B)} of pairs, on H in {pc(H_.pos_dir_B)} and on M in {pc(M_.pos_dir_B)}. All seven scores met the bar set for them (Table 5).</p>
{t_confirm()}
<p><b>Tested against alternatives.</b> These scores are simple: a paper’s distance from the average human paper, in standard deviations, and its rank. Ten more elaborate scores were given the chance to replace them, and none met the standards set in advance. The closest, the Wasserstein distance on S, separated the groups well (d = {f(k1s.d_c1)} on half A), but z on S did so better (d = {f(SCR.loc['b0_zS', 'd_c1'])}). The simpler scores were kept because nothing more complex was shown to do better. Appendix B gives the full comparison and its statistical power.</p>
<p><b>What half B adds.</b> It was kept out of the choice of score, so it shows that the choice was not a product of chance among many candidates. It is not an independent replication of the difference itself, because the comparison in Table 2 had already used all {N1} pairs. That needs new papers.</p>
<p>Over all pairs, two of the scores are weaker than on half B. z on H is not significant against the matched papers (adjusted p = {CONF.loc['b0_zH', 'p_wy_all_c1']:.2f}), because one paper in French inflates the spread (Appendix D); the percentile on H, which uses ranks, is significant. And M is not significant against the predecessors (adjusted p = {CONF.loc['b0_zM', 'p_wy_all_c2']:.2f} for z and {CONF.loc['k4_pM', 'p_wy_all_c2']:.2f} for the percentile).</p>

<h2 id="s5">5. Discussion</h2>
<p>No matter the provenance of the proofs, be it solely AI-origin or Human–AI collaboration, these AI-lab reports present their readers with a measurably different structure from the human literature we compared them with. We measured the structure, not the reading. However, a receiving agent, or reader, can only parse the sequential structure of the document for possible integration, so a change in form is also a change in what the two sides bring to the exchange.</p>
<p>The core vector shows what that difference consists of. In Form, the AI-lab reports draw on a narrower mix of word classes than the human papers, lean on nouns, and arrange their words more regularly. In Schema, they bring a larger variety of schemas into each passage. The pattern is consistent: all three axes keep their direction in every discipline with at least 10 pairs, at every length, and from the front of a paper to its back. The AI-lab reports date from 2026 and the human papers from 2022 or earlier, so the pattern may belong to the period as much as to the way the AI-lab reports were produced.</p>
<h3>Integration demand</h3>
<p>We describe the possible consequence as a change in <b>integration demand</b>: what a text’s structure asks of a receiver who must connect its parts. Compared with a passage from the matched human papers, a passage from an AI-lab report holds more schema uses ({sh('N'):.1f} against {sh('N', 'human_median'):.1f}) and more different schemas ({sh('V'):.1f} against {sh('V', 'human_median'):.1f}), with the same number of repeats ({sh('rep'):.1f} in both). A smaller share of the AI-lab report’s schema uses are therefore returns, not because the AI-lab report repeats less, but because each passage introduces more. The receiver of an AI-lab report is given more to connect in the same space, without more repetition to connect it by.</p>
<p>Such a difference may put pressure on receivers to switch their integration strategies, and how a given receiver responds is individual to that receiver. The response comes into view when the receiver becomes a generator, and the texts they produce can be read with the same method.</p>
<h3>What the core vector contributes</h3>
<p><b>It locates a difference, and does not only detect one.</b> Each axis leads back to something that can be read on the page: H to the mix of word classes, S to the way neighbouring words are paired, and M to the schemas a passage introduces and returns to. Finding that two sets of texts differ is a first step. The core vector also says where they differ, and in which direction.</p>
<p><b>It reaches past topic.</b> H and S are also lower in the AI-lab reports than in the papers those reports cite, which address closely related problems. A difference in subject matter is therefore an unlikely explanation for the difference in Form. M keeps its direction in that comparison but did not reach significance in the planned test.</p>
<p><b>It finds a pattern shared by two laboratories.</b> Google’s reports were below their human papers on H and S in {int(GOO.level_H)} of 10 and on M in {int(GOO.level_M)} of 10, as OpenAI’s were in most pairs. On the adjusted Schema Recurrence Map, the two laboratories moved in opposite directions. This suggests a hypothesis: the core vector may capture what these generators have in common, and the map where they part. Ten reports are enough to raise it, and more are needed to test it.</p>
<p><b>It can place a single text.</b> A new AI-lab report can be scored against the human field without a matched paper of its own. The result is a position on three named axes, in place of a verdict about who wrote it. The position is relative to the field chosen. {ARYAL} notes that a library’s house style can produce differences that have nothing to do with machines, and a different set of human papers would move the reference point here too.</p>
<p>These results add a view of the language to what others have found in the mathematics. {LI} show that AI proofs differ from human ones in what they cite, and {ARYAL} that AI-written formal proofs differ in structure from those in the main human-written library. The AI-lab reports that carry such proofs to a reader differ as well, in how they are written.</p>
<h3>Directions for further study</h3>
<p>Three directions follow from this work. The first is a comparison with a formal control group: human papers written in 2025 and 2026 whose authors document that no AI was used. It would separate the period from the manner of production. {FIRST} offer a starting point: human and AI solutions to the same ten problems, where the human authors agreed to limits on discussing the problems with AI systems. The second is the receiver’s side of the exchange: the papers that build on AI-lab reports can themselves be read with the core vector, to see whether the structures they integrate leave a trace in the structures they generate. The third is the rest of the combinatorial space of symbolic abstraction, including code and formal proofs, where generators and receivers meet under different rules.</p>

<h2 id="s6">6. Limits</h2>
<ul>
<li><b>Era and authorship are confounded.</b> Changes in how everyone writes could explain part or all of the difference. Separating the two would need a formal control group: recent papers whose authors document that no AI was used. Such a group would probably have to be recruited, because AI assistance is not reliably disclosed and a search of current papers cannot rule it out.</li>
<li><b>One laboratory dominates.</b> 93% of the AI-lab reports are from OpenAI. A matched pilot found the same direction on H, S and M in ten Google reports, but not on the adjusted map (Table A5).</li>
<li><b>Half B is not a new sample</b> (Section 4.3).</li>
<li><b>Schema Recurrence differs less from the predecessors than from the matched papers.</b> The AI-lab reports are lower in {pc(mk('C2 share of pairs with the report lower on M'))} of pairs (d = {f(get('C2', 'level_M'))}), but this did not reach significance in the planned test, which adjusts for all 17 readings (p = {get('C2', 'level_M', 'p_wy'):.2f}). In checks made afterwards, M was significant under a stepwise adjustment, and its difference was larger once H and S were held fixed.</li>
<li><b>Human editing is mostly unknown.</b> Few AI-lab reports say how far people edited them.</li>
<li><b>These are paired group differences.</b> We did not test whether a single document can be classified.</li>
<li><b>The tagger and a human marker disagreed at the same rate in both groups.</b> The author checked one word from each paper in {TG['words'] // 2} pairs, with the source and the tagger’s answer hidden. They disagreed on {pc1(TG['wrong_ai'])} of words in the AI-lab reports and {pc1(TG['wrong_human'])} in the human papers (difference {pts(TG['wrong_extra'])} points, 95% interval {pts(TG['wrong_extra_lo'])} to {pts(TG['wrong_extra_hi'])}). In simulation, random errors would need to be about 40 points more common in the human papers to produce the gap on S. Not every disagreement is a tagger mistake: {OPEN.clause_openers.sum()} of the {OPEN.errors.sum()} are words such as “since” and “when”, which grammars class in more than one way. A later reading of all {OPEN.errors.sum()}, not blind, found {RD['mistake']} clear tagger mistakes and {RD['borderline']} borderline cases, which suggests a true error near 4%. The check had one marker, and cannot rule out small errors that follow a pattern (Appendix J).</li>
<li><b>H depends on fine distinctions between word classes.</b> When the classes most easily confused are merged, the gap on S stays large (d = {f(MG['C1'].loc[ALL4, 'd_S'])}), but the gap on H closes (d = {f(MG['C1'].loc[ALL4, 'd_H'])}). Merging also removes real differences in grammar, so this does not show that the gap on H is an error (Table A6). <span class="post">POST HOC</span></li>
<li><b>Two of the human papers are in French</b> and were read by an English tagger. Leaving them out changes no direction (Table A4).</li>
<li><b>Reading from PDF shifts S slightly.</b> In 26 pairs read both ways, it made the AI-lab report look {ROUTE.loc['level_S', 'pair_shift_sd']:.2f} SD less different from its human paper.</li></ul>
<h3 id="disclosure">Disclosure</h3>
<p>This study was carried out with Claude, a model made by Anthropic. Claude wrote the analysis code, ran the analyses, searched the literature and drafted the text. The author set the research question, directed the work, made the decisions on method and interpretation, reviewed the paper, and takes responsibility for it. The author is independent and unaffiliated, with no ties to, or funding from, any AI laboratory or any institution funded by the AI industry. Claude was used through an ordinary paid subscription.</p>
<p>Anthropic has an interest in two ways: four of the 200 AI-lab reports are its own, and 186 come from OpenAI, a competitor. Without the four Anthropic reports, the differences from the matched human papers are nearly unchanged (d = {NOANT['H']} on H, {NOANT['S']} on S and {NOANT['M']} on M). The analysis plan was fixed before the confirming half was scored. The paper does not judge quality or rank laboratories. The formulas, code, readings and list of papers are public, so that others can repeat the analysis and test our choices.</p>
<p><b>Data and code.</b> The code, the readings, the result tables, the plans fixed before each stage and the list of papers are at {L('https://github.com/inc-research/proof-report-structure', 'github.com/inc-research/proof-report-structure')}. Every version (this paper, with the code and tables) is archived on Zenodo: {L('https://doi.org/10.5281/zenodo.25362793', 'doi.org/10.5281/zenodo.25362793')}.</p>
<p><b>Licences.</b> This paper is released under CC BY 4.0, and the code under the MIT licence. The papers studied keep their own licences, and their text is not redistributed.</p>

<h2 id="app">Appendix</h2>
<h3>A. All 17 readings</h3>
<figure id="figA1"><div class="scroll">{forest()}</div><figcaption><b>Figure A1. Standardised differences for all 17 readings.</b> Filled dots: against matched papers (C1). Open dots: against cited predecessors (C2). Grey bars: the topic floor. Bold names met all six criteria.</figcaption></figure>
{t_robust()}
<p>All nine readings that met the criteria kept their direction without formula-heavy paragraphs, without PDF sources, and after adjusting for math density and punctuation.</p>
<h3>B. The ten alternative scores</h3>
{t_screen()}
<p>The ten candidates had to meet seven standards: S1, a significant difference that holds in at least 70% of pairs; S2, a gain over the baseline; S3, the same sign against the predecessors, in the prose-only version, without PDF sources and after adjustment, and a difference above the topic floor; S4, stability when the pairs are resampled or halved at random; S5, low cost; S6, legibility; and S7, agreement between the two halves of one document, and no dependence on length.</p>
<p>The closest rival, the Wasserstein distance on S, separated the groups well (d = {f(k1s.d_c1)}) but not as well as z on S (d = {f(SCR.loc['b0_zS', 'd_c1'])}). The share of windows outside the field’s 80% region differed between the groups (d = {f(SCR.loc['k5_HS', 'd_c1'])}) but was not reliable within single documents (ρ = {SCR.loc['k5_HS', 's7a_rho']:.2f} between a document’s two halves, against a bar of 0.7). In simulations, the baseline itself detected a planted difference of 0.5 SD only 64% of the time. Splitting is also less attractive for small samples ({FAF}). With {NA} pairs the screen had limited power, so this does not show that no better score exists.</p>
<h3>C. Reducing the readings</h3>
<p>The three headline axes stay. Another reading merges into a relative when the two are strongly correlated within both groups. A reading is dropped as negligible only if an equivalence test places it inside ±0.3, using a 90% interval ({L('https://doi.org/10.1177/1948550617697177', 'Lakens, 2017')}); ours is a bootstrap version. The margin is a convention carried over from criterion 2.</p>
{t_set()}
<p>Schema Density supports Schema Entropy and should not be counted as a separate finding: the two correlate at {f(TRIM.loc['events_per_window', 'rho_ai'])} among AI-lab reports and {f(TRIM.loc['events_per_window', 'rho_human'])} among human papers. Readings marked “unresolved” are not shown to be equal between the groups. This step is descriptive, because it relies on comparisons that had used all pairs.</p>
<h3>D. Two papers in French</h3>
<p>After the headline was settled, we found that two of the human papers are in French. One is a half-A match and belongs to the field. Its mean H is so low that it widened the spread on H and shrank half A’s d.</p>
{t_sens()}
<p>Without them no direction changes, and half A’s d on H goes from {f(sens('A', 'C1', 'b0_zH', 'd_run'))} to {f(sens('A', 'C1', 'b0_zH', 'd_without'))}. The results above stand as first run. We did not repeat the screening without these papers. Two more predecessors, in English, have damaged character encoding. They were kept.</p>
<h3>E. A matched pilot across laboratories</h3>
<p>Does the pattern appear outside one laboratory? Each of the 10 Google and 4 Anthropic reports was matched on field and length with two OpenAI reports. The matching did not use the readings. Five of the Google matches come from a neighbouring field. Every paper, and every matched human paper, was then read from PDF. The plan was fixed before the test, but the direction on H and S was already known for these reports.</p>
{t_pilot()}
<ul><li><b>Extension.</b> On H, S and M, the direction also appears in ten reports from a second laboratory.</li>
<li><b>Difference.</b> These ten reports differ from matched OpenAI reports on H: their gap to the human papers is {abs(PDIFF.loc['level_H', 'stat']):.2f} SD larger (adjusted p {pv(PDIFF.loc['level_H', 'p_adj'])}). On S and M no difference was established (p = {PDIFF.loc['level_S', 'p_adj']:.2f} and {PDIFF.loc['level_M', 'p_adj']:.2f}). A first stage, on mixed file formats, had shown a difference on M (p = {P1.loc['level_M', 'p_adj']:.2f}), which did not hold from PDF. With ten reports, only a large difference would be found reliably.</li>
<li><b>The map.</b> The first stage had also shown Google’s adjusted Coverage and Clustering running the other way. We therefore added the map to the PDF stage, where the result held. It was not tested.</li>
<li><b>Anthropic.</b> Four reports are an illustration only.</li></ul>
{png('wb_lab_01_pairs.png', 'For each Google and Anthropic report and its two matched OpenAI reports, the difference from the matched human paper on seven readings', 'A2', '<b>The pilot, report by report.</b> Each mark is one AI-lab report minus its own matched human paper. Filled: all read from PDF. Open: the first stage, on mixed formats. An asterisk marks matches from a neighbouring field.')}
<h3>F. Patterns within the corpus <span class="post">POST HOC, NOT TESTED</span></h3>
<ul><li><b>Discipline and length.</b> All nine readings kept their direction in each discipline with at least 10 pairs, in the remaining disciplines pooled, and in all four length bands.</li>
<li><b>Place in the paper.</b> They also kept it in the front, middle and back of longer papers.</li>
<li><b>Spread.</b> AI-lab reports were more alike than human papers on many readings. Their standard deviation was {spread['level_H']:.2f} of the human one on H, {spread['level_S']:.2f} on S and {spread['level_M']:.2f} on M. On adjusted Coverage it was about the same ({spread['occupancy_mean_z']:.2f}). Since 186 of the 200 AI-lab reports come from one laboratory, this may reflect that laboratory.</li></ul>
{png('wbr_03_spoken.png', 'Arrows from each paper as written to the same paper with formulas read aloud', 'A3', '<b>Where each paper moves when its formulas are read aloud.</b> Markers: as written. Arrowheads: read aloud. Left: H and S. Right: H and M. Top: half A. Bottom: half B.')}
{png('wbr_02_disciplines.png', 'The H and S plane drawn separately for 14 disciplines', 'A4', '<b>H and S by discipline</b>, for disciplines with at least five pairs. Hollow: half A. Filled: half B. Several panels hold fewer than ten pairs, so they show direction and not size.')}
{png('wbr_05_paths3d.png', 'Paths of one example pair per discipline through H, S and M', 'A5', '<b>One example pair per discipline in the observed space.</b> The pair nearest its discipline’s median difference on S was chosen by rule.')}
{png('wbr_06_recurrence.png', 'Recurrence plots for the same example pairs', 'A6', '<b>Recurrence plots of the same pairs.</b> The related score, recurrence determinism, did not separate the groups (Table A2).')}
<h3>G. Changes and errors</h3>
<p>The plan for each stage was fixed before its results were computed. Later changes were dated and are summarised here.</p>
<ul>
<li><b>Length adjustment (standard S7).</b> The first screening run removed each group’s mean along with the effect of length, which set every difference to about zero. It was corrected and rerun. Every candidate had already failed another standard, so the choice did not change.</li>
<li><b>Mathematics read as language.</b> The plan named the matched human papers, but the code compared against the cited predecessors ({int(c5('as_run', 'dM_spoken_ph', 'n'))} pairs) and gave d = {f(c5('as_run', 'dM_spoken_ph', 'd'))} for M. Section 4.2 reports the planned comparison ({int(c5('as_stated', 'dM_spoken_ph', 'n'))} pairs), where the effect is smaller and in the same direction.</li>
<li><b>Power.</b> Simulated power for a 0.5 SD difference was 0.64, short of the 0.8 intended. It was accepted as a statement of power before the plan was frozen.</li>
<li><b>Reduction rule.</b> The rule kept the member of a pair with the larger effect. The headline axes were exempted before the rule was applied, so M was kept over its window-to-window change.</li>
<li><b>Pilot conversions.</b> Four of 68 PDF conversions failed a check against the LaTeX text. They were repaired, and passed the same check, before any reading from PDF was opened.</li>
<li><b>Which schemas Coverage scores.</b> While writing out the formulas we found that the code averaged Coverage over a narrower set than our notes said: schemas used at least three times <i>that also repeat inside some window of the real text</i> (about {pc(COVN.share_used_ai)} of them in AI-lab reports and {pc(COVN.share_used_human)} in human papers). The shuffled texts were scored on the same set, where no such repeat is guaranteed, and that favours a high adjusted score. Scoring every schema used at least three times, on the same shuffles, lowers the adjusted d from {f(COVCHK.loc[('C1', 'z_used'), 'd'])} to {f(COVCHK.loc[('C1', 'z_all'), 'd'])}, with the AI-lab report higher in {pc(COVCHK.loc[('C1', 'z_all'), 'ai_higher'])} of pairs instead of {pc(COVCHK.loc[('C1', 'z_used'), 'ai_higher'])}. Against the predecessors it goes from {f(COVCHK.loc[('C2', 'z_used'), 'd'])} to {f(COVCHK.loc[('C2', 'z_all'), 'd'])}. No direction changes, and Google’s reports remain below their human papers ({int(COVCHK.loc[('C1', 'z_all'), 'google_lower'])} of 10, as first read in mixed formats). The results in this paper stand as first run. <span class="post">POST HOC</span></li></ul>
{FORMULAS}
{TAGGER}

<h2 id="refs">References</h2>
<ul class="refs">
<li>Abouzaid, M., Srivastava, N., Ward, R., &amp; Williams, L. (2026). First Proof Second Batch. {L('https://arxiv.org/abs/2606.18119', 'arXiv:2606.18119')}.</li>
<li>Aryal, S. R. (2026). Studying proof data with proof theory: the case of AI-generated mathematics. {L('https://arxiv.org/abs/2610.25357', 'arXiv:2610.25357')}.</li>
<li>Austin, N. D., Sahinidis, N. V., &amp; Trahan, D. W. (2016). Computer-aided molecular design: An introduction and review of tools, applications, and solution techniques. <i>Chemical Engineering Research and Design</i>, 116, 2–26. {L('https://arxiv.org/abs/1701.03978', 'arXiv:1701.03978')}.</li>
<li>Chen, Y., &amp; Wang, J. (2026). A Comprehensive Anatomy of Human and DeepSeek-R1 LLM Mathematical Reasoning. {L('https://arxiv.org/abs/2606.07410', 'arXiv:2606.07410')}.</li>
<li>Ding, Y. (2026). AI and Human Approaches to Mathematical Problem Solving. {L('https://arxiv.org/abs/2609.17779', 'arXiv:2609.17779')}.</li>
<li>Fafchamps, M., &amp; Labonne, J. (2017). Using split samples to improve inference on causal effects. <i>Political Analysis</i>, 25(4), 465–482. Read as the {L('https://web.stanford.edu/~fafchamp/samplesplit.pdf', 'authors’ manuscript')}.</li>
<li>Guo, Y., Jin, J., Ke, Z. T., &amp; Sui, B. (2026). The Gold Rush in AI4Math, II: What are signatures of AI-assisted Proofs? {L('https://arxiv.org/abs/2611.08412', 'arXiv:2611.08412')}.</li>
<li>Hemerik, J. (2026). Multiple Testing. {L('https://arxiv.org/abs/2606.26781', 'arXiv:2606.26781')}. The max-T method is credited there to Westfall and Young (1993).</li>
<li>Honnibal, M., Montani, I., Van Landeghem, S., &amp; Boyd, A. (2020). spaCy: Industrial-strength Natural Language Processing in Python. {L('https://doi.org/10.5281/zenodo.1212303', 'doi:10.5281/zenodo.1212303')}.</li>
<li>Hoover, D. L. (2004). Testing Burrows’s Delta. <i>Literary and Linguistic Computing</i>, 19(4), 453–475. {L('https://doi.org/10.1093/llc/19.4.453', 'doi:10.1093/llc/19.4.453')}; {L('https://mimno.infosci.cornell.edu/info3350/readings/delta.pdf', 'PDF')}.</li>
<li>Hyndman, R. J. (1996). Computing and graphing highest density regions. <i>The American Statistician</i>, 50(2), 120–126. Used for the contours in Figures 1 and A4.</li>
<li>Kapulkin, K., &amp; Kershaw, N. (2026). Reasoning is topologically simple. {L('https://arxiv.org/abs/2611.03739', 'arXiv:2611.03739')}.</li>
<li>Krug, J., &amp; Oros, D. (2024). Evolutionary accessibility of random and structured fitness landscapes. <i>Journal of Statistical Mechanics</i>, 034003. {L('https://arxiv.org/abs/2311.17432', 'arXiv:2311.17432')}.</li>
<li>Lakens, D. (2017). Equivalence tests: a practical primer for t tests, correlations, and meta-analyses. <i>Social Psychological and Personality Science</i>, 8(4), 355–362. {L('https://doi.org/10.1177/1948550617697177', 'doi:10.1177/1948550617697177')}.</li>
<li>Li, X., et al. (2026). AI has its own style in mathematical proving. {L('https://arxiv.org/abs/2611.16527', 'arXiv:2611.16527')}.</li>
<li>Nielsen, F. (2020). An elementary introduction to information geometry. <i>Entropy</i>, 22(10), 1100. {L('https://arxiv.org/abs/1808.08271', 'arXiv:1808.08271')}.</li>
<li>Shannon, C. E. (1948). A Mathematical Theory of Communication. <i>The Bell System Technical Journal</i>, 27, 379–423 and 623–656. Read as a {L(SHANURL, 'corrected reprint')}.</li>
<li>Zanotto, S. E., &amp; Aroyehun, S. (2025). Linguistic and Embedding-Based Profiling of Texts Generated by Humans and Large Language Models. <i>EMNLP 2025</i>. {L('https://arxiv.org/abs/2507.13614', 'arXiv:2507.13614')}.</li></ul>
</main></body></html>
"""
OUT.write_text(page)
print(f'{OUT.name}: {len(page) / 1e6:.1f} MB')
