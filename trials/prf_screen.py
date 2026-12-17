#!/usr/bin/env python3
"""PRF N2.2 -- screen built reports for bad conversions before any are read by hand.

    python trials/prf_screen.py [--tag human1] [--ref stage1]

One row per report of --tag (and of --ref, the AI side, for the reference bands):
  words per variant, spoken/ph and prose/ph word ratios, ph words per KB of resolved LaTeX source
  (latex route) or per PDF page (pdf route), region count, math char share, longest spoken
  paragraph (chars), unresolved \\input / \\include, and a < 1,500-word flag (analysis cut).
A report is flagged when spoken/ph is high or ph per KB / per page is low against its own
side (median +/- 3 MAD, log scale), or on fixed rules: a paragraph > 15k chars, math share > 0.7,
ph < 1,500 words, unresolved inputs. The --ref side's quantiles are printed for context. Writes trials/results/prf_screen_<tag>.csv; prints the flagged rows.
Small memory: one document at a time. READ-ONLY with respect to the corpus.
"""

import argparse
import re

import pandas as pd

import prf_build as pb
import prf_common as c
import prf_ir as ir
import prf_ir_latex as L

MIN_WORDS = 1500


def source_kb(row, route):
    if route != 'latex':
        return float('nan')
    try:
        main, root = pb.source_paths(row, route)
        return len(L.resolve_inputs(main, root).encode('utf-8')) / 1024
    except Exception:
        return float('nan')


def measures(m, cat):
    out = []
    for rid, g in m.groupby('report_id', sort=True):
        v = {r.variant: r for r in g.itertuples()}
        if not {'ph', 'prose', 'spoken'} <= set(v):
            continue
        route = v['ph'].route
        suffix = ''
        if '@' in v['ph'].doc_id:
            suffix = f'.{route}'
        meta = ir.load(rid, suffix)['meta']
        w = {k: int(v[k].n_words) for k in ('ph', 'prose', 'spoken')}
        spoken = (c.CORPUS / v['spoken'].file).read_text(encoding='utf-8')
        longest = max((len(p) for p in re.split(r'\n\s*\n', spoken)), default=0)
        kb = source_kb(cat[rid], route) if rid in cat and not suffix else float('nan')
        pages = meta.get('pages')
        out.append({'report_id': rid, 'tag': v['ph'].tag, 'route': route, 'genre': v['ph'].genre,
                    'ph_words': w['ph'], 'prose_words': w['prose'], 'spoken_words': w['spoken'],
                    'spoken_ph': w['spoken'] / max(1, w['ph']),
                    'prose_ph': w['prose'] / max(1, w['ph']),
                    'src_kb': round(kb, 1),
                    'ph_per_kb': w['ph'] / kb if kb and kb == kb else float('nan'),
                    'ph_per_page': w['ph'] / pages if pages else float('nan'),
                    'regions': len(v['ph'].region_chars.split('|')),
                    'math_char_share': float(v['ph'].math_char_share),
                    'longest_par': longest,
                    'inputs_unresolved': int(meta.get('inputs_unresolved', 0) or 0),
                    'spoken_chars': len(spoken)})
    return pd.DataFrame(out)


# Bands come from the screened side itself (median +/- 3 MAD on log scale): human proofs carry far
# more math than the AI reports, so AI-side bands flag genre, not broken conversions. Only
# measures that a broken conversion moves are used; the AI quantiles are printed for context.
ROBUST = [('spoken_ph', 'hi'), ('ph_per_kb', 'lo'), ('ph_per_page', 'lo')]
LONGEST_PAR = 15_000       # chars; AI 99% is ~4.6k, the hum-pred-0134 swallow was 25k
MATH_SHARE = 0.7


def flag(df, ref=None):
    import numpy as np
    bands = {}
    for col, side in ROBUST:
        x = np.log(df[col].dropna().clip(lower=1e-9))
        med, mad = x.median(), 1.4826 * (x - x.median()).abs().median()
        bands[col] = (side, float(np.exp(med - 3 * mad)), float(np.exp(med + 3 * mad)))
    reasons = []
    for r in df.itertuples():
        why = []
        for col, (side, lo, hi) in bands.items():
            x = getattr(r, col)
            if x != x:
                continue
            if side == 'lo' and x < lo:
                why.append(f'{col}<{lo:.3g}')
            if side == 'hi' and x > hi:
                why.append(f'{col}>{hi:.3g}')
        if r.longest_par > LONGEST_PAR:
            why.append(f'longest_par={r.longest_par}')
        if r.math_char_share > MATH_SHARE:
            why.append(f'math_share={r.math_char_share:.2f}')
        if r.ph_words < MIN_WORDS:
            why.append(f'ph<{MIN_WORDS}w')
        if r.inputs_unresolved:
            why.append(f'inputs_unresolved={r.inputs_unresolved}')
        reasons.append('; '.join(why))
    df = df.copy()
    df['flags'] = reasons
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='human1')
    ap.add_argument('--ref', default='stage1')
    a = ap.parse_args(argv)
    cat = pb.catalog()
    m = c.manifest([a.tag, a.ref])
    df = measures(m, cat)
    ref = df[df.tag == a.ref]
    out = flag(df[df.tag == a.tag], ref)
    path = c.RES / f'prf_screen_{a.tag}.csv'
    out.round(4).to_csv(path, index=False)
    ref.round(4).to_csv(c.RES / f'prf_screen_{a.ref}_ref.csv', index=False)
    cols = ['spoken_ph', 'prose_ph', 'ph_per_kb', 'ph_per_page', 'math_char_share', 'longest_par',
            'ph_words', 'regions']
    print('reference (%s) quantiles 1/50/99%%:' % a.ref)
    print(ref[cols].quantile([0.01, 0.5, 0.99]).round(3).to_string())
    print(f'{a.tag}: quantiles 1/50/99%:')
    print(out[cols].quantile([0.01, 0.5, 0.99]).round(3).to_string())
    fl = out[out['flags'] != '']
    print(f'\n{len(out)} reports, {len(fl)} flagged -> {path}')
    with pd.option_context('display.width', 200, 'display.max_colwidth', 90,
                           'display.max_rows', 500):
        print(fl[['report_id', 'route', 'ph_words', 'spoken_ph', 'ph_per_kb', 'longest_par',
                  'flags']].round(2).to_string(index=False))
    return out


if __name__ == '__main__':
    main()
