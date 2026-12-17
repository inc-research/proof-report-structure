#!/usr/bin/env python3
"""PRF N3.1 -- the segmenter (pre-statement section 2).

What this builds: equal-length passages of every proof report. Each `ph` document is cut into
  5,000-token segments at paragraph breaks, at most 4 are kept, spread evenly, and the `prose` and
  `spoken` versions are cut at exactly the same paragraphs.
Why: reports run from 700 to 57,000 words and length alone moves the readings (section 1.2), so
  the unit of measurement is a fixed-length passage, not the document.

    python trials/prf_segment.py            # -> trials/results/prf_segment_table.csv

Method.
  * Paragraph map. The renderer joins kept IR blocks with a blank line, one paragraph per block.
    Rendering each block alone (prf_render.render([block], variant)) gives that paragraph's text;
    the joined paragraphs must equal the saved document byte for byte (as end.read_text reads it),
    or the document is refused. So every paragraph knows its IR block index.
  * Cuts (ph only). Paragraph starts are mapped to tokens with searchsorted over the cached
    token_char. From cut 0, each next cut is the paragraph start (or the document end) nearest
    previous cut + 5,000, strictly after the previous cut. n = floor(T / 5000) segments are cut;
    the remainder after the n-th cut is dropped. k = min(4, n) of them are kept, at positions
    round(linspace(0, n - 1, k)). 1,500 <= T < 5,000: one segment [0, T), flagged short.
    T < 1,500: excluded (one row, segment -1).
  * Same passage in every variant. A ph segment is a range of IR blocks [block_lo, block_hi). In
    prose and spoken the segment is every kept paragraph whose block falls in that range, mapped
    to that variant's own tokens. prose may be shorter, or empty (flagged).
  * doc_index. A fixed index over the sorted doc_ids of the whole manifest, used in the null seed
    [SEED, family, doc_index, segment, draw]; it does not move when tags are filtered.
READ-ONLY with respect to takeX/ and the corpus.
"""

import argparse
import json

import numpy as np
import pandas as pd

import prf_common as c
import prf_ir as ir
import prf_render as rd
import elementary_new_docs as end

SEG = 5000
MAX_SEG = 4
MIN_TOKENS = 1500
OUT = c.RES / 'prf_segment_table.csv'


def ir_of(row):
    """The IR a document was rendered from: <report>[.<route>].json (forced routes carry '@')."""
    return ir.load(row.report_id, f'.{row.route}' if '@' in row.doc_id else '')


def paragraph_map(blocks, variant, text):
    """[(block_index, char_start)] per paragraph of the rendered variant; refuses a mismatch."""
    paras, starts, pos = [], [], 0
    for i, b in enumerate(blocks):
        if not rd.keep(b, variant):
            continue
        t, _, _ = rd.render([b], variant)
        if not t:
            continue
        paras.append(t)
        starts.append((i, pos))
        pos += len(t) + 2
    if '\n\n'.join(paras) != text:
        raise AssertionError(f'{variant}: paragraph map does not reproduce the saved text')
    return starts


def token_char(row):
    with np.load(c.CACHE / f'{row.doc_id}.npz', allow_pickle=True) as z:
        if str(z['signature']) != c._signature(row):
            raise AssertionError(f'{row.doc_id}: tag cache is stale')
        return z['token_char']


def cut_points(par_tok, T, seg=SEG):
    """Full-length cuts [0, c1, ..., cn] on paragraph-start tokens (and T)."""
    cands = np.unique(np.append(np.asarray(par_tok, dtype=np.int64), T))
    n = T // seg
    cuts = [0]
    for _ in range(n):
        later = cands[cands > cuts[-1]]
        if not len(later):
            break
        nxt = int(later[np.argmin(np.abs(later - (cuts[-1] + seg)))])
        cuts.append(nxt)
        if nxt == T:
            break
    return cuts


def choose(n, k=MAX_SEG):
    k = min(k, n)
    return sorted(set(int(round(x)) for x in np.linspace(0, n - 1, k))) if k else []


def segment_rule(par_tok, T, seg=SEG, min_tokens=MIN_TOKENS):
    """[(position, n_full, tok_lo, tok_hi, short)] for one ph document; [] if excluded."""
    if T < min_tokens:
        return []
    if T < seg:
        return [(0, 1, 0, T, True)]
    cuts = cut_points(par_tok, T, seg)
    n = len(cuts) - 1
    return [(p, n, cuts[p], cuts[p + 1], False) for p in choose(n)]


def tok_range(tc, starts, blo, bhi, text_len):
    """Token range of the paragraphs whose block is in [blo, bhi), in one variant."""
    inside = [k for k, (b, _) in enumerate(starts) if blo <= b < bhi]
    if not inside:
        return 0, 0
    a = starts[inside[0]][1]
    e = starts[inside[-1] + 1][1] if inside[-1] + 1 < len(starts) else text_len + 2
    return int(np.searchsorted(tc, a, 'left')), int(np.searchsorted(tc, e - 2, 'left'))


def doc_index_table(m):
    return {d: i for i, d in enumerate(sorted(m.doc_id))}


def segment_report(rows, doc_index, math_repair):
    """All segment rows for one report-route: rows = its manifest rows keyed by variant."""
    ph = rows['ph']
    blocks = ir_of(ph)['blocks']
    per = {}
    for v, row in rows.items():
        text = end.read_text(c.CORPUS / row.file)
        per[v] = (paragraph_map(blocks, v, text), token_char(row), len(text))
    starts, tc, _ = per['ph']
    T = len(tc)
    par_tok = [int(np.searchsorted(tc, s, 'left')) for _, s in starts]
    tok2block = dict(zip(par_tok, [b for b, _ in starts]))
    segs = segment_rule(par_tok, T)
    out = []
    base = {'report_id': ph.report_id, 'route': ph.route, 'kind': ph.kind, 'lab': ph.lab,
            'genre': ph.genre, 'discipline': ph.discipline, 'family': ph.family,
            'human_involvement': ph.human_involvement, 'math_repair': math_repair,
            'pdf_route': ph.route == 'pdf', 'T_ph': T}
    if not segs:
        for v, row in rows.items():
            out.append({**base, 'doc_id': row.doc_id, 'variant': v,
                        'doc_index': doc_index[row.doc_id], 'segment': -1, 'position': -1,
                        'n_full': 0, 'block_lo': -1, 'block_hi': -1, 'tok_lo': -1, 'tok_hi': -1,
                        'n_tokens': 0, 'short': False, 'excluded': True, 'empty': False})
        return out
    for s, (p, n, lo, hi, short) in enumerate(segs):
        blo = tok2block.get(lo, 0)
        bhi = tok2block.get(hi, len(blocks)) if hi < T else len(blocks)
        for v, row in rows.items():
            st, tcv, L = per[v]
            a, e = (lo, hi) if v == 'ph' else tok_range(tcv, st, blo, bhi, L)
            out.append({**base, 'doc_id': row.doc_id, 'variant': v,
                        'doc_index': doc_index[row.doc_id], 'segment': s, 'position': p,
                        'n_full': n, 'block_lo': blo, 'block_hi': bhi, 'tok_lo': a, 'tok_hi': e,
                        'n_tokens': e - a, 'short': short, 'excluded': False, 'empty': e <= a})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', nargs='*', help='report ids (with @route for forced routes)')
    a = ap.parse_args(argv)
    m = c.manifest()
    dix = doc_index_table(m)
    m['base'] = m.doc_id.str.rsplit('-', n=1).str[0]
    out, bad = [], []
    for base, g in m.groupby('base', sort=True):
        if a.only and base not in a.only:
            continue
        rows = {r.variant: r for r in g.itertuples()}
        meta = ir_of(rows['ph'])['meta']
        repair = str(meta.get('math_repair', 'None')) != 'None'
        try:
            out += segment_report(rows, dix, repair)
        except AssertionError as err:
            bad.append((base, str(err)))
    t = pd.DataFrame(out)
    c.RES.mkdir(parents=True, exist_ok=True)
    if not a.only:
        t.to_csv(OUT, index=False)
    ph = t[t.variant == 'ph']
    used = ph[~ph.excluded]
    print(f'{ph.doc_id.nunique()} ph documents: {used.doc_id.nunique()} segmented, '
          f'{ph[ph.excluded].doc_id.nunique()} excluded (< {MIN_TOKENS}), '
          f'{used[used.short].doc_id.nunique()} short; {len(used)} ph segments; '
          f'prose empty {int(t[(t.variant == "prose") & t.empty].shape[0])}; '
          f'peak {c.peak_rss_mb():.0f} MB')
    for b, e in bad:
        print(f'REFUSED {b}: {e}')
    return t, bad


if __name__ == '__main__':
    main()
