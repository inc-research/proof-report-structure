#!/usr/bin/env python3
"""PRF step 3 -- approved reports -> IR -> variant documents, math table and manifest.

    python trials/prf_build.py --ids ant-004 goo-010 oai-0120 ant-doc-011
    python trials/prf_build.py --all            # every approved catalog row
    python trials/prf_build.py --ids goo-010 --route pdf --tag check
    python trials/prf_build.py --all --catalog human --tag human1   # catalog_human.csv

Route per report (catalog formats_available): LaTeX source when present (repo source, Hexagon
src/, or arXiv e-print), else Markdown for repo docs, else PDF. --route forces one, for the
cross-check documents (their doc_ids carry the route: goo-010@pdf-ph).

Outputs under prove/corpus_proofs/:
  ir/<report_id>[.<route>].json          the IR
  docs/<doc_id>.txt                      doc_id = <report_id>[@route]-<variant>
  math/<report_id>[.<route>].jsonl       one record per math object: payload, class tokens,
                                         character span in each variant (null where dropped)
  manifest.csv                           surfaceX1 columns + PRF columns, one row per doc
  SHA256SUMS                             docs/, math/, manifest.csv
READ-ONLY with respect to takeX/.
"""

import argparse
import csv
import hashlib
import json
import pathlib
import re
import sys

import prf_ir as ir
import prf_math as pm
import prf_render as rd

ROOT = ir.ROOT
CORPUS = ir.CORPUS
DOCS = CORPUS / 'docs'
MATH = CORPUS / 'math'
MANIFEST = CORPUS / 'manifest.csv'
CATALOG = ROOT / 'prove' / 'catalog.csv'
CATALOG_HUMAN = ROOT / 'prove' / 'catalog_human.csv'
SX1_FIELDS = ['doc_id', 'file', 'generator', 'generator_version', 'source_type', 'prompt_id',
              'prompt_text', 'replicate', 'params', 'seed', 'date', 'post_processing',
              'seam_char', 'seam_label_before', 'seam_label_after', 'region_chars',
              'region_prompt_ids', 'region_words', 'variant', 'raw_file', 'raw_sha256', 'notes']
PRF_FIELDS = ['report_id', 'route', 'lab', 'kind', 'genre', 'family', 'discipline', 'title',
              'formalized', 'source_format_used', 'region_labels', 'math_inline_n',
              'math_display_n', 'math_char_share', 'math_per_1k_words', 'code_n', 'n_words',
              'excluded_sections', 'human_involvement', 'provenance_note', 'lean_url', 'tag']
POST = {
    'ph': 'IR (prf_ir_*) -> ph: inline math -> "{i}", display math -> "{d}", code -> "{c}"; '
          'captions, footnotes, tables, code/Lean blocks, references and back matter dropped; '
          '\\cite -> "[1]", \\ref -> "1"',
    'prose': 'as ph, then headings, theorem heads, title, stand-alone display blocks, '
             'list items without terminal punctuation and paragraphs > 50% math dropped',
    'spoken': 'as ph, but math verbalised to English (prf_verbalize.py)',
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def human_row(r):
    """A catalog_human.csv row with the AI-catalog fields build_one reads (arXiv-sourced)."""
    r = dict(r)
    r.update({'math_origin': 'human', 'family': '', 'date': r['published'],
              'repo': 'arxiv.org', 'repo_sha': r['arxiv_id'], 'formalized': '0',
              'human_involvement': '', 'url_lean': '', 'main_source': '', 'path': ''})
    return r


def catalog():
    with open(CATALOG, newline='', encoding='utf-8') as f:
        out = {r['report_id']: r for r in csv.DictReader(f)}
    if CATALOG_HUMAN.exists():
        with open(CATALOG_HUMAN, newline='', encoding='utf-8') as f:
            out.update({r['report_id']: human_row(r) for r in csv.DictReader(f)})
    return out


def pick_route(row, forced=None):
    raw = ir.RAW / row['report_id']
    if forced:
        return forced
    if row['genre'] == 'repo_doc':
        return 'md'
    if row['lab'] == 'human':   # e-print LaTeX when it has a LaTeX main file, else the PDF
        import prf_ir_latex as L  # (plain TeX / AMS-TeX sources have no \begin{document})
        src = raw / 'arxiv_src'
        try:
            return 'latex' if src.is_dir() and L.find_main(src) else 'pdf'
        except FileNotFoundError:
            return 'pdf'
    if (raw / 'arxiv_src').exists() or (raw / 'src').exists() or \
            (row['lab'] == 'openai' and row['main_source']):
        return 'latex'
    return 'pdf'


def source_paths(row, route):
    import prf_ir_latex as L
    raw = ir.RAW / row['report_id']
    if route == 'latex':
        for sub in ('arxiv_src', 'src'):
            if (raw / sub).exists():
                return L.find_main(raw / sub), raw / sub
        main = raw / row['main_source']
        if '\\begin{document}' not in L.strip_comments(main.read_text(encoding='utf-8',
                                                                         errors='replace')):
            main = L.find_main(raw)             # the catalog's guess was a section file
        root = main.parent
        return main, root
    if route == 'md':
        return raw / pathlib.PurePosixPath(row['path']).name, None
    pdfs = sorted(raw.glob('*.pdf'))
    if not pdfs:
        raise FileNotFoundError(f'{row["report_id"]}: no PDF')
    return pdfs[0], None


def convert(row, route):
    path, root = source_paths(row, route)
    if route == 'latex':
        import prf_ir_latex as L
        meta, blocks = L.convert(path, root)
    elif route == 'md':
        import prf_ir_md as D
        meta, blocks = D.convert(path)
    else:
        import prf_ir_pdf as P
        meta, blocks = P.convert(path)
    oid = 0
    for b in blocks:
        for s in b['segments']:
            if s['k'] == 'm':
                s['oid'] = oid
                oid += 1
    return path, meta, blocks


def excluded_sections(blocks):
    return sorted({b['section'][0] for b in blocks if b['section'] and
                   any(rd.BACK_MATTER.match(x) for x in b['section'][:2])})


def build_one(row, route, tag, forced):
    rid = row['report_id']
    suffix = f'.{route}' if forced else ''
    doc_base = f'{rid}@{route}' if forced else rid
    path, meta, blocks = convert(row, route)
    ir.save(rid, meta, blocks, suffix=suffix)
    objects = [s for b in blocks for s in b['segments'] if s['k'] == 'm']
    spans = {v: {} for v in rd.VARIANTS}
    out_rows = []
    c = ir.counts(blocks)
    for variant in rd.VARIANTS:
        text, regions, math = rd.render(blocks, variant)
        if not text:
            raise AssertionError(f'{rid} {variant}: empty render')
        for m, obj in zip(math, [o for o in objects if any(True for _ in [0])]):
            pass
        # spans keyed by object id (render keeps segment order, so walk kept objects in order)
        kept = [s for b in blocks if rd.keep(b, variant) for s in b['segments'] if s['k'] == 'm']
        if len(kept) != len(math):
            raise AssertionError(f'{rid} {variant}: {len(kept)} kept math objects, {len(math)} spans')
        for s, m in zip(kept, math):
            spans[variant][s['oid']] = (m['start'], m['end'])
        doc_id = f'{doc_base}-{variant}'
        DOCS.mkdir(parents=True, exist_ok=True)
        (DOCS / f'{doc_id}.txt').write_text(text, encoding='utf-8')
        cuts = [a for a, _ in regions] or [0]
        labels = [l for _, l in regions] or ['all']
        words = [len(text[a:b].split()) for a, b in zip(cuts, cuts[1:] + [len(text)])]
        n_words = len(text.split())
        math_chars = sum(len(o['v']) for o in objects)
        out_rows.append({
            'doc_id': doc_id, 'file': f'docs/{doc_id}.txt', 'generator': row['lab'],
            'generator_version': row['math_origin'],
            'source_type': 'model' if row['kind'] == 'ai' else 'human',
            'prompt_id': row['family'] or rid, 'prompt_text': row['title'], 'replicate': 1,
            'params': '', 'seed': '', 'date': row['date'],
            'post_processing': POST[variant].format(i=rd.PH['inline'], d=rd.PH['display'],
                                                    c=rd.PH['code']),
            'seam_char': '', 'seam_label_before': '', 'seam_label_after': '',
            'region_chars': '|'.join(map(str, cuts)),
            'region_prompt_ids': '|'.join(f'r{k}' for k in range(len(cuts))),
            'region_words': '|'.join(map(str, words)), 'variant': variant,
            'raw_file': str(path.relative_to(ir.RAW)), 'raw_sha256': sha256(path),
            'notes': f'catalog {rid}; {row["repo"]}@{row["repo_sha"][:12]}',
            'report_id': rid, 'route': route, 'lab': row['lab'], 'kind': row['kind'],
            'genre': row['genre'], 'family': row['family'], 'discipline': row['discipline'],
            'title': row['title'], 'formalized': row['formalized'],
            'source_format_used': meta['source_format'],
            'region_labels': '|'.join(l.replace('|', '/') for l in labels),
            'math_inline_n': c['inline'], 'math_display_n': c['display'],
            'math_char_share': round(math_chars / max(1, math_chars + c['text_chars']), 4),
            'math_per_1k_words': round(1000 * len(math) / max(1, n_words), 2),
            'code_n': c['code'], 'n_words': n_words,
            'excluded_sections': '|'.join(excluded_sections(blocks)),
            'human_involvement': row['human_involvement'],
            'provenance_note': ' / '.join(meta.get('thanks', [])),
            'lean_url': row['url_lean'], 'tag': tag})
    MATH.mkdir(parents=True, exist_ok=True)
    with open(MATH / f'{rid}{suffix}.jsonl', 'w', encoding='utf-8') as f:
        for s in objects:
            toks = pm.tokens_of(s)
            f.write(json.dumps({'oid': s['oid'], 'mode': s['mode'], 'src': s.get('src', 'latex'),
                                'v': s['v'], 'tokens': toks,
                                'spans': {v: spans[v].get(s['oid']) for v in rd.VARIANTS}},
                               ensure_ascii=False) + '\n')
    return out_rows, meta, c


def write_manifest(new_rows):
    old = []
    if MANIFEST.exists():
        with open(MANIFEST, newline='', encoding='utf-8') as f:
            old = list(csv.DictReader(f))
    ids = {r['doc_id'] for r in new_rows}
    rows = [r for r in old if r['doc_id'] not in ids] + new_rows
    rows.sort(key=lambda r: r['doc_id'])
    with open(MANIFEST, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=SX1_FIELDS + PRF_FIELDS)
        w.writeheader()
        w.writerows(rows)
    files = sorted(DOCS.glob('*.txt')) + sorted(MATH.glob('*.jsonl')) + [MANIFEST]
    (CORPUS / 'SHA256SUMS').write_text(''.join(f'{sha256(p)}  {p.relative_to(CORPUS)}\n'
                                              for p in files))
    return rows


MEM_GUARD_MB = 1200      # one report's build may not pass this RSS (machine: 2.7 GB, no swap)


class MemoryGuard(Exception):
    pass


def _rss_mb():
    with open('/proc/self/statm') as f:
        return int(f.read().split()[1]) * 4096 / 2**20


def guarded(fn, *args):
    """fn(*args), interrupted (MemoryGuard) if this process's RSS passes MEM_GUARD_MB."""
    import _thread
    import threading
    stop, tripped = threading.Event(), []

    def watch():
        while not stop.wait(0.5):
            if _rss_mb() > MEM_GUARD_MB and not stop.is_set():
                tripped.append(_rss_mb())
                _thread.interrupt_main()
                return
    t = threading.Thread(target=watch, daemon=True)
    t.start()
    try:
        return fn(*args)
    except KeyboardInterrupt:
        if tripped:
            raise MemoryGuard(f'RSS {tripped[0]:.0f} MB > {MEM_GUARD_MB} MB') from None
        raise
    finally:
        stop.set()
        t.join()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--ids', nargs='*', default=[])
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--route', choices=('latex', 'md', 'pdf'))
    ap.add_argument('--tag', default='')
    ap.add_argument('--catalog', choices=('ai', 'human'), default='ai',
                    help='which approved rows --all selects (catalog.csv or catalog_human.csv)')
    a = ap.parse_args(argv)
    cat = catalog()
    ids = [r for r in cat if cat[r]['approved'] and (cat[r]['lab'] == 'human') ==
           (a.catalog == 'human')] if a.all else a.ids
    rows, failed = [], []
    for rid in ids:
        row = cat[rid]
        route = pick_route(row, a.route)
        try:
            new, meta, c = guarded(build_one, row, route, a.tag, a.route is not None)
        except Exception as e:                      # log and continue; listed at the end
            failed.append((rid, route, f'{type(e).__name__}: {e}'[:300]))
            print(f'{rid:12s} {route:5s} FAILED {failed[-1][2]}', flush=True)
            import gc
            gc.collect()                            # free a guarded report's memory
            continue
        rows += new
        print(f'{rid:12s} {route:5s} blocks {c["blocks"]:4d} inline {c["inline"]:5d} display '
              f'{c["display"]:4d}  words ph/prose/spoken '
              + '/'.join(str(r['n_words']) for r in new) + f'  regions {len(new[0]["region_chars"].split("|"))}',
              flush=True)
    write_manifest(rows)
    if failed:
        (CORPUS / 'BUILD_FAILURES.csv').write_text(
            'report_id,route,error\n' + ''.join(f'{r},{rt},"{e.replace(chr(34), chr(39))}"\n'
                                                 for r, rt, e in failed), encoding='utf-8')
    print(f'built {len(rows) // 3} reports, failed {len(failed)}')
    return rows


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
