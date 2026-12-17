#!/usr/bin/env python3
"""PRF step 1b -- the human side of the catalog: prove/catalog_human.csv (+ CATALOG_HUMAN_SUMMARY.md).

    python trials/prf_catalog_human.py [--k 3] [--stage refs|pred|match|all]

Two strata, both pre-generative-AI (arXiv v1 before 2022-11-30, the public release of ChatGPT):

  human_pred     CITED PREDECESSORS. For every approved AI paper, its references are read from
                 the fetched source (.bib / \\bibitem / .bbl; for PDF-route papers the reference
                 list and the "[n]" citations in the body). Each reference is scored by how often
                 the body cites it. The k most-cited references that resolve to an arXiv paper
                 dated before the cut-off are kept: the work a proof leans on hardest.
                 Resolution: an arXiv id in the entry, else an arXiv title search (accepted at
                 title similarity >= 0.90 AND a surname of the arXiv paper's authors appearing
                 in the reference entry). Titles are read from AMS-style ("A. Author, Title,
                 Journal") and period-style ("A. Author. Title. Journal") entries; numeric
                 ("[12]") and alphabetic ("[AGHP92]") keys are both read; a PDF whose references
                 the converter did not mark is read from the PDF text after its References
                 heading.
  human_matched  MATCHED-FIELD SAMPLE. One human paper per AI paper, drawn (fixed seed) from the
                 arXiv categories of the AI paper's discipline, submitted 2010-01 .. 2022-11, with
                 a page count (arXiv comment field) within +-25% of the AI paper's PDF page count;
                 if six draws find none, six more draws (a separate rng seeded by the report id,
                 so other papers' draws are unchanged) at +-40%.
                 Never a paper already chosen as a predecessor.

Only metadata is fetched here (arXiv API, cached under prove/catalog_meta/arxiv/). Rows are written
unapproved; bodies are fetched by prf_fetch.py once the user approves.
READ-ONLY with respect to takeX/.
"""

import argparse
import collections
import csv
import difflib
import hashlib
import json
import pathlib
import random
import re
import time
import unicodedata
import urllib.parse
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROVE = ROOT / 'prove'
RAW = PROVE / 'corpus_proofs' / 'raw'
META = PROVE / 'catalog_meta'
API_CACHE = META / 'arxiv'
REFS = META / 'refs'
OUT = PROVE / 'catalog_human.csv'
SUMMARY = PROVE / 'CATALOG_HUMAN_SUMMARY.md'
CUTOFF = '2022-11-30'
SEED = 20261126
PAUSE = 5.0
NS = {'a': 'http://www.w3.org/2005/Atom', 'arxiv': 'http://arxiv.org/schemas/atom'}
UA = {'User-Agent': 'prf-catalog-human/0.1 (research corpus builder)'}

ARXIV_ID = re.compile(r'(?<![\w.])(?:arXiv[:\s/]*|arxiv\.org/(?:abs|pdf)/|eprint\s*=\s*[{"]?)'
                      r'((?:\d{4}\.\d{4,5})|(?:[a-z\-]+(?:\.[A-Z]{2})?/\d{7}))(v\d+)?', re.I)
ARXIV_BARE = re.compile(r'\b(\d{4}\.\d{4,5})(v\d+)?\b')
DOI = re.compile(r'\b(10\.\d{4,9}/[^\s},]+)')
CITE = re.compile(r'\\(?:cite|citep|citet|citealp|citealt|parencite|textcite|autocite|Cite|'
                  r'Citet|Citep|citeauthor|citeyear)\*?(?:\s*\[[^\]]*\]){0,2}\s*\{([^}]+)\}')

# discipline (OpenAI overview headings; used for every lab) -> arXiv categories
CATEGORIES = {
    'Number theory': ['math.NT'],
    'Algebraic and complex geometry': ['math.AG', 'math.CV'],
    'Real and complex analysis': ['math.CA', 'math.CV'],
    'Convex and metric geometry': ['math.MG'],
    'Theoretical computer science': ['cs.CC', 'cs.DS'],
    'Dynamical systems and ergodic theory': ['math.DS'],
    'Combinatorics': ['math.CO'],
    'Algebra': ['math.RA', 'math.AC', 'math.RT'],
    'Probability and statistical mechanics': ['math.PR'],
    'Mathematical logic': ['math.LO'],
    'Group theory': ['math.GR'],
    'Mathematical physics': ['math-ph'],
    'Operator algebras': ['math.OA'],
    'Topology': ['math.GT', 'math.AT'],
    'Functional analysis': ['math.FA'],
    'Differential geometry': ['math.DG'],
    'Partial differential equations': ['math.AP'],
    'Game theory and algorithms': ['cs.GT', 'cs.DS'],
    'Learning theory': ['cs.LG', 'stat.ML'],
    'High-energy theory': ['hep-th'],
}
# disciplines for the non-OpenAI papers (the catalog leaves them blank or generic)
DISCIPLINE_OVERRIDE = {
    'goo-001': 'Game theory and algorithms', 'goo-002': 'Game theory and algorithms',
    'goo-006': 'Game theory and algorithms', 'goo-009': 'Game theory and algorithms',
    'goo-010': 'Learning theory', 'ant-003': 'High-energy theory',
    'ant-004': 'High-energy theory',
}


# ---------------------------------------------------------------- arXiv API (cached, throttled)

_last = [0.0]


def api(params):
    key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:24]
    path = API_CACHE / f'{key}.xml'
    if path.exists():
        return path.read_bytes()
    wait = PAUSE - (time.time() - _last[0])
    if wait > 0:
        time.sleep(wait)
    url = 'https://export.arxiv.org/api/query?' + urllib.parse.urlencode(params)
    for k in range(7):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90) as r:
                data = r.read()
            break
        except urllib.error.HTTPError as e:
            if k == 6:
                raise
            time.sleep(60 * (k + 1) if e.code in (429, 503) else 6 * (k + 1))
        except Exception:
            if k == 6:
                raise
            time.sleep(6 * (k + 1))
    _last[0] = time.time()
    API_CACHE.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def entries(xml):
    out = []
    for e in ET.fromstring(xml).findall('a:entry', NS):
        aid = e.findtext('a:id', '', NS).rsplit('/abs/', 1)[-1]
        if not aid or 'api/errors' in aid:
            continue
        prim = e.find('arxiv:primary_category', NS)
        out.append({'arxiv_id': re.sub(r'v\d+$', '', aid), 'version_id': aid,
                    'title': re.sub(r'\s+', ' ', e.findtext('a:title', '', NS)).strip(),
                    'published': e.findtext('a:published', '', NS)[:10],
                    'authors': [a.findtext('a:name', '', NS) for a in e.findall('a:author', NS)],
                    'primary': prim.get('term') if prim is not None else '',
                    'categories': [c.get('term') for c in e.findall('a:category', NS)],
                    'comment': re.sub(r'\s+', ' ', e.findtext('arxiv:comment', '', NS) or ''),
                    'doi': e.findtext('arxiv:doi', '', NS) or ''})
    return out


def by_ids(ids):
    out = {}
    ids = sorted(set(ids))
    for i in range(0, len(ids), 50):
        chunk = ids[i:i + 50]
        for e in entries(api({'id_list': ','.join(chunk), 'max_results': len(chunk)})):
            out[e['arxiv_id']] = e
    return out


def norm(t):
    t = re.sub(r'\\[A-Za-z]+|[{}$\\]', ' ', t or '')
    return re.sub(r'[^a-z0-9]+', ' ', t.lower()).strip()


STOP = {'the', 'for', 'and', 'with', 'from', 'into', 'over', 'every', 'all', 'via', 'are', 'not',
        'its', 'that', 'time', 'on', 'of', 'in', 'a', 'an', 'to', 'by', 'is', 'as', 'at', 'or'}


def fold(t):
    t = unicodedata.normalize('NFKD', t or '')
    return re.sub(r'[^a-z]+', ' ', ''.join(ch for ch in t if not unicodedata.combining(ch)).lower())


def author_overlap(meta, raw):
    """True when a surname of the arXiv paper's authors appears as a word of the reference."""
    words = set(fold(raw).split())
    for name in meta['authors']:
        parts = fold(name).split()
        if parts and len(parts[-1]) >= 2 and parts[-1] in words:
            return True
    return False


def by_title(title, raw=''):
    words = [w for w in norm(title).split() if len(w) > 2 and w not in STOP][:7]
    if len(words) < 2:
        return None
    hits = entries(api({'search_query': ' AND '.join(f'ti:{w}' for w in words),
                        'max_results': 5}))
    ok = [h for h in hits
          if difflib.SequenceMatcher(None, norm(title), norm(h['title'])).ratio() >= 0.90
          and author_overlap(h, raw)]
    return max(ok, key=lambda h: difflib.SequenceMatcher(None, norm(title),
                                                         norm(h['title'])).ratio(),
               default=None)


# ---------------------------------------------------------------- references from sources

def detex(s):
    from pylatexenc.latex2text import LatexNodes2Text
    try:
        return re.sub(r'\s+', ' ', LatexNodes2Text(math_mode='verbatim').latex_to_text(s)).strip()
    except Exception:
        return re.sub(r'\s+', ' ', re.sub(r'\\[A-Za-z]+|[{}]', ' ', s)).strip()


NAME = r"(?:[A-Z][a-z]?\.(?:\s*-?\s*[A-Z][a-z]?\.)*\s*)+(?:(?:de|van|der|von|da|di|du|le|la|del)\s+)*" \
       r"[A-Z\u00C0-\u017F][\w'’\-\u00C0-\u017F]+(?:\s+[A-Z][\w'’\-]+)?(?:,?\s+Jr\.?)?"
AUTHOR = re.compile(rf'^(?:and\s+)?{NAME}(?:\s+and\s+{NAME})*$')
AUTHOR_DOT = re.compile(rf'^(?:and\s+)?{NAME}(?:\s+and\s+{NAME})*\.\s+(.+)$', re.S)
VENUE = re.compile(r'^(?:in\s|vol\b|pp\b|no\b|preprint|arXiv|available|to appear|ed\.|eds\.)', re.I)


def comma_split(body):
    """Split at commas outside parentheses / brackets."""
    out, depth, cur = [], 0, ''
    for ch in body:
        depth += ch in '([{'
        depth -= ch in ')]}'
        if ch == ',' and depth <= 0:
            out.append(cur.strip())
            cur = ''
        else:
            cur += ch
    return out + [cur.strip()]


def ref_title(body):
    """Title of a reference entry in AMS style ("A. B, C. D, and E. F, Title, Journal 1 (2000)")
    or period style ("A. B, C. D. Title. Journal 1, 2000"); None if no author run is found."""
    body = re.sub(r'\s+', ' ', body.replace('~', ' ').replace('\xa0', ' ')).strip()
    segs = comma_split(body)
    i = 0
    while i < len(segs) and AUTHOR.match(segs[i]):
        i += 1
    if i < len(segs):
        m = AUTHOR_DOT.match(segs[i])
        if m:                                           # period style
            rest = ', '.join([m.group(1)] + segs[i + 1:])
            t = re.split(r'(?<=[a-z0-9)?’\'"])\.\s+(?=[A-Z0-9])', rest)[0]
            return t.strip(' .') or None
    if i == 0 or i >= len(segs):
        return None
    title = segs[i]                                     # AMS style
    for nxt in segs[i + 1:]:
        if nxt[:1].islower() and not VENUE.match(nxt) and not re.search(r'\d', nxt):
            title += ', ' + nxt
        else:
            break
    return title.strip(' .') or None


def parse_bib(text):
    out = {}
    for m in re.finditer(r'@(\w+)\s*\{\s*([^,\s]+)\s*,(.*?)(?=\n@|\Z)', text, re.S):
        typ, key, body = m.group(1).lower(), m.group(2), m.group(3)
        if typ in ('string', 'comment', 'preamble'):
            continue
        f = {}
        for fm in re.finditer(r'(\w+)\s*=\s*(\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}|"[^"]*"|\w+)',
                              body):
            f[fm.group(1).lower()] = fm.group(2).strip('{}"')
        aid = f.get('eprint', '')
        if not re.match(r'^(\d{4}\.\d{4,5}|[a-z\-]+(\.[A-Z]{2})?/\d{7})', aid):
            mm = ARXIV_ID.search(body)
            aid = mm.group(1) if mm else ''
        out[key] = {'key': key, 'title': detex(f.get('title', '')), 'year': f.get('year', ''),
                    'arxiv': aid, 'doi': f.get('doi', ''), 'raw': detex(body)[:400]}
    return out


def parse_bibitems(text):
    out = {}
    for m in re.finditer(r'\\bibitem\s*(?:\[[^\]]*\])?\s*\{([^}]+)\}(.*?)(?=\\bibitem|\\end\{thebibliography\}|\Z)',
                         text, re.S):
        key, body = m.group(1).strip(), m.group(2)
        mm = ARXIV_ID.search(body)
        # title: an \emph{...} when it is not the venue, else the second newline-separated sentence
        parts = [p.strip() for p in re.split(r'\.\s*\n|\\newblock', body) if p.strip()]
        title = detex(parts[1]) if len(parts) > 1 else detex(body)[:200]
        if '\\newblock' not in body or re.match(r'(?i)(https?:|doi|\d|\()', title) \
                or len(title.split()) < 2:
            title = ref_title(detex(body)) or title
        yr = re.findall(r'\b(1[89]\d{2}|20\d{2})\b', body)
        out[key] = {'key': key, 'title': title, 'year': yr[-1] if yr else '',
                    'arxiv': mm.group(1) if mm else '', 'doi': (DOI.search(body) or [''])[0]
                    if DOI.search(body) else '', 'raw': detex(body)[:400]}
    return out


def latex_refs(rid, main, root):
    import prf_ir_latex as L
    full = L.resolve_inputs(main, root)
    counts = collections.Counter()
    for m in CITE.finditer(full):
        for k in m.group(1).split(','):
            counts[k.strip()] += 1
    refs = {}
    for p in sorted(root.rglob('*.bib')):
        refs.update(parse_bib(p.read_text(encoding='utf-8', errors='replace')))
    refs.update(parse_bibitems(full))
    for p in sorted(root.rglob('*.bbl')):
        for k, v in parse_bibitems(p.read_text(encoding='utf-8', errors='replace')).items():
            refs.setdefault(k, v)
    for k, v in refs.items():
        v['cites'] = counts.get(k, 0)
    return list(refs.values())


KEY_ALPHA = r'[A-Z][A-Za-z+\-]*\d{2}[a-z]?'


def pdf_reference_text(rid):
    """Reference list read from the PDF itself, from its References heading to the last page
    that still has entries at line starts (for PDFs whose references block was not marked)."""
    import pymupdf
    pdfs = sorted((RAW / rid).glob('*.pdf'))
    if not pdfs:
        return ''
    with pymupdf.open(pdfs[0]) as d:
        pages = [d[i].get_text() for i in range(len(d))]
    entry = re.compile(rf'(?m)^\s*\[(?:\d+|{KEY_ALPHA})\]')
    for i, t in enumerate(pages):
        m = re.search(r'(?im)^\s*(references|bibliography)\s*$', t)
        if m and entry.search(t[m.end():]):
            out = [t[m.end():]]
            for t2 in pages[i + 1:]:
                if not entry.search(t2):
                    break
                out.append(t2)
            return '\n'.join(out)
    return ''


def pdf_refs(rid, blocks):
    body = ' '.join(s['v'] for b in blocks if b['type'] in ('para', 'list_item', 'theorem_head')
                    for s in b['segments'] if s['k'] == 't')
    text = '\n'.join(s['v'] for b in blocks if b['type'] == 'references' for s in b['segments'])
    source = 'ir'
    if not text.strip():
        text, source = pdf_reference_text(rid), 'pdf'
    alpha = len(re.findall(rf'\[{KEY_ALPHA}\]\s', text)) > len(re.findall(r'\[\d+\]\s', text))
    counts = collections.Counter()
    if alpha:
        for m in re.finditer(r'\[([^\[\]]{2,120})\]', body):
            for part in re.split(r'\s*[,;]\s*', m.group(1)):
                if re.fullmatch(KEY_ALPHA, part.strip()):
                    counts[part.strip()] += 1
        marks = [(m.group(1), m.start(), m.end())
                 for m in re.finditer(rf'\[({KEY_ALPHA})\]\s', text)]
    else:
        for m in re.finditer(r'\[(\d+(?:\s*[,–\-]\s*\d+)*)(?:,\s*[^\]]{0,30})?\]', body):
            for part in re.split(r'\s*,\s*', m.group(1)):
                if re.match(r'^\d+\s*[–\-]\s*\d+$', part):
                    a, b = map(int, re.split(r'\s*[–\-]\s*', part))
                    if 0 < b - a < 30:
                        for n in range(a, b + 1):
                            counts[str(n)] += 1
                elif part.strip().isdigit():
                    counts[part.strip()] += 1
        # items are "[1] ... [2] ... [3] ...": walk the numbers in sequence
        marks, want = [], 1
        for m in re.finditer(r'\[(\d+)\]\s', text):
            if int(m.group(1)) == want:
                marks.append((str(want), m.start(), m.end()))
                want += 1
    refs, seen = [], set()
    for i, (key, a, b) in enumerate(marks):
        if key in seen:
            continue
        seen.add(key)
        body_ = re.sub(r'(\w)-\s+(\w)', r'\1\2', text[b:marks[i + 1][1]] if i + 1 < len(marks)
                       else text[b:])
        body_ = re.sub(r'\s+', ' ', body_).strip()
        mm = ARXIV_ID.search(body_) or ARXIV_BARE.search(body_)
        title = ref_title(body_)
        if title is None:
            sents = [s.strip() for s in re.split(r'(?<=[a-z0-9)])\.\s+', body_) if s.strip()]
            title = max(sents[1:3], key=len) if len(sents) > 1 else body_[:200]
        yr = re.findall(r'\b(1[89]\d{2}|20\d{2})\b', body_)
        refs.append({'key': key, 'title': title, 'year': yr[-1] if yr else '',
                     'arxiv': mm.group(1) if mm else '', 'doi': '', 'raw': body_[:400],
                     'cites': counts.get(key, 0), 'source': source})
    return refs


def collect_refs(ai_rows):
    import prf_build as B
    import prf_ir as ir
    REFS.mkdir(parents=True, exist_ok=True)
    for row in ai_rows:
        rid = row['report_id']
        path = REFS / f'{rid}.json'
        if path.exists():
            continue
        route = B.pick_route(row)
        if route == 'latex':
            main, root = B.source_paths(row, route)
            refs = latex_refs(rid, main, root)
        else:
            refs = pdf_refs(rid, ir.load(rid)['blocks'])
        path.write_text(json.dumps({'route': route, 'refs': refs}, ensure_ascii=False))
        n_ax = sum(bool(r['arxiv']) for r in refs)
        print(f'  refs {rid:10s} {route:5s} {len(refs):4d} entries, {n_ax:3d} with arXiv id, '
              f'{sum(r["cites"] > 0 for r in refs):4d} cited in body', flush=True)


# ---------------------------------------------------------------- strata

def predecessors(ai_rows, k):
    chosen = {}                                    # arxiv_id -> record
    log = []
    for row in ai_rows:
        rid = row['report_id']
        refs = json.loads((REFS / f'{rid}.json').read_text())['refs']
        refs = [r for r in refs if r['cites'] > 0 and (not r['year'] or r['year'] <= '2022')]
        refs.sort(key=lambda r: (-r['cites'], r['year'] or '9999'))
        direct = by_ids([r['arxiv'] for r in refs[:15] if r['arxiv']])
        got, tried = [], 0
        for r in refs[:15]:
            if len(got) >= k:
                break
            meta = direct.get(re.sub(r'v\d+$', '', r['arxiv'])) if r['arxiv'] else None
            how = 'arxiv id in entry'
            if meta is None and r['title'] and len(r['title']) > 15 and tried < 6:
                tried += 1
                meta = by_title(r['title'], r['raw'])
                how = 'title search'
            if meta is None or meta['published'] >= CUTOFF:
                continue
            got.append(meta['arxiv_id'])
            rec = chosen.setdefault(meta['arxiv_id'], {**meta, 'predecessor_of': [],
                                                       'cite_count': 0, 'how': how})
            rec['predecessor_of'].append(rid)
            rec['cite_count'] = max(rec['cite_count'], r['cites'])
        log.append((rid, len(refs), len(got)))
        print(f'  pred {rid:10s} cited refs {len(refs):3d} -> {len(got)} predecessors', flush=True)
    return chosen, log


def page_count(row):
    import pymupdf
    pdfs = sorted((RAW / row['report_id']).glob('*.pdf'))
    if not pdfs:
        return None
    with pymupdf.open(pdfs[0]) as d:
        return len(d)


def pages_of(comment):
    m = re.search(r'(\d+)\s*(?:pages|pp\b|page\b)', comment or '', re.I)
    return int(m.group(1)) if m else None


def matched(ai_rows, exclude):
    rng = random.Random(SEED)
    chosen, log = {}, []
    for row in ai_rows:
        rid = row['report_id']
        disc = DISCIPLINE_OVERRIDE.get(rid) or row['discipline'] or 'Theoretical computer science'
        cats = CATEGORIES.get(disc, ['math.GM'])
        pages = page_count(row)
        lo, hi = (int(pages * 0.75), int(pages * 1.25) + 1) if pages else (10, 60)
        pick = None
        for attempt in range(6):
            year = rng.randint(2010, 2022)
            month = rng.randint(1, 10 if year == 2022 else 12)
            cat = rng.choice(cats)
            q = (f'cat:{cat} AND submittedDate:[{year}{month:02d}010000 TO '
                 f'{year}{month:02d}282359]')
            hits = [h for h in entries(api({'search_query': q, 'max_results': 200,
                                             'sortBy': 'submittedDate'}))
                    if h['primary'] == cat and h['arxiv_id'] not in exclude
                    and h['arxiv_id'] not in chosen and h['published'] < CUTOFF
                    and (p := pages_of(h['comment'])) is not None and lo <= p <= hi
                    and not re.search(r'withdrawn|erratum|corrigendum|survey|lecture notes|thesis',
                                      h['comment'] + ' ' + h['title'], re.I)]
            if hits:
                pick = rng.choice(hits)
                pick = {**pick, 'matched_to': rid, 'stratum': f'{disc} / {cat}',
                        'pages': pages_of(pick['comment']), 'ai_pages': pages,
                        'window': f'{year}-{month:02d}'}
                break
        if pick is None and pages:
            rng2 = random.Random(f'{SEED}-{rid}-wide')
            lo, hi = int(pages * 0.60), int(pages * 1.40) + 1
            for attempt in range(6):
                year = rng2.randint(2010, 2022)
                month = rng2.randint(1, 10 if year == 2022 else 12)
                cat = rng2.choice(cats)
                q = (f'cat:{cat} AND submittedDate:[{year}{month:02d}010000 TO '
                     f'{year}{month:02d}282359]')
                hits = [h for h in entries(api({'search_query': q, 'max_results': 200,
                                                 'sortBy': 'submittedDate'}))
                        if h['primary'] == cat and h['arxiv_id'] not in exclude
                        and h['arxiv_id'] not in chosen and h['published'] < CUTOFF
                        and (p := pages_of(h['comment'])) is not None and lo <= p <= hi
                        and not re.search(r'withdrawn|erratum|corrigendum|survey|lecture notes|'
                                          r'thesis', h['comment'] + ' ' + h['title'], re.I)]
                if hits:
                    pick = rng2.choice(hits)
                    pick = {**pick, 'matched_to': rid, 'stratum': f'{disc} / {cat}',
                            'pages': pages_of(pick['comment']), 'ai_pages': pages,
                            'window': f'{year}-{month:02d}', 'tolerance': 40}
                    break
        if pick:
            pick.setdefault('tolerance', 25)
            chosen[pick['arxiv_id']] = pick
        log.append((rid, disc, pages, bool(pick)))
        print(f'  match {rid:10s} {disc[:28]:28s} {pages or "?":>4} pp -> '
              f'{pick["arxiv_id"] + " " + str(pick["pages"]) + " pp" if pick else "none"}',
              flush=True)
    return chosen, log


FIELDS = ['report_id', 'kind', 'genre', 'lab', 'title', 'authors', 'arxiv_id', 'published',
          'primary_category', 'categories', 'pages', 'discipline', 'predecessor_of',
          'cite_count', 'matched_to', 'ai_pages', 'stratum', 'selection', 'url_report',
          'formats_available', 'license', 'screen', 'approved', 'notes']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', type=int, default=3)
    ap.add_argument('--stage', default='all', choices=('refs', 'pred', 'match', 'all'))
    a = ap.parse_args()
    with open(PROVE / 'catalog.csv', newline='', encoding='utf-8') as f:
        ai = [r for r in csv.DictReader(f) if r['approved'] and r['genre'] == 'paper']
    print(f'{len(ai)} approved AI papers')
    collect_refs(ai)
    if a.stage == 'refs':
        return
    pred, plog = predecessors(ai, a.k)
    (META / 'human_pred.json').write_text(json.dumps(pred, indent=0))
    if a.stage == 'pred':
        return
    match, mlog = matched(ai, set(pred))
    (META / 'human_match.json').write_text(json.dumps(match, indent=0))

    rows = []
    for i, (aid, p) in enumerate(sorted(pred.items(), key=lambda kv: kv[1]['published']), 1):
        rows.append({'report_id': f'hum-pred-{i:04d}', 'kind': 'human_pred', 'genre': 'paper',
                     'lab': 'human', 'title': p['title'], 'authors': '; '.join(p['authors'][:8]),
                     'arxiv_id': aid, 'published': p['published'],
                     'primary_category': p['primary'], 'categories': '|'.join(p['categories']),
                     'pages': pages_of(p['comment']) or '', 'discipline': '',
                     'predecessor_of': '|'.join(p['predecessor_of']),
                     'cite_count': p['cite_count'], 'matched_to': '', 'ai_pages': '',
                     'stratum': '', 'selection': p['how'],
                     'url_report': f'https://arxiv.org/abs/{aid}', 'formats_available': 'tex|pdf',
                     'license': 'arXiv (per paper)', 'screen': 'ok', 'approved': '', 'notes': ''})
    for i, (aid, p) in enumerate(sorted(match.items(), key=lambda kv: kv[1]['matched_to']), 1):
        rows.append({'report_id': f'hum-match-{i:04d}', 'kind': 'human_matched',
                     'genre': 'paper', 'lab': 'human', 'title': p['title'],
                     'authors': '; '.join(p['authors'][:8]), 'arxiv_id': aid,
                     'published': p['published'], 'primary_category': p['primary'],
                     'categories': '|'.join(p['categories']), 'pages': p['pages'],
                     'discipline': p['stratum'].split(' / ')[0], 'predecessor_of': '',
                     'cite_count': '', 'matched_to': p['matched_to'], 'ai_pages': p['ai_pages'],
                     'stratum': p['stratum'],
                     'selection': f'seeded draw, window {p["window"]}, pages +-{p["tolerance"]}%',
                     'url_report': f'https://arxiv.org/abs/{aid}', 'formats_available': 'tex|pdf',
                     'license': 'arXiv (per paper)', 'screen': 'ok', 'approved': '', 'notes': ''})
    with open(OUT, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    summary(rows, plog, mlog)
    print(f'wrote {OUT.relative_to(ROOT)} ({len(rows)} rows)')


def summary(rows, plog, mlog):
    pr = [r for r in rows if r['kind'] == 'human_pred']
    mt = [r for r in rows if r['kind'] == 'human_matched']
    L = ['# Human-side catalog summary (PRF step 1b)', '',
         f'Built {time.strftime("%Y-%m-%d")} by `trials/prf_catalog_human.py`. Rows: '
         f'`prove/catalog_human.csv`. Cut-off: arXiv v1 before {CUTOFF}.', '',
         '| stratum | rows | AI papers covered | median published | median pages |',
         '|---|---|---|---|---|']
    med = lambda xs: sorted(xs)[len(xs) // 2] if xs else ''
    L.append(f'| cited predecessors | {len(pr)} | {sum(1 for _, _, g in plog if g)} / {len(plog)} | '
             f'{med([r["published"] for r in pr])} | {med([int(r["pages"]) for r in pr if r["pages"]])} |')
    L.append(f'| matched-field sample | {len(mt)} | {sum(1 for *_, ok in mlog if ok)} / {len(mlog)} | '
             f'{med([r["published"] for r in mt])} | {med([int(r["pages"]) for r in mt if r["pages"]])} |')
    shared = [r for r in pr if '|' in r['predecessor_of']]
    L += ['', f'Predecessors shared by several AI papers: {len(shared)}.', '',
          '## Predecessors by AI lab', '', '| lab | AI papers | with >= 1 predecessor | predecessor rows |',
          '|---|---|---|---|']
    for lab in ('oai', 'goo', 'ant'):
        lg = [x for x in plog if x[0].startswith(lab)]
        L.append(f'| {lab} | {len(lg)} | {sum(1 for x in lg if x[2])} | '
                 f'{sum(1 for r in pr if any(p.startswith(lab) for p in r["predecessor_of"].split("|")))} |')
    L += ['', '## Matched sample by stratum', '', '| stratum | n |', '|---|---|']
    for s, n in collections.Counter(r['stratum'] for r in mt).most_common():
        L.append(f'| {s} | {n} |')
    miss = [x for x in plog if not x[2]]
    L += ['', f'## AI papers with no resolvable pre-cut-off predecessor ({len(miss)})', '',
          ', '.join(x[0] for x in miss) or '—', '',
          '## Most-shared predecessors', '', '| arXiv | year | title | cited as predecessor by |',
          '|---|---|---|---|']
    for r in sorted(pr, key=lambda r: -len(r['predecessor_of'].split('|')))[:15]:
        L.append(f'| {r["arxiv_id"]} | {r["published"][:4]} | {r["title"][:70]} | '
                 f'{r["predecessor_of"].replace("|", ", ")} |')
    SUMMARY.write_text('\n'.join(L) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
