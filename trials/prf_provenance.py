"""PRF -- the provenance layer (pre-statement section 3.4): per report and route, descriptive.

What this builds: for each report, how many works it lists, how often it cites, how much of what
  it cites is from before 2022, whether it has a bibliography at all, and the human involvement it
  states.
Why: how a report places itself in the literature is part of how it communicates a result
  (section 3.4). These readings are described, never tested.

Sources, in order (the first that yields entries is used; `ref_source` records which):
  ir      the IR references block: \\bibitem / \\harvarditem entries (LaTeX), or bracketed
          keys "[12]" / "[AGHP92]" and "12. Name" numbering (PDF);
  bbl     a .bbl file in the raw source (\\bibitem / \\entry); the one named after the main .tex
          if present, else the largest;
  bib     .bib entries whose keys the .tex sources cite (\\cite-family commands);
  none    nothing found: no_bibliography = 1.
  A references block or file whose entries cannot be counted (author-year PDF lists) gives
  ref_source = 'unparsed' and NaN counts, not 0.
Years: the last 4-digit year 1900-2029 in each entry (bib: the year field); pre2022_ref_share
  is over entries with a year. Citations: bracket groups in the ph text ("[1]", "[1, 3]",
  "[AGHP92]"), per 1,000 ph words.
READ-ONLY with respect to the corpus.
"""

import json
import re

import numpy as np
import pandas as pd

import prf_common as c
import prf_ir as ir

YEAR = re.compile(r'\b(19\d{2}|20[0-2]\d)\b')
KEY = r'(?:\d{1,3}|[A-Z][A-Za-z+\-]{0,10}\d{0,4}[a-z]?)'
CITE_GROUP = re.compile(r'\[' + KEY + r'(?:\s*[,;–-]\s*' + KEY + r')*(?:,\s*[^\]]{1,30})?\]')
PDF_ENTRY = re.compile(r'(?:^|\s)\[' + KEY + r'\]\s')
NUM_ENTRY = re.compile(r'(?:^|\s)(\d{1,3})\.\s+(?=[A-Z])')
TEX_ITEM = re.compile(r'\\(?:bibitem|harvarditem|entry)\b')
CITE_CMD = re.compile(r'\\(?:[a-zA-Z]*cite[a-zA-Z]*\*?)(?:\[[^\]]*\])*\{([^}]*)\}')
BIB_ENTRY = re.compile(r'@\s*(\w+)\s*\{\s*([^,\s]+)\s*,', re.I)


def entries_tex(txt):
    parts = TEX_ITEM.split(txt)[1:]
    return parts


def entries_pdf(txt):
    keys = list(PDF_ENTRY.finditer(txt))
    if len(keys) >= 3:
        return [txt[keys[i].start(): keys[i + 1].start() if i + 1 < len(keys) else len(txt)]
                for i in range(len(keys))]
    nums = [m for m in NUM_ENTRY.finditer(txt)]
    seq, want = [], 1
    for m in nums:                          # keep a 1, 2, 3, ... run only
        if int(m.group(1)) == want:
            seq.append(m)
            want += 1
    if len(seq) >= 3:
        return [txt[seq[i].start(): seq[i + 1].start() if i + 1 < len(seq) else len(txt)]
                for i in range(len(seq))]
    return []


def last_year(e):
    ys = YEAR.findall(e)
    return int(ys[-1]) if ys else None


def raw_files(report_id, suffix):
    root = c.CORPUS / 'raw' / report_id
    return [p for p in root.rglob(f'*{suffix}') if p.is_file()] if root.exists() else []


def from_bbl(report_id, main_name):
    bbl = raw_files(report_id, '.bbl')
    if not bbl:
        return None
    named = [p for p in bbl if main_name and p.stem == main_name]
    p = named[0] if named else max(bbl, key=lambda q: q.stat().st_size)
    ents = entries_tex(p.read_text(encoding='utf-8', errors='ignore'))
    return [last_year(e) for e in ents] if ents else None


def from_bib(report_id):
    bibs = raw_files(report_id, '.bib')
    if not bibs:
        return None
    cited = set()
    for t in raw_files(report_id, '.tex'):
        for m in CITE_CMD.finditer(t.read_text(encoding='utf-8', errors='ignore')):
            cited.update(k.strip() for k in m.group(1).split(',') if k.strip())
    if not cited:
        return None
    years = {}
    for b in bibs:
        s = b.read_text(encoding='utf-8', errors='ignore')
        heads = list(BIB_ENTRY.finditer(s))
        for i, h in enumerate(heads):
            if h.group(1).lower() in ('string', 'comment', 'preamble'):
                continue
            body = s[h.end(): heads[i + 1].start() if i + 1 < len(heads) else len(s)]
            y = re.search(r'\byear\s*=\s*[{"]?\s*(\d{4})', body, re.I)
            years.setdefault(h.group(2), int(y.group(1)) if y else last_year(body))
    found = [years[k] for k in cited if k in years]
    return found or None


def references(report_id, suffix):
    d = ir.load(report_id, suffix)
    txt = ' '.join(s['v'] for b in d['blocks'] if b['type'] == 'references'
                   for s in b['segments'] if s['k'] == 't')
    fmt = d['meta'].get('source_format', '')
    if txt.strip():
        ents = entries_tex(txt) if TEX_ITEM.search(txt) else entries_pdf(txt)
        if ents:
            return 'ir', [last_year(e) for e in ents]
        if fmt != 'latex':
            return 'unparsed', None
    if fmt == 'latex':
        main = str(d['meta'].get('main', ''))
        main_name = main.rsplit('/', 1)[-1].rsplit('.', 1)[0] if main else ''
        y = from_bbl(report_id, main_name)
        if y:
            return 'bbl', y
        y = from_bib(report_id)
        if y:
            return 'bib', y
        if txt.strip():
            return 'unparsed', None
    return 'none', []


# Section 3.4 coding, read from each source's own statement (catalog.csv human_involvement;
# CATALOG_SUMMARY.md). The OpenAI README statement is repository-wide: it names one writeup
# (oai-0612) as human edited and says nothing about the others, so they are 'unstated'.
INVOLVEMENT = {'goo-001': 'none', 'goo-003': 'none', 'goo-004': 'none', 'goo-005': 'none',
               'goo-007': 'none', 'goo-008': 'none',          # "no human interaction other than..."
               'ant-003': 'check', 'ant-004': 'check',        # "a physicist prompted and checked"
               'oai-0612': 'edit'}                            # "human edited for readability"


def involvement(report_id, kind):
    if kind != 'ai':
        return 'human_author'
    return INVOLVEMENT.get(report_id, 'unstated')


def provenance(row):
    """One report-route: row has report_id, route, doc_id (any variant)."""
    suffix = f'.{row.route}' if '@' in row.doc_id else ''
    base = row.doc_id.rsplit('-', 1)[0]
    ph = c.CORPUS / 'docs' / f'{base}-ph.txt'
    text = ph.read_text(encoding='utf-8')
    words = len(text.split())
    src, years = references(row.report_id, suffix)
    n_cites = len(CITE_GROUP.findall(text))
    if years is None:
        n_refs, share = np.nan, np.nan
    else:
        n_refs = len(years)
        yy = [y for y in years if y]
        share = float(np.mean([y < 2022 for y in yy])) if yy else np.nan
    m = c.manifest()
    kind = m[m.doc_id == f'{base}-ph'].kind.iloc[0]
    return {'report_id': row.report_id, 'route': row.route, 'ref_source': src,
            'n_refs': n_refs, 'refs_per_1k_words': 1000 * n_refs / max(1, words),
            'n_cites': n_cites, 'cites_per_1k_words': 1000 * n_cites / max(1, words),
            'pre2022_ref_share': share, 'no_bibliography': int(src == 'none'),
            'human_involvement_coded': involvement(row.report_id, kind), 'ph_words': words}


def table(rows):
    return pd.DataFrame([provenance(r) for r in rows.itertuples()])
