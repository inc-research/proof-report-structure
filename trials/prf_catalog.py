#!/usr/bin/env python3
"""PRF step 1 -- build prove/catalog.csv, the candidate list of AI-lab proof reports.

    python trials/prf_catalog.py            # uses cached metadata where present
    python trials/prf_catalog.py --refresh  # re-query GitHub / Hexagon

Seeds: prove/PROOF_POINTERS.md. Every repository is pinned to the commit SHA current at build
time, so the catalog names exact bytes, not a moving branch. Only METADATA is fetched here
(trees, READMEs, the OpenAI overview / formalization catalogue, Hexagon BibTeX); report bodies are
fetched by prf_fetch.py after the catalog is approved.

Strata (the user's choices, 2026-11-26):
  genre  paper     the explanatory manuscript (OpenAI preprints, Cogentic papers, Anthropic PDFs,
                   Hexagon papers)
         repo_doc  prose Markdown that explains a Lean project (Anthropic guides, READMEs)
  OpenAI scope: all 761 manuscripts are catalogued; `formalized` marks the 186 with a Lean main
  result (lean/formalization.yaml) and `stage1` selects them for the first processing run.

Human-side rows (cited predecessors, matched-field arXiv sample) are added by a later stage that
needs the fetched sources' bibliographies.

Downloaded text is parsed as data only. READ-ONLY with respect to takeX/.
"""

import argparse
import csv
import json
import pathlib
import re
import subprocess
import sys
import time
import urllib.request

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROVE = ROOT / 'prove'
META = PROVE / 'catalog_meta'          # cached metadata responses (untrusted data)
OUT = PROVE / 'catalog.csv'
SUMMARY = PROVE / 'CATALOG_SUMMARY.md'

REPOS = {
    'openai/math': 'main',
    'google-research/google-research': 'master',
    'anthropics/formal-math': 'main',
    'anthropics/fermats-last-theorem': 'main',
    'lsernau/grh-lean': 'main',
}
COGENTIC = 'cogentic_research_papers'
HEXAGON = ('2611.00174v1', '2611.00175v1')

# Anthropic prose Markdown candidates. Index / file-listing / reference files are excluded by name
# (INDEX, FILES, CONTENTS, MACHINE, PROGRAMS, REFERENCES); the prose screen below is a second check.
ANTHROPIC_MD = {
    'anthropics/formal-math': ['README.md', '3sum-apsp/README.md', '3sum-apsp/docs/REMARKS.md',
                               '3sum-apsp/docs/VERIFYING.md', 'eth/README.md',
                               'eth/proof/README.md', 'vp-vnp/README.md', 'zeta23/README.md',
                               'zeta23/AUDIT.md'],
    'anthropics/fermats-last-theorem': ['README.md', 'PROOF-PATH.md', 'ATTRIBUTION.md'],
    'lsernau/grh-lean': ['README.md', 'grh/README.md', 'grh/GUIDE.md', 'grh/ATTRIBUTION.md',
                         'grh-compact/README.md', 'grh-compact/GUIDE.md',
                         'grh-compact/ATTRIBUTION.md'],
}
ANTHROPIC_PDF = {
    'anthropics/formal-math': [('eth/paper.pdf', 'eth/README.md'),
                               ('vp-vnp/paper.pdf', 'vp-vnp/README.md')],
}
# What each Anthropic Lean project formalises (from the repos' own READMEs).
ANTHROPIC_MATH_ORIGIN = {
    'zeta23': 'human paper: Alpöge–Furman, arXiv:2608.13637',
    '3sum-apsp': 'human paper: Alman–Vassilevska Williams, arXiv:2610.06783',
    'eth': 'Claude (paper in folder)',
    'vp-vnp': 'see vp-vnp/README.md',
    'fermats-last-theorem': 'human proof: Frey, Serre, Ribet, Wiles, Taylor–Wiles',
    'grh-lean': "Levent Alpöge's proof, with Claude (https://alpo.ge/remark.pdf)",
}

# Named exceptions, approved by the user on 2026-11-26 (keyed by repo path, which is stable).
APPROVED = '2026-11-26'
OVERRIDES = {
    'preprints/VP-and-VNP-are-different-November-23-2026': {
        'stage1': 1,
        'notes': 'superseded 2026-11-24 (subsumed by family 379) but kept by user decision: same '
                 'problem as Anthropic ant-002 (VP != VNP), the cleanest cross-lab same-problem pair'},
    'preprints/Taming-implies-compatibility-on-four-manifolds-October-6-2026': {
        'stage1': 1, 'formalized': 1,
        'notes': 'current edition; lean/formalization.yaml links the superseded 2026-09-23 edition. '
                 'The explanatory text analysed is the current one (user decision)'},
}

FIELDS = ['report_id', 'kind', 'genre', 'lab', 'title', 'family', 'family_role', 'discipline',
          'date', 'formalized', 'withdrawn', 'superseded', 'stage1', 'formats_available', 'main_source',
          'pdf_path', 'repo', 'repo_sha', 'path', 'url_report', 'url_lean', 'math_origin',
          'human_involvement', 'license', 'n_tex_files', 'md_words', 'md_prose_share',
          'screen', 'approved', 'notes']


# ---------------------------------------------------------------- fetching (metadata only)

def gh(path):
    out = subprocess.run(['gh', 'api', path], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def http(url, retries=3):
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'prf-catalog/0.1'})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception:
            if k == retries - 1:
                raise
            time.sleep(2 * (k + 1))


def cached(name, fn, refresh):
    p = META / name
    if p.exists() and not refresh:
        return p.read_bytes()
    data = fn()
    if isinstance(data, (dict, list)):
        data = json.dumps(data).encode()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return data


def raw(repo, sha, path, refresh):
    key = f'raw/{repo.replace("/", "__")}/{path}'
    return cached(key, lambda: http(f'https://raw.githubusercontent.com/{repo}/{sha}/{path}'),
                  refresh).decode('utf-8', errors='replace')


def tree(repo, sha, sub=None, refresh=False):
    """Recursive tree of the repo (or of one top-level subdirectory, for very large repos)."""
    name = f'tree/{repo.replace("/", "__")}{"__" + sub if sub else ""}.json'

    def fn():
        if sub is None:
            t = gh(f'repos/{repo}/git/trees/{sha}?recursive=1')
        else:
            top = gh(f'repos/{repo}/git/trees/{sha}')
            s = next(x['sha'] for x in top['tree'] if x['path'] == sub)
            t = gh(f'repos/{repo}/git/trees/{s}?recursive=1')
        return t
    t = json.loads(cached(name, fn, refresh))
    if t.get('truncated'):
        print(f'  note: tree of {repo}{"/" + sub if sub else ""} is truncated by the API')
    return [x for x in t['tree'] if x['type'] == 'blob']


# ---------------------------------------------------------------- prose screen for Markdown

def md_screen(text):
    """(words, prose_share): share of words, outside code fences / tables, on prose lines.

    A prose line has >= 8 words and ends in terminal punctuation (or is followed by more prose in
    the same paragraph). Headings, list stubs, tables and file listings fall outside it."""
    words_all = prose = 0
    in_code = False
    for line in text.split('\n'):
        s = line.strip()
        if s.startswith('```') or s.startswith('~~~'):
            in_code = not in_code
            continue
        if in_code or not s:
            continue
        n = len(s.split())
        words_all += n
        if s.startswith(('|', '#')) or re.match(r'^[-*+]\s+\S+$', s):
            continue
        body = re.sub(r'^([-*+]|\d+\.)\s+', '', s)
        if len(body.split()) >= 8:
            prose += n
    return words_all, (prose / words_all if words_all else 0.0)


def sentence_with(text, pattern, maxlen=400):
    """The first sentence of text matching pattern, whitespace-collapsed (for provenance quotes)."""
    text = re.sub(r'(```|~~~).*?\1', ' ', text, flags=re.S)      # never quote code blocks
    text = re.sub(r'`[^`]*`', ' ', text)
    flat = re.sub(r'\s+', ' ', text)
    for s in re.split(r'(?<=[.!?])\s+', flat):
        if re.search(pattern, s, re.I):
            return s[:maxlen]
    return ''


# ---------------------------------------------------------------- OpenAI

def openai_rows(sha, refresh):
    repo = 'openai/math'
    blobs = tree(repo, sha, 'preprints', refresh)
    by_dir = {}
    for b in blobs:
        d, _, rest = b['path'].partition('/')
        by_dir.setdefault(d, []).append(rest)

    overview = raw(repo, sha, 'overview.tex', refresh)
    fam_of, role_of, disc_of = {}, {}, {}
    discipline = ''
    for line in overview.split('\n'):
        m = re.match(r'\\cataloguesection\{([^}]*)\}', line)
        if m:
            discipline = m.group(1)
            continue
        m = re.match(r'\\resultentry\{(\d+)\}', line)
        if m:
            dirs = re.findall(r'preprints/([^/}]+)/', line)
            for k, d in enumerate(dict.fromkeys(dirs)):
                fam_of.setdefault(d, m.group(1))
                role_of.setdefault(d, 'principal' if k == 0 else 'companion')
                disc_of.setdefault(d, discipline)

    form = yaml.safe_load(raw(repo, sha, 'lean/formalization.yaml', refresh))
    formalized = {re.search(r'preprints/([^/]+)/', s['id']).group(1)
                  for s in form.get('sources', []) if 'preprints/' in s.get('id', '')}

    top = raw(repo, sha, 'README.md', refresh)
    general = ('README: "produced by an unnamed internal OpenAI model"; "the writeup for the '
               'Re(s) > 11/12 zero-free region for the Riemann zeta function was human edited for '
               'readability"')

    rows = []
    for i, (d, files) in enumerate(sorted(by_dir.items())):
        readme = raw(repo, sha, f'preprints/{d}/README.md', refresh) if 'README.md' in files else ''
        if (i + 1) % 100 == 0:
            print(f'  openai READMEs {i + 1}/{len(by_dir)}')
        tex = [f for f in files if f.endswith('.tex')]
        pdfs = [f for f in files if f.endswith('.pdf') and '/' not in f]
        main = next((f for f in ('build/main.tex', 'build/paper.tex', 'build/source/main.tex',
                                 'build/source/paper.tex') if f in files), '')
        if not main and tex:
            main = min(tex, key=lambda f: (f.count('/'), len(f)))
        mt = re.match(r'#\s*\[(.+?)\]\(', readme)
        title = mt.group(1) if mt else d.rsplit('-', 3)[0].replace('-', ' ')
        md = re.search(r'([A-Z][a-z]+-\d{1,2}-\d{4})$', d)
        date = time.strftime('%Y-%m-%d', time.strptime(md.group(1), '%B-%d-%Y')) if md else ''
        withdrawn = bool(re.search(r'withdrawn|retract', readme, re.I))
        human = sentence_with(readme, r'\bhuman\b')
        rows.append({
            'report_id': f'oai-{len(rows) + 1:04d}', 'kind': 'ai', 'genre': 'paper',
            'lab': 'openai', 'title': title, 'family': fam_of.get(d, ''),
            'family_role': role_of.get(d, ''), 'discipline': disc_of.get(d, ''), 'date': date,
            'formalized': int(d in formalized), 'withdrawn': int(withdrawn),
            'superseded': int(d not in fam_of),
            'stage1': int(d in formalized and not withdrawn and d in fam_of),
            'formats_available': '|'.join(x for x, ok in (('tex', bool(tex)), ('pdf', bool(pdfs)),
                                                           ('md', bool(readme))) if ok),
            'main_source': main, 'pdf_path': pdfs[0] if pdfs else '', 'repo': repo,
            'repo_sha': sha, 'path': f'preprints/{d}',
            'url_report': f'https://github.com/{repo}/tree/{sha}/preprints/{d}',
            'url_lean': f'https://github.com/{repo}/tree/{sha}/lean' if d in formalized else '',
            'math_origin': 'OpenAI internal model',
            'human_involvement': human or general, 'license': 'Apache-2.0',
            'n_tex_files': len(tex), 'md_words': '', 'md_prose_share': '',
            'screen': 'ok' if tex else 'no-tex', 'approved': '', 'notes': '',
        })
    unmatched = sum(r['superseded'] for r in rows)
    rows.append(md_row(repo, sha, 'README.md', top, 'openai', 'OpenAI internal model',
                       general, 'Apache-2.0'))
    return rows, unmatched


# ---------------------------------------------------------------- Google Cogentic

def google_rows(sha, refresh):
    repo = 'google-research/google-research'
    blobs = tree(repo, sha, COGENTIC, refresh)
    top = raw(repo, sha, f'{COGENTIC}/README.md', refresh)
    date_of, current = {}, ''
    for line in top.split('\n'):
        m = re.match(r'###\s+(\w+ \d{1,2}, \d{4})', line)
        if m:
            current = time.strftime('%Y-%m-%d', time.strptime(m.group(1), '%B %d, %Y'))
        m = re.search(r'\]\(([a-z0-9_]+)/\)', line)
        if m and current:
            date_of[m.group(1)] = current
    dirs = sorted({b['path'].split('/')[0] for b in blobs if '/' in b['path']})
    rows = []
    for d in dirs:
        files = [b['path'].split('/', 1)[1] for b in blobs if b['path'].startswith(d + '/')]
        readme = raw(repo, sha, f'{COGENTIC}/{d}/README.md', refresh)
        mt = re.match(r'#\s*(.+)', readme)
        title = mt.group(1).strip() if mt else d
        human = sentence_with(readme, r'\bhuman\b')
        pdf = next((f for f in files if f.endswith('.pdf')), '')
        base = {'lab': 'google', 'family': d, 'discipline': '', 'date': date_of.get(d, ''),
                'repo': repo, 'repo_sha': sha, 'math_origin': 'Cogentic (Gemini 4 base model)',
                'human_involvement': human, 'license': 'CC-BY-4.0 (paper)'}
        lean_note = sentence_with(readme, r'\bLean\b')
        rows.append({**base, 'report_id': f'goo-{len(rows) // 2 + 1:03d}', 'kind': 'ai',
                     'genre': 'paper', 'title': title, 'family_role': 'principal',
                     'formalized': int(bool(re.search(r'formali[sz]ation', readme, re.I))),
                     'withdrawn': 0, 'superseded': 0, 'stage1': 1, 'formats_available': 'pdf|md',
                     'main_source': '', 'pdf_path': pdf, 'path': f'{COGENTIC}/{d}',
                     'url_report': f'https://github.com/{repo}/tree/{sha}/{COGENTIC}/{d}',
                     'url_lean': '', 'n_tex_files': 0, 'md_words': '', 'md_prose_share': '',
                     'screen': 'pdf-only', 'approved': '',
                     'notes': f'Lean: {lean_note}' if lean_note else ''})
        r = md_row(repo, sha, f'{COGENTIC}/{d}/README.md', readme, 'google',
                   base['math_origin'], human, 'CC-BY-4.0 (paper) / Apache-2.0')
        r.update(family=d, date=base['date'])
        rows.append(r)
    rows.append(md_row(repo, sha, f'{COGENTIC}/README.md', top, 'google',
                       'Cogentic (Gemini 4 base model)', '', 'Apache-2.0'))
    return rows


# ---------------------------------------------------------------- Anthropic

def md_row(repo, sha, path, text, lab, origin, human, lic):
    words, share = md_screen(text)
    mt = re.search(r'^#\s+(.+)$', text, re.M)
    screen = 'ok' if share >= 0.5 and words >= 300 else ('short' if words < 300 else 'low-prose')
    return {'report_id': '', 'kind': 'ai', 'genre': 'repo_doc', 'lab': lab,
            'title': mt.group(1).strip() if mt else path, 'family': path.split('/')[0],
            'family_role': '', 'discipline': '', 'date': '', 'formalized': '', 'withdrawn': 0, 'superseded': 0,
            'stage1': int(screen == 'ok'), 'formats_available': 'md', 'main_source': path,
            'pdf_path': '', 'repo': repo, 'repo_sha': sha, 'path': path,
            'url_report': f'https://github.com/{repo}/blob/{sha}/{path}',
            'url_lean': f'https://github.com/{repo}/tree/{sha}', 'math_origin': origin,
            'human_involvement': human, 'license': lic, 'n_tex_files': 0, 'md_words': words,
            'md_prose_share': f'{share:.2f}', 'screen': screen, 'approved': '', 'notes': ''}


def anthropic_rows(shas, refresh):
    rows = []
    for repo, paths in ANTHROPIC_MD.items():
        sha = shas[repo]
        for p in paths:
            text = raw(repo, sha, p, refresh)
            proj = repo.split('/')[1] if repo != 'anthropics/formal-math' or '/' not in p \
                else p.split('/')[0]
            origin = ANTHROPIC_MATH_ORIGIN.get(proj, '')
            human = sentence_with(text, r'written by Claude|written by AI|\bhuman\b|colleagues')
            r = md_row(repo, sha, p, text, 'anthropic', origin, human, 'Apache-2.0')
            r['family'] = proj
            rows.append(r)
    for repo, items in ANTHROPIC_PDF.items():
        sha = shas[repo]
        for pdf, readme_path in items:
            proj = pdf.split('/')[0]
            readme = raw(repo, sha, readme_path, refresh)
            mt = re.search(r'^#\s+(.+)$', readme, re.M)
            rows.append({'report_id': '', 'kind': 'ai', 'genre': 'paper', 'lab': 'anthropic',
                         'title': mt.group(1).strip() if mt else proj, 'family': proj,
                         'family_role': 'principal', 'discipline': 'Theoretical computer science',
                         'date': '', 'formalized': 1, 'withdrawn': 0, 'superseded': 0, 'stage1': 1,
                         'formats_available': 'pdf', 'main_source': '', 'pdf_path': pdf,
                         'repo': repo, 'repo_sha': sha, 'path': proj,
                         'url_report': f'https://github.com/{repo}/blob/{sha}/{pdf}',
                         'url_lean': f'https://github.com/{repo}/tree/{sha}/{proj}',
                         'math_origin': ANTHROPIC_MATH_ORIGIN.get(proj, ''),
                         'human_involvement': sentence_with(readme, r'Claude|\bhuman\b'),
                         'license': 'Apache-2.0', 'n_tex_files': 0, 'md_words': '',
                         'md_prose_share': '', 'screen': 'pdf-only', 'approved': '',
                         'notes': ''})
    for hid in HEXAGON:
        bib = cached(f'hexagon/{hid}.bib',
                     lambda: http(f'https://hexagonmath.org/api/bibtex/{hid}'), refresh).decode(
            'utf-8', errors='replace')
        mt = re.search(r'title\s*=\s*[{"]+(.+?)[}"]+\s*,', bib, re.I | re.S)
        my = re.search(r'year\s*=\s*[{"]?(\d{4})', bib)
        rows.append({'report_id': '', 'kind': 'ai', 'genre': 'paper', 'lab': 'anthropic',
                     'title': re.sub(r'\s+', ' ', mt.group(1)) if mt else hid, 'family': hid,
                     'family_role': 'principal', 'discipline': 'Mathematical physics',
                     'date': '2026-11-07', 'formalized': 0, 'withdrawn': 0, 'superseded': 0, 'stage1': 1,
                     'formats_available': 'tex|pdf', 'main_source': f'src/{hid}',
                     'pdf_path': f'pdf/{hid}', 'repo': 'hexagonmath.org', 'repo_sha': hid,
                     'path': hid, 'url_report': f'https://hexagonmath.org/{hid}', 'url_lean': '',
                     'math_origin': 'internal Claude research model',
                     'human_involvement': 'Hexagon badges: "Primarily AI-generated text"; '
                                          '"Human understanding: some parts"; a physicist '
                                          'prompted and checked results',
                     'license': 'CC-BY-4.0', 'n_tex_files': '', 'md_words': '',
                     'md_prose_share': '', 'screen': 'ok', 'approved': '',
                     'notes': 'no Lean formalization'
                              + ('' if my else '; bibtex year not parsed')})
    return rows


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--refresh', action='store_true')
    a = ap.parse_args()
    META.mkdir(parents=True, exist_ok=True)

    pins_path = META / 'pins.json'
    if pins_path.exists() and not a.refresh:
        shas = json.loads(pins_path.read_text())
    else:
        shas = {r: gh(f'repos/{r}/commits/{b}')['sha'] for r, b in REPOS.items()}
        pins_path.write_text(json.dumps(shas, indent=1))
    for r, s in shas.items():
        print(f'pin {r:36s} {s[:12]}')

    oai, unmatched = openai_rows(shas['openai/math'], a.refresh)
    goo = google_rows(shas['google-research/google-research'], a.refresh)
    ant = anthropic_rows(shas, a.refresh)
    rows = oai + goo + ant

    prefix = {('openai', 'repo_doc'): 'oai-doc', ('google', 'paper'): 'goo',
              ('google', 'repo_doc'): 'goo-doc', ('anthropic', 'paper'): 'ant',
              ('anthropic', 'repo_doc'): 'ant-doc'}
    count = {}
    for r in rows:
        key = (r['lab'], r['genre'])
        if key in prefix:
            count[key] = count.get(key, 0) + 1
            r['report_id'] = f'{prefix[key]}-{count[key]:03d}'
    for r in rows:                                  # user decisions of 2026-11-26
        o = OVERRIDES.get(r['path'])
        if o:
            r.update(o)
        r['approved'] = APPROVED if str(r['stage1']) == '1' else ''
    ids = [r['report_id'] for r in rows]
    if len(ids) != len(set(ids)):
        raise AssertionError('duplicate report_id')

    with open(OUT, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    write_summary(rows, shas, unmatched)
    print(f'wrote {OUT.relative_to(ROOT)} ({len(rows)} rows) and {SUMMARY.relative_to(ROOT)}')


def write_summary(rows, shas, unmatched):
    import collections
    L = ['# Catalog summary (PRF step 1)', '',
         f'Built {time.strftime("%Y-%m-%d")} by `trials/prf_catalog.py`. Full rows: `prove/catalog.csv`.',
         '', '## Pins', '', '| source | commit |', '|---|---|']
    L += [f'| `{r}` | `{s[:12]}` |' for r, s in shas.items()]
    L += ['| hexagonmath.org | versioned ids ' + ', '.join(HEXAGON) + ' |', '',
          '## Counts', '', '| lab | genre | rows | stage1 | formalized | withdrawn | screen != ok |',
          '|---|---|---|---|---|---|---|']
    g = collections.defaultdict(list)
    for r in rows:
        g[(r['lab'], r['genre'])].append(r)
    for (lab, genre), rs in sorted(g.items()):
        L.append(f'| {lab} | {genre} | {len(rs)} | {sum(int(r["stage1"] or 0) for r in rs)} | '
                 f'{sum(int(r["formalized"] or 0) for r in rs)} | '
                 f'{sum(int(r["withdrawn"] or 0) for r in rs)} | '
                 f'{sum(r["screen"] != "ok" for r in rs)} |')
    oai1 = [r for r in rows if r['lab'] == 'openai' and r['genre'] == 'paper' and r['stage1']]
    L += ['', f'OpenAI folders not in the current overview.tex (earlier editions kept for the record, or withdrawn): {unmatched}. Flagged `superseded`, never stage1.', '',
          '## OpenAI stage-1 (formalized, not withdrawn) by discipline', '',
          '| discipline | n | principal |', '|---|---|---|']
    for d, n in collections.Counter(r['discipline'] for r in oai1).most_common():
        p = sum(r['family_role'] == 'principal' for r in oai1 if r['discipline'] == d)
        L.append(f'| {d or "(none)"} | {n} | {p} |')
    L += ['', '## Google and Anthropic rows', '',
          '| id | genre | title | words (md) | prose share | screen | stage1 |', '|---|---|---|---|---|---|---|']
    for r in rows:
        if r['lab'] != 'openai':
            L.append(f'| {r["report_id"]} | {r["genre"]} | {r["title"][:70]} | {r["md_words"]} | '
                     f'{r["md_prose_share"]} | {r["screen"]} | {r["stage1"]} |')
    L += ['', '## Human involvement statements found', '']
    seen = set()
    for r in rows:
        h = r['human_involvement']
        if h and h not in seen and r['lab'] != 'openai':
            seen.add(h)
            L.append(f'- **{r["report_id"]}**: {h}')
    oh = [r for r in rows if r['lab'] == 'openai' and r['genre'] == 'paper'
          and r['human_involvement'] and not r['human_involvement'].startswith('README:')]
    L.append(f'- **OpenAI manuscripts whose own README mentions "human"**: {len(oh)}'
             + ('' if not oh else ' — ' + '; '.join(f'{r["report_id"]} ({r["title"][:50]})'
                                                     for r in oh[:10])))
    SUMMARY.write_text('\n'.join(L) + '\n', encoding='utf-8')


if __name__ == '__main__':
    sys.exit(main())
