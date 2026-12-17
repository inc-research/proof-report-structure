#!/usr/bin/env python3
"""PRF step 2 -- fetch the bodies of every APPROVED catalog row into prove/corpus_proofs/raw/.

    python trials/prf_fetch.py              # resumable; skips files already complete
    python trials/prf_fetch.py --no-arxiv   # skip the arXiv look-up for PDF-only papers
    python trials/prf_fetch.py --catalog human [--ids hum-pred-0001 ...]
        approved rows of prove/catalog_human.csv: arXiv e-print (LaTeX-family members kept in
        raw/<id>/arxiv_src/, the archive itself deleted; bytes + sha256 in FETCH_LOG) and the
        arXiv PDF (raw/<id>/paper.pdf). One thread, >= 3.5 s between arXiv requests, long
        backoff on 429/503; each result is appended to FETCH_LOG.csv as it completes.

What is fetched (all at the commit pinned in prove/catalog.csv):
  openai paper    every LaTeX-family file of the manuscript folder (.tex .bib .bbl .sty .cls .bst)
                  plus its top-level PDF and README.md. Figures, binaries and verification
                  artefacts are not fetched (storage budget; they carry no prose).
  google paper    PDF + README.md
  anthropic paper PDF (formal-math) or the Hexagon source zip + PDF
  repo_doc        the Markdown file itself
  arXiv           for each PDF-only paper, the arXiv API is searched by title; a match with
                  title similarity >= 0.92 has its e-print source fetched as well, so it can
                  replace PDF extraction (the PDF is kept for the cross-check).

Layout: raw/<report_id>/<relative path>. Archives are unpacked by a member-checked extractor that
keeps only LaTeX-family text files, refuses absolute paths, '..', links and oversized members, and
caps the total unpacked size. Downloads are data: nothing in raw/ is executed or imported.

Every file is logged to prove/corpus_proofs/FETCH_LOG.csv (url, bytes, sha256, UTC time), and
prove/corpus_proofs/RAW_SHA256SUMS covers raw/ (committed; raw/ itself is gitignored).
READ-ONLY with respect to takeX/.
"""

import argparse
import concurrent.futures as cf
import csv
import difflib
import hashlib
import io
import json
import pathlib
import re
import shutil
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROVE = ROOT / 'prove'
CORPUS = PROVE / 'corpus_proofs'
RAW = CORPUS / 'raw'
META = PROVE / 'catalog_meta'
LOG = CORPUS / 'FETCH_LOG.csv'
SUMS = CORPUS / 'RAW_SHA256SUMS'

TEX_EXT = ('.tex', '.bib', '.bbl', '.sty', '.cls', '.bst')
MIN_FREE_BYTES = 2 * 1024 ** 3
MAX_MEMBER = 20 * 1024 ** 2
MAX_UNPACKED = 80 * 1024 ** 2
ARXIV_SIM = 0.92
ARXIV_PAUSE = 3.5           # arXiv API etiquette: at most one request every 3 s
UA = {'User-Agent': 'prf-fetch/0.1 (research corpus builder)'}
LOG_FIELDS = ['report_id', 'relpath', 'url', 'bytes', 'sha256', 'retrieved_utc', 'status']


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def http(url, retries=4, timeout=120):
    for k in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA),
                                        timeout=timeout) as r:
                return r.read()
        except Exception:
            if k == retries - 1:
                raise
            time.sleep(3 * (k + 1))


def safe_rel(rel):
    p = pathlib.PurePosixPath(rel)
    if p.is_absolute() or '..' in p.parts or not p.parts:
        raise ValueError(f'unsafe path {rel!r}')
    return pathlib.Path(*p.parts)


def check_disk():
    free = shutil.disk_usage(ROOT).free
    if free < MIN_FREE_BYTES:
        raise SystemExit(f'refusing to fetch: only {free / 1e9:.1f} GB free')


# ---------------------------------------------------------------- what to fetch per row

def tree_index():
    """{repo path prefix: {path: size}} from the cached trees written by prf_catalog.py."""
    out = {}
    for name, prefix in (('openai__math__preprints.json', 'preprints/'),
                         ('google-research__google-research__cogentic_research_papers.json',
                          'cogentic_research_papers/')):
        t = json.loads((META / 'tree' / name).read_text())
        out[name] = {prefix + x['path']: x['size'] for x in t['tree'] if x['type'] == 'blob'}
    return out['openai__math__preprints.json'], \
        out['google-research__google-research__cogentic_research_papers.json']


def gh_raw(repo, sha, path):
    return f'https://raw.githubusercontent.com/{repo}/{sha}/{urllib.parse.quote(path)}'


def jobs_for(row, oai_tree, goo_tree):
    """[(relpath under raw/<id>/, url, expected size or None)]."""
    repo, sha, path = row['repo'], row['repo_sha'], row['path']
    if row['genre'] == 'repo_doc':
        return [(pathlib.PurePosixPath(path).name, gh_raw(repo, sha, path), None)]
    if row['lab'] == 'openai':
        pre = path + '/'
        out = []
        for p, size in sorted(oai_tree.items()):
            if not p.startswith(pre):
                continue
            rel = p[len(pre):]
            top_pdf = rel.endswith('.pdf') and '/' not in rel
            if rel.endswith(TEX_EXT) or top_pdf or rel == 'README.md':
                out.append((rel, gh_raw(repo, sha, p), size))
        return out
    if row['lab'] == 'google':
        pre = path + '/'
        return [(p[len(pre):], gh_raw(repo, sha, p), s) for p, s in sorted(goo_tree.items())
                if p.startswith(pre) and (p.endswith('.pdf') or p.endswith('README.md'))]
    if repo == 'hexagonmath.org':
        hid = row['repo_sha']
        return [(f'{hid}.pdf', f'https://hexagonmath.org/pdf/{hid}', None),
                (f'{hid}-source.zip', f'https://hexagonmath.org/src/{hid}', None)]
    # anthropic formal-math PDFs
    return [(pathlib.PurePosixPath(row['pdf_path']).name, gh_raw(repo, sha, row['pdf_path']),
             None)]


# ---------------------------------------------------------------- archives

def unpack(blob, dest, kind):
    """Extract only LaTeX-family text members of a zip / tar(.gz) into dest, member-checked."""
    dest.mkdir(parents=True, exist_ok=True)
    total, kept = 0, []
    if kind == 'zip':
        z = zipfile.ZipFile(io.BytesIO(blob))
        members = [(m.filename, m.file_size, m.is_dir(), lambda m=m: z.read(m)) for m in z.infolist()]
    else:
        t = tarfile.open(fileobj=io.BytesIO(blob), mode='r:*')
        members = []
        for m in t.getmembers():
            if m.issym() or m.islnk() or m.isdev():
                continue
            members.append((m.name, m.size, m.isdir(),
                            lambda m=m: t.extractfile(m).read() if m.isfile() else b''))
    for name, size, is_dir, read in members:
        if is_dir or not name.lower().endswith(TEX_EXT):
            continue
        rel = safe_rel(name)
        if size > MAX_MEMBER:
            raise ValueError(f'member {name} too large ({size})')
        total += size
        if total > MAX_UNPACKED:
            raise ValueError('archive unpacks beyond the size cap')
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(read())
        kept.append(str(rel))
    return kept


def arxiv_eprint_kind(blob):
    if blob[:2] == b'\x1f\x8b':
        try:
            tarfile.open(fileobj=io.BytesIO(blob), mode='r:gz').getmembers()
            return 'tar'
        except tarfile.TarError:
            return 'gz-single'
    return 'plain'


# ---------------------------------------------------------------- arXiv look-up

def norm_title(t):
    t = re.sub(r'\$[^$]*\$', ' ', t)
    t = re.sub(r'<[^>]+>|[*_`]', ' ', t)
    return re.sub(r'[^a-z0-9]+', ' ', t.lower()).strip()


def arxiv_search(title):
    stop = {'the', 'for', 'and', 'with', 'from', 'into', 'over', 'every', 'all', 'via', 'are',
            'not', 'its', 'that', 'time'}
    words = [w for w in norm_title(title).split() if len(w) > 2 and w not in stop][:6]
    q = ' AND '.join(f'ti:{w}' for w in words)
    url = ('https://export.arxiv.org/api/query?' +
           urllib.parse.urlencode({'search_query': q, 'max_results': 5}))
    xml = http(url)
    ns = {'a': 'http://www.w3.org/2005/Atom'}
    out = []
    for e in ET.fromstring(xml).findall('a:entry', ns):
        t = re.sub(r'\s+', ' ', e.findtext('a:title', '', ns))
        aid = e.findtext('a:id', '', ns).rsplit('/abs/', 1)[-1]
        out.append({'arxiv_id': aid, 'title': t,
                    'published': e.findtext('a:published', '', ns)[:10],
                    'authors': [a.findtext('a:name', '', ns) for a in e.findall('a:author', ns)],
                    'similarity': round(difflib.SequenceMatcher(
                        None, norm_title(title), norm_title(t)).ratio(), 3)})
    return out


# ---------------------------------------------------------------- main

def load_log():
    if not LOG.exists():
        return {}
    with open(LOG, newline='', encoding='utf-8') as f:
        return {(r['report_id'], r['relpath']): r for r in csv.DictReader(f)}


def fetch_one(rid, rel, url, size, done):
    out = RAW / rid / safe_rel(rel)
    prev = done.get((rid, rel))
    if prev and prev['status'] == 'ok' and out.exists() and \
            sha256_bytes(out.read_bytes()) == prev['sha256']:
        return prev
    try:
        blob = http(url)
    except Exception as e:
        return {'report_id': rid, 'relpath': rel, 'url': url, 'bytes': '', 'sha256': '',
                'retrieved_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                'status': f'error: {type(e).__name__}: {e}'[:200]}
    status = 'ok' if size is None or len(blob) == size else f'size {len(blob)} != tree {size}'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(blob)
    return {'report_id': rid, 'relpath': rel, 'url': url, 'bytes': len(blob),
            'sha256': sha256_bytes(blob),
            'retrieved_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'status': status}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-arxiv', action='store_true')
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--catalog', choices=('ai', 'human'), default='ai')
    ap.add_argument('--ids', nargs='*', default=[], help='human catalog only: limit to these rows')
    a = ap.parse_args()
    check_disk()
    RAW.mkdir(parents=True, exist_ok=True)
    if a.catalog == 'human':
        return main_human(a)

    with open(PROVE / 'catalog.csv', newline='', encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f) if r['approved']]
    oai_tree, goo_tree = tree_index()
    jobs = [(r['report_id'], rel, url, size) for r in rows
            for rel, url, size in jobs_for(r, oai_tree, goo_tree)]
    print(f'{len(rows)} approved rows -> {len(jobs)} files')

    done = load_log()
    results = {}
    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(fetch_one, *j, done) for j in jobs]
        for k, fu in enumerate(cf.as_completed(futs), 1):
            r = fu.result()
            results[(r['report_id'], r['relpath'])] = r
            if k % 250 == 0:
                print(f'  {k}/{len(jobs)}')
                check_disk()

    # Hexagon source archives
    for r in rows:
        if r['repo'] != 'hexagonmath.org':
            continue
        z = RAW / r['report_id'] / f'{r["repo_sha"]}-source.zip'
        if z.exists():
            kept = unpack(z.read_bytes(), RAW / r['report_id'] / 'src', 'zip')
            print(f'  {r["report_id"]}: unpacked {len(kept)} LaTeX files')

    # arXiv look-up for PDF-only papers
    if not a.no_arxiv:
        found = {}
        for r in rows:
            if r['genre'] != 'paper' or 'tex' in r['formats_available']:
                continue
            time.sleep(ARXIV_PAUSE)
            hits = arxiv_search(r['title'])
            found[r['report_id']] = hits
            best = max(hits, key=lambda h: h['similarity'], default=None)
            if best and best['similarity'] >= ARXIV_SIM:
                time.sleep(ARXIV_PAUSE)
                url = f'https://arxiv.org/e-print/{best["arxiv_id"]}'
                rel = f'arxiv/{best["arxiv_id"].replace("/", "_")}.eprint'
                res = fetch_one(r['report_id'], rel, url, None, done)
                results[(r['report_id'], rel)] = res
                blob = (RAW / r['report_id'] / safe_rel(rel)).read_bytes()
                kind = arxiv_eprint_kind(blob)
                dest = RAW / r['report_id'] / 'arxiv_src'
                if kind == 'tar':
                    kept = unpack(blob, dest, 'tar')
                else:
                    import gzip
                    dest.mkdir(parents=True, exist_ok=True)
                    (dest / 'main.tex').write_bytes(gzip.decompress(blob) if kind == 'gz-single'
                                                    else blob)
                    kept = ['main.tex']
                print(f'  {r["report_id"]}: arXiv {best["arxiv_id"]} (sim {best["similarity"]}) '
                      f'-> {len(kept)} LaTeX files')
            else:
                print(f'  {r["report_id"]}: no arXiv match '
                      f'(best {best["similarity"] if best else "-"})')
        (META / 'arxiv_lookup.json').write_text(json.dumps(found, indent=1))

    finish(done, results)


# ---------------------------------------------------------------- human papers (catalog_human.csv)

_arxiv_last = [0.0]
EPRINT_DONE = ('ok', 'no-tex', 'pdf-only', 'unpack-error')


def arxiv_get(url):
    """One arXiv request: >= ARXIV_PAUSE since the last one, long backoff on 429/503."""
    for k in range(7):
        wait = ARXIV_PAUSE - (time.time() - _arxiv_last[0])
        if wait > 0:
            time.sleep(wait)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA),
                                        timeout=180) as r:
                data = r.read()
            _arxiv_last[0] = time.time()
            return data
        except urllib.error.HTTPError as e:
            _arxiv_last[0] = time.time()
            if k == 6 or e.code == 404:
                raise
            time.sleep(60 * (k + 1) if e.code in (429, 503) else 6 * (k + 1))
        except Exception:
            _arxiv_last[0] = time.time()
            if k == 6:
                raise
            time.sleep(6 * (k + 1))


def _now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def _rec(rid, rel, url, blob, status):
    return {'report_id': rid, 'relpath': rel, 'url': url,
            'bytes': len(blob) if blob is not None else '',
            'sha256': sha256_bytes(blob) if blob is not None else '',
            'retrieved_utc': _now(), 'status': status}


def human_pdf(rid, aid, done):
    rel, url = 'paper.pdf', f'https://arxiv.org/pdf/{aid}'
    out = RAW / rid / rel
    prev = done.get((rid, rel))
    if prev and prev['status'] == 'ok' and out.exists() and \
            sha256_bytes(out.read_bytes()) == prev['sha256']:
        return prev, False
    try:
        blob = arxiv_get(url)
    except Exception as e:
        return _rec(rid, rel, url, None, f'error: {type(e).__name__}: {e}'[:200]), True
    if blob[:5] != b'%PDF-':
        return _rec(rid, rel, url, blob, 'not-pdf'), True
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(blob)
    return _rec(rid, rel, url, blob, 'ok'), True


def human_eprint(rid, aid, done):
    """Fetch the e-print, keep its LaTeX-family members in arxiv_src/, delete the archive.

    The log row keeps the archive's bytes and SHA-256 (user decision 2026-11-27: LaTeX only)."""
    rel = f'arxiv/{aid.replace("/", "_")}.eprint'
    url = f'https://arxiv.org/e-print/{aid}'
    dest = RAW / rid / 'arxiv_src'
    prev = done.get((rid, rel))
    if prev and prev['status'].startswith(EPRINT_DONE) and (
            prev['status'] != 'ok' or (dest.is_dir() and any(dest.rglob('*.tex')))):
        return prev, False
    try:
        blob = arxiv_get(url)
    except Exception as e:
        return _rec(rid, rel, url, None, f'error: {type(e).__name__}: {e}'[:200]), True
    if dest.exists():
        shutil.rmtree(dest)                      # never keep a half-unpacked source
    try:
        kind = arxiv_eprint_kind(blob)
        if kind == 'tar':
            kept = unpack(blob, dest, 'tar')
        else:
            body = __import__('gzip').decompress(blob) if kind == 'gz-single' else blob
            if body[:5] == b'%PDF-':
                return _rec(rid, rel, url, blob, 'pdf-only'), True
            dest.mkdir(parents=True, exist_ok=True)
            (dest / 'main.tex').write_bytes(body)
            kept = ['main.tex']
    except Exception as e:
        if dest.exists():
            shutil.rmtree(dest)
        return _rec(rid, rel, url, blob, f'unpack-error: {type(e).__name__}: {e}'[:200]), True
    if not any(k.lower().endswith('.tex') for k in kept):
        shutil.rmtree(dest)                      # no .tex: the build takes the PDF route
        return _rec(rid, rel, url, blob, 'no-tex'), True
    return _rec(rid, rel, url, blob, 'ok'), True


def main_human(a):
    with open(PROVE / 'catalog_human.csv', newline='', encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f) if r['approved']]
    if a.ids:
        want = set(a.ids)
        rows = [r for r in rows if r['report_id'] in want]
    print(f'{len(rows)} approved human rows -> {2 * len(rows)} files', flush=True)
    done = load_log()
    results = {}
    new_log = not LOG.exists()
    t0 = time.time()
    with open(LOG, 'a', newline='', encoding='utf-8') as logf:   # one line per result, flushed
        w = csv.DictWriter(logf, fieldnames=LOG_FIELDS)
        if new_log:
            w.writeheader()
        for k, r in enumerate(rows, 1):
            if k % 50 == 1:
                check_disk()
            for fn in (human_eprint, human_pdf):
                rec, fresh = fn(r['report_id'], r['arxiv_id'], done)
                results[(rec['report_id'], rec['relpath'])] = rec
                if fresh:
                    w.writerow(rec)
                    logf.flush()
            st = [results[(r['report_id'], rel)]['status'][:40] for rel in
                  (f'arxiv/{r["arxiv_id"].replace("/", "_")}.eprint', 'paper.pdf')]
            print(f'{k:4d}/{len(rows)} {r["report_id"]} {r["arxiv_id"]:18s} eprint {st[0]:12s} '
                  f'pdf {st[1]:8s} {time.time() - t0:6.0f}s', flush=True)
    finish(done, results)
    import resource
    print(f'peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB')


def finish(done, results):
    merged = {**done, **results}
    with open(LOG, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        w.writeheader()
        w.writerows(sorted(merged.values(), key=lambda r: (r['report_id'], r['relpath'])))
    files = sorted(p for p in RAW.rglob('*') if p.is_file())
    SUMS.write_text(''.join(f'{sha256_bytes(p.read_bytes())}  raw/{p.relative_to(RAW)}\n'
                            for p in files))
    bad = [r for r in results.values() if r['status'] != 'ok']
    total = sum(p.stat().st_size for p in files)
    print(f'files {len(files)}, {total / 1e6:.1f} MB in raw/; problems {len(bad)}')
    for r in bad[:20]:
        print('  ', r['report_id'], r['relpath'], r['status'])


if __name__ == '__main__':
    main()
