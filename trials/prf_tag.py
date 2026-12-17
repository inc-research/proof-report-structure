#!/usr/bin/env python3
"""PRF -- tag every document of the given tags (prf_common.tagged), largest first, resumable.

    .venv/bin/python -u trials/prf_tag.py --tags human1 > trials/results/logs/prf_tag_human1.log
    python trials/prf_tag.py --tags human1 --list 300000 500000   # sizes only, no tagging

Run it ALONE (2.7 GB, no swap): a whole-document parse near CHUNK_ABOVE takes ~1.7 GB.
Largest first, so the biggest parses run while memory is cleanest. A document whose cache is
current is skipped (cache key: SHA-256 + region_chars), so a killed run resumes where it stopped.
One log line per document: doc_id, chars, whole/chunked, cached, seconds, RSS now, peak RSS.
"""

import argparse
import time

import prf_common as c


def rss_mb():
    with open('/proc/self/statm') as f:
        return int(f.read().split()[1]) * 4096 / 2**20


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--tags', nargs='+', required=True)
    ap.add_argument('--list', nargs=2, type=int, metavar=('LO', 'HI'),
                    help='only list documents with LO <= chars <= HI, then exit')
    a = ap.parse_args(argv)
    m = c.manifest(a.tags)
    m['chars'] = [len((c.CORPUS / f).read_text(encoding='utf-8')) for f in m.file]
    m = m.sort_values('chars', ascending=False).reset_index(drop=True)
    if a.list:
        sel = m[(m.chars >= a.list[0]) & (m.chars <= a.list[1])]
        print(sel[['doc_id', 'chars']].to_string(index=False))
        print(f'{len(sel)} documents in [{a.list[0]}, {a.list[1]}] chars; '
              f'{(m.chars > c.CHUNK_ABOVE).sum()} above CHUNK_ABOVE={c.CHUNK_ABOVE}')
        return 0
    print(f'{len(m)} documents, {m.chars.sum():,} chars; CHUNK_ABOVE={c.CHUNK_ABOVE}', flush=True)
    t0, failed = time.time(), []
    for k, row in enumerate(m.itertuples(), 1):
        path = c.CACHE / f'{row.doc_id}.npz'
        cached = path.exists()
        t = time.time()
        try:
            c.tagged(row)
        except Exception as e:                     # log and continue; listed at the end
            failed.append(row.doc_id)
            print(f'{k:5d} {row.doc_id:28s} FAILED {type(e).__name__}: {str(e)[:200]}', flush=True)
            continue
        print(f'{k:5d} {row.doc_id:28s} {row.chars:8d} '
              f'{"chunked" if row.chars > c.CHUNK_ABOVE else "whole  "} '
              f'{"cache" if cached and time.time() - t < 2 else "tagged"} {time.time() - t:7.1f}s '
              f'rss {rss_mb():6.0f} MB peak {c.peak_rss_mb():6.0f} MB', flush=True)
    print(f'done {len(m) - len(failed)}/{len(m)} in {(time.time() - t0) / 60:.1f} min, '
          f'peak {c.peak_rss_mb():.0f} MB; failed: {failed}', flush=True)
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
